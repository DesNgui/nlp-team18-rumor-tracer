import json
import os

import pytest
from openpyxl import Workbook, load_workbook

from rt_baselines.chainlog import (MSG_LABELS, build_items, evaluate_messages, message_gold, message_scores,
                                   read_chain_log, select_rows)
from rt_baselines.cli import main
from rt_baselines.schema import LABEL_KEY, LABELS

LOG_HEADER = ["row_id", "seed_id", "chain_id", "chain_type", "hop", "author", "model", "model_version", "prompt_id",
              "root_text", "parent_text", "prompt_to_copy", "child_text", "child_words", "words_vs_parent",
              "parent_contradiction", "parent_addition", "parent_omission", "parent_change", "root_contradiction",
              "root_addition", "root_omission", "root_change", "status", "notes"]
SRC_HEADER = ["seed_id", "assigned_to", "source_group", "source_url", "publisher", "title", "published_date",
              "root_text", "root_words"]


@pytest.fixture
def chain_log(tmp_path, seeds):
    """A small copy of the team's workbook: same sheets and columns, typed text, formulas that must be ignored."""
    by_id = {s["seed_id"]: s for s in seeds}
    wb = Workbook()
    src = wb.active
    src.title = "Sources"
    src.append(SRC_HEADER)
    for sid, who, ref in (("seed_001", "Shani", "C070"), ("seed_021", "Zhi Kai", "C006"), ("seed_022", "Zhi Kai", "C021")):
        s = by_id[ref]
        src.append([sid, who, "GOV.UK", s["url"], s["organisation"], s["title"], None, s["text"], "=LEN(H2)"])
    log = wb.create_sheet("Chain Log")
    log.append(LOG_HEADER)
    texts = {
        ("A_021", 1): "Services of GTR, Britain's biggest train operator, became publicly owned on 31 May 2026.",
        ("A_021", 2): "GTR, the largest train operator in Britain, was nationalised on 31 May 2026.",
        ("A_021", 3): "Britain's largest train company was nationalised in June 2026, adding 500 safety officers.",
        ("A_021", 5): "A train company was taken over.",                       # hop 4 is empty -> must be skipped
        ("B_021", 1): "GTR services enter public ownership on 31 May 2026, carrying 1 in 6 journeys.",
        ("B_021", 2): "From 31 May 2026 GTR is publicly owned and carries one in six rail journeys.",
        ("A_022", 1): "Over a third of parents wrongly think ear infections always need antibiotics.",
    }
    flags = {("A_021", 2): (0, 0, 1, 0, 0, 1), ("A_021", 3): (1, 1, 0, 1, 1, 1), ("B_021", 1): (0, 0, 1, 0, 0, 1)}
    for sid, cid, ctype in (("seed_021", "A_021", "human_ai"), ("seed_021", "B_021", "ai_only"),
                            ("seed_022", "A_022", "human_ai"), ("seed_001", "A_001", "human_ai")):
        for hop in range(1, 6):
            author = "human" if cid.startswith("A") and hop == 1 else "ai"
            f = flags.get((cid, hop), (None,) * 6)
            log.append([f"={cid}&\"_h\"&{hop}", sid, cid, ctype, float(hop), author, "=formula", "=formula", "ai-retell",
                        "=INDEX(Sources!H:H,1)", "=J2", "=prompt", texts.get((cid, hop)), "=LEN(M2)", "=0",
                        f[0], f[1], f[2], "=IF()", f[3], f[4], f[5], "=IF()", "todo", None])
    setup = wb.create_sheet("Setup")
    setup.append(["used_at_hop", "model", "fixed_version"])
    for hop, m, v in ((1, "qwen", "Qwen3.7-Plus"), (2, "deepseek", "DS"), (3, "gemini", "G"), (4, "llama", "L"), (5, "glm", "GLM")):
        setup.append([float(hop), m, v])
    path = tmp_path / "chain_log.xlsx"
    wb.save(path)
    return str(path)


def test_read_and_select(chain_log):
    rows, sources = read_chain_log(chain_log)
    assert len(rows) == 20 and sources["seed_021"]["assigned_to"] == "Zhi Kai"
    r = next(r for r in rows if (r.chain_id, r.hop) == ("A_021", 3))
    assert r.flags == dict(zip(MSG_LABELS, (1, 1, 0, 1, 1, 1))) and r.model == "gemini (G)"
    assert next(r for r in rows if (r.chain_id, r.hop) == ("A_021", 1)).model == "human"
    mine = select_rows(rows, sources, member="zhi kai")
    assert {r.seed_id for r in mine} == {"seed_021", "seed_022"}
    assert {r.chain_id for r in select_rows(rows, sources, seeds="seed_021-seed_021")} == {"A_021", "B_021"}
    assert {r.chain_id for r in select_rows(mine, sources, first=1)} == {"A_021", "B_021"}
    with pytest.raises(SystemExit, match="Names in the Sources sheet"):
        select_rows(rows, sources, member="Nobody")


def test_build_items_uses_typed_text_not_formulas(chain_log):
    rows, sources = read_chain_log(chain_log)
    items, skipped = build_items(select_rows(rows, sources, member="Zhi Kai"), sources)
    got = {(it.chain_id, it.hop): it for it in items}
    assert set(got) == {("A_021", 1), ("A_021", 2), ("A_021", 3), ("B_021", 1), ("B_021", 2), ("A_022", 1)}
    assert got[("A_021", 1)].parent_text == got[("A_021", 1)].root_text == sources["seed_021"]["root_text"]
    assert got[("A_021", 3)].parent_text.startswith("GTR, the largest train operator")     # hop 2's child_text
    assert got[("B_021", 1)].chain_type == "ai_ai" and got[("A_021", 1)].chain_type == "human_ai"
    assert any(rid == "A_021_h5" and "hop 4" in why for rid, why in skipped)


def _record(it, scores, omit):
    claims = []
    for k, c in enumerate(it.child_claims):
        entry = {"claim_id": c.claim_id, "child_claim": c.text, "parent": {}, "root": {}}
        for l in LABELS:
            ref, kind = LABEL_KEY[l]
            entry[ref][kind] = scores[l] if k == 0 else 0.0
        claims.append(entry)
    oms = [{"reference_type": ref, "reference_claim_id": "x", "reference_claim": "x", "omitted": omit[ref]}
           for ref in ("parent", "root")]
    return {"seed_id": it.seed_id, "chain_id": it.chain_id, "hop": it.hop, "model": "oracle", "context": "both",
            "claims": claims, "omissions": oms, "decision_thresholds": {}}


def test_message_scores_and_evaluation(chain_log):
    rows, sources = read_chain_log(chain_log)
    chosen = select_rows(rows, sources, member="Zhi Kai")
    items, _ = build_items(chosen, sources)
    gold = message_gold(chosen)
    assert set(gold) == {("A_021", 2), ("A_021", 3), ("B_021", 1)}
    records = []
    for it in items:
        g = gold.get((it.chain_id, it.hop), dict.fromkeys(MSG_LABELS, 0))
        records.append(_record(it, {l: float(g[l]) for l in LABELS},
                               {"parent": float(g["parent_omission"]), "root": float(g["root_omission"])}))
    msg = message_scores(records)
    v = msg[("oracle", "both", "A_021", 3)]
    assert v["scores"]["parent_contradiction"] == 1.0 and v["scores"]["root_omission"] == 1.0
    res = evaluate_messages(msg, gold, n_boot=200)[0]
    assert res["n_messages"] == 3 and res["macro_f1"] == 1.0
    assert res["parent_addition"]["support"] == 1
    assert res["parent_contradiction"]["auroc"] == 1.0          # perfect ranking
    assert res["parent_omission"]["auroc"] == 1.0
    assert res["root_omission"]["auroc"] is None                # all 3 flagged messages have root omission = 1


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    from rt_baselines.chainlog import _auroc
    pairs = [(0.9, 1), (0.8, 0), (0.7, 1), (0.7, 0), (0.2, 0), (0.95, 1), (0.1, 1)]
    assert _auroc(pairs) == round(roc_auc_score([y for _, y in pairs], [s for s, _ in pairs]), 4)


def test_cli_chainlog_end_to_end(chain_log, tmp_path, capsys):
    out = tmp_path / "scores.xlsx"
    main(["chainlog", "--xlsx", chain_log, "--member", "Zhi Kai", "--models", "tfidf_lr", "--chains-per-seed", "1",
          "--weights-dir", str(tmp_path / "models"), "--bootstrap", "200", "--out", str(out)])
    printed = capsys.readouterr().out
    assert "left out 3 that appear in the chain log" in printed          # C006, C021 and C070 never used for training
    assert "skipped A_021_h5" in printed
    wb = load_workbook(out)
    assert wb.sheetnames == ["summary", "both_vs_single", "thresholds", "f1_synthetic_thresholds", "message_scores",
                             "claim_scores", "chains", "skipped", "about"]
    last = [wb["summary"].cell(r, 1).value for r in (wb["summary"].max_row - 1, wb["summary"].max_row)]
    assert last == ["reference: flag every message", "reference: length change only"]
    tuned = {r[4] for r in wb["thresholds"].iter_rows(min_row=2, values_only=True)}
    assert not any(t.startswith("team flags") for t in tuned)          # 1 flagged passage: nothing to tune on
    assert wb["message_scores"].max_row - 1 == 6 * 3                     # 6 scorable messages x 3 contexts
    from rt_baselines.base import Baseline
    m = Baseline.load(str(tmp_path / "models" / "tfidf_lr.pkl"))
    assert {"C006", "C021", "C070"} <= set(m.trained_excluding)
    # second run reuses the saved model
    main(["chainlog", "--xlsx", chain_log, "--member", "Zhi Kai", "--models", "tfidf_lr",
          "--weights-dir", str(tmp_path / "models"), "--bootstrap", "0", "--out", str(out)])
    assert "loaded" in capsys.readouterr().out


def test_several_nli_checkpoints_get_separate_names(chain_log, tmp_path):
    """No download happens here: NLI models load lazily, only when they first score something."""
    import argparse
    from rt_baselines.chainlog import read_chain_log as rcl
    from rt_baselines.cli import DEFAULT_SEEDS, _chainlog_models
    _, sources = rcl(chain_log)
    a = argparse.Namespace(models="nli_zeroshot", nli_model="org/nli-base,org/nli-large", seeds_file=DEFAULT_SEEDS,
                           weights_dir=str(tmp_path / "m"), retrain=False, chains_per_seed=1, seed=18)
    models = _chainlog_models(a, sources)
    assert [m.name for m in models] == ["nli_nli-base", "nli_nli-large"]
    assert [m.model_name for m in models] == ["org/nli-base", "org/nli-large"]


def test_locked_or_wrong_file(tmp_path):
    p = tmp_path / "bad.xlsx"
    Workbook().save(p)
    with pytest.raises(SystemExit, match="no sheet named"):
        read_chain_log(str(p))


# ---------------------------------------------------------------- thresholds tuned on team flags, paired comparison

def _toy(n_passages=10, per=4, seed=0, signal=1.5):
    """msg/gold like message_scores()/message_gold(): one model, 3 contexts. 'both' sees every flag; 'parent' cannot
    score root_omission; scores = flag * signal + noise."""
    import numpy as np
    rng = np.random.default_rng(seed)
    msg, gold = {}, {}
    for p in range(n_passages):
        for j in range(per):
            cid, hop = f"A_{p:03d}", j + 1
            g = {l: int(rng.random() < 0.35) for l in MSG_LABELS}
            gold[(cid, hop)] = g
            base = {l: float(g[l] * signal + rng.normal()) for l in MSG_LABELS}
            for ctx in ("parent", "root", "both"):
                sc = dict(base)
                if ctx == "parent":
                    sc["root_omission"] = None
                if ctx == "root":
                    sc = {l: (v if l.startswith("root") else float(rng.normal())) for l, v in sc.items()}
                msg[("m", ctx, cid, hop)] = {"scores": sc, "thresholds": dict.fromkeys(MSG_LABELS, 0.5),
                                             "seed_id": f"seed_{p:03d}"}
    return msg, gold


def test_weighted_auroc_matches_plain_auroc():
    import numpy as np
    from rt_baselines.chainlog import _auroc, _weighted_auroc
    rng = np.random.default_rng(1)
    s = np.round(rng.random(40), 1)                       # rounded so there are ties
    y = (rng.random(40) < 0.4).astype(int)
    w = rng.integers(0, 3, size=40)
    plain = _weighted_auroc(s, y, np.ones((1, 40)))[0]
    assert round(plain, 4) == _auroc(list(zip(s, y)))
    dup = [(a, b) for a, b, k in zip(s, y, w) for _ in range(k)]       # weight k = the message drawn k times
    assert round(_weighted_auroc(s, y, w[None, :].astype(float))[0], 4) == _auroc(dup)


def test_tuned_thresholds_never_use_the_messages_own_flag():
    from rt_baselines.chainlog import tune_thresholds
    msg, gold = _toy()
    dec, thr = tune_thresholds(msg, gold, k=5, seed=18)
    assert thr[("m", "both", "parent_addition")]["source"] == "team flags, 5-fold by passage"
    assert len(thr[("m", "both", "parent_addition")]["folds"]) == 5
    key, label = ("m", "both", "A_003", 2), "parent_addition"
    flipped = {k: dict(g) for k, g in gold.items()}
    flipped[(key[2], key[3])][label] = 1 - gold[(key[2], key[3])][label]
    dec2, thr2 = tune_thresholds(msg, flipped, k=5, seed=18)
    assert dec2[key][label] == dec[key][label]           # its own flag changed, its decision did not
    for k in msg:                                         # every message in the same passage is unaffected too
        if k[2] == "A_003":
            assert dec2[k] == dec[k]


def test_tuning_falls_back_when_it_cannot_tune():
    from rt_baselines.chainlog import tune_thresholds
    msg, gold = _toy(n_passages=1)
    dec, thr = tune_thresholds(msg, gold)
    t = thr[("m", "both", "parent_addition")]
    assert t["source"].startswith("synthetic") and t["final"] == 0.5 and t["folds"] == []
    assert thr[("m", "parent", "root_omission")]["source"].startswith("not tuned")
    k = ("m", "both", "A_000", 1)
    assert dec[k]["parent_addition"] == int(msg[k]["scores"]["parent_addition"] >= 0.5)
    assert dec[("m", "parent", "A_000", 1)]["root_omission"] == 0          # cannot score -> never flags


def test_evaluation_and_paired_comparison():
    from rt_baselines.chainlog import (_group_stats, _resamples, compare_contexts_messages, evaluate_messages,
                                       tune_thresholds)
    msg, gold = _toy(n_passages=30, signal=3.0)
    dec, _ = tune_thresholds(msg, gold)
    passages = sorted({v["seed_id"] for v in msg.values()})
    stats = _group_stats(msg, gold, dec, passages, _resamples(passages, 2000, 18), 500)
    res = {r["context"]: r for r in evaluate_messages(msg, gold, _stats=stats)}
    assert res["both"]["mean_auroc"] > 0.9 and res["both"]["mean_auroc_ci95"][0] > 0.85
    assert res["both"]["macro_f1_ci95"][0] < res["both"]["macro_f1"] < res["both"]["macro_f1_ci95"][1]
    comp = {(c["single"], c["flags"]): c for c in compare_contexts_messages(stats)}
    assert "root_omission" in comp[("parent", "all flags")]["labels"]
    assert "root_omission" not in comp[("parent", "shared flags")]["labels"]
    assert comp[("parent", "all flags")]["verdict"] == "both better"          # parent scores root_omission as 0
    assert comp[("root", "shared flags")]["verdict"] == "both better"         # root sees noise for parent flags
    assert comp[("parent", "shared flags")]["verdict"] == "no clear difference"   # identical scores on shared flags
    assert comp[("parent", "shared flags")]["f1_diff"] == 0


def test_length_reference():
    from rt_baselines.chainlog import length_reference_auroc
    from rt_baselines.schema import item_from_dict
    root = "One two three four five six seven eight nine ten."
    items, gold = [], {}
    for hop, (child, om) in enumerate([("One two three.", 1), ("One two three four five six seven eight nine ten.", 0),
                                       ("One two three four five.", 1), ("One two three four five six seven eight nine.", 0)], 1):
        items.append(item_from_dict({"seed_id": "s", "chain_id": f"c{hop}", "hop": 1, "chain_type": "ai_ai",
                                     "root_text": root, "parent_text": root, "child_text": child}))
        gold[(f"c{hop}", 1)] = {"root_omission": om, "root_addition": 0}
    auc = length_reference_auroc(items, gold)
    assert auc == {"root_omission": 1.0}          # shorter = omitted; addition has one class only -> left out
