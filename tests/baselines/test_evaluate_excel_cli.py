import copy
import os

import pytest
from openpyxl import load_workbook

from rt_baselines.cli import main
from rt_baselines.evaluate import compare_contexts, evaluate
from rt_baselines.excel import select_chains, write_workbook
from rt_baselines.schema import LABEL_KEY, LABELS, item_from_dict, read_records


def _records_from_gold(items, gold, context, flip=False):
    """Prediction records that copy the gold labels (or their opposite)."""
    out = []
    for it in items:
        claims = []
        for c in it.child_claims:
            g = gold[(it.chain_id, it.hop, c.claim_id)]
            entry = {"claim_id": c.claim_id, "child_claim": c.text, "parent": {}, "root": {}}
            for l in LABELS:
                ref, kind = LABEL_KEY[l]
                entry[ref][kind] = float(1 - g[l] if flip else g[l])
            claims.append(entry)
        out.append({"seed_id": it.seed_id, "chain_id": it.chain_id, "chain_type": it.chain_type, "hop": it.hop,
                    "model": "oracle", "model_version": "v0", "context": context, "claims": claims})
    return out


def test_perfect_and_inverted_predictions(small_data):
    items, gold, _ = small_data["eval"]
    perfect = evaluate(_records_from_gold(items, gold, "both"), gold, n_boot=500)[0]
    assert perfect["macro_f1"] == 1.0 and perfect["macro_f1_ci95"] == [1.0, 1.0]
    assert perfect["n_families"] == 4
    wrong = evaluate(_records_from_gold(items, gold, "both", flip=True), gold, n_boot=0)[0]
    assert wrong["macro_f1"] == 0.0


def test_none_scores_and_thresholds(small_data):
    items, gold, _ = small_data["eval"]
    recs = _records_from_gold(items, gold, "both")
    for r in recs:
        for c in r["claims"]:
            c["parent"]["contradiction"] = None             # model cannot score this label
    m = evaluate(recs, gold, n_boot=0)[0]
    assert m["parent_contradiction"]["f1"] == 0.0 and m["parent_addition"]["f1"] == 1.0
    for r in recs:
        r["decision_thresholds"] = {"root_addition": 1.5}  # nothing reaches this threshold
    assert evaluate(recs, gold, n_boot=0)[0]["root_addition"]["predicted"] == 0


def test_compare_contexts(small_data):
    items, gold, _ = small_data["eval"]
    good = _records_from_gold(items, gold, "both")
    same = _records_from_gold(items, gold, "parent") + _records_from_gold(items, gold, "root")
    res = compare_contexts(good + same, gold, n_boot=300)[0]
    assert res["both_minus_parent"]["diff"] == 0.0 and not res["hypothesis_supported"]
    worse = _records_from_gold(items, gold, "parent", flip=True) + _records_from_gold(items, gold, "root", flip=True)
    res = compare_contexts(good + worse, gold, n_boot=300)[0]
    assert res["both_minus_parent"]["diff"] == 1.0 and res["both_minus_parent"]["ci95"][0] > 0
    assert res["hypothesis_supported"]


def test_select_first_chains_per_type():
    base = {"seed_id": "C1", "hop": 1, "root_text": "A.", "parent_text": "A.", "child_text": "A."}
    items = [item_from_dict({**base, "chain_id": f"chain_{t}_{i:03d}", "chain_type": t})
             for t in ("human_ai", "ai_ai") for i in range(15)]
    keep = select_chains(items, first=10)
    assert len(keep) == 20 and "chain_human_ai_009" in keep and "chain_human_ai_010" not in keep
    assert len(select_chains(items, first=0)) == 30


def test_workbook(small_data, tmp_path):
    items, gold, om = small_data["eval"]
    recs = _records_from_gold(items, gold, "both")
    path = tmp_path / "scores.xlsx"
    info = write_workbook(str(path), items, recs, gold, om, first=0, n_boot=200)
    wb = load_workbook(path)
    assert wb.sheetnames == ["summary", "compare", "scores", "omissions", "messages", "about"]
    assert wb["scores"].max_row - 1 == info["claims_rows"] == sum(len(it.child_claims) for it in items)
    summary = list(wb["summary"].iter_rows(values_only=True))
    assert summary[1][summary[0].index("macro-F1")] == 1.0
    # without gold: no metric columns, still works
    write_workbook(str(tmp_path / "nogold.xlsx"), items, recs)
    assert "F1 parent_contradiction" not in [c.value for c in load_workbook(tmp_path / "nogold.xlsx")["summary"][1]]


def test_cli_end_to_end(tmp_path, small_data):
    d = small_data["dir"]
    tr_in, tr_gold = str(d / "train_inputs.jsonl"), str(d / "train_gold.jsonl")
    ev_in, ev_gold = str(d / "eval_inputs.jsonl"), str(d / "eval_gold.jsonl")
    model, preds, xlsx = str(tmp_path / "m.pkl"), str(tmp_path / "p.jsonl"), str(tmp_path / "s.xlsx")
    main(["train", "--model", "tfidf_lr", "--inputs", tr_in, "--gold", tr_gold, "--out", model])
    main(["predict", "--weights", model, "--inputs", ev_in, "--out", preds])
    main(["evaluate", "--predictions", preds, "--gold", ev_gold, "--bootstrap", "200", "--out", str(tmp_path / "m.json")])
    main(["excel", "--inputs", ev_in, "--predictions", preds, "--gold", ev_gold, "--out", xlsx, "--bootstrap", "200"])
    assert os.path.exists(xlsx) and len(read_records(preds)) == 3 * len(read_records(ev_in))
    with pytest.raises(SystemExit, match="must be trained"):
        main(["predict", "--model", "tfidf_lr", "--inputs", ev_in, "--out", preds])


def test_demo_tfidf_only(tmp_path):
    main(["demo", "--no-sbert", "--chains-per-seed", "1", "--bootstrap", "200", "--out", str(tmp_path / "demo")])
    for f in ("metrics.json", "baseline_scores_demo.xlsx", "predictions/tfidf_lr.jsonl", "models/tfidf_lr.pkl"):
        assert os.path.exists(tmp_path / "demo" / f)
    import json
    probe = json.load(open(tmp_path / "demo" / "metrics.json"))["claim_only_probe"]
    assert {"macro_f1", "chance_macro_f1"} <= set(probe)


def test_claim_only_probe_sees_template_leak_but_not_donor_text(seeds):
    """The probe must catch the old template leak, and stay low once added text comes from real sentences."""
    from rt_baselines.probe import claim_only_probe
    from rt_baselines.synthetic import load_donors, make_dataset
    main_seeds = [s for s in seeds if s["role"] == "main"]
    tr, ev = main_seeds[:30], main_seeds[30:40]

    def run(donor_tr, donor_ev):
        a = make_dataset(tr, 3, seed=1, pool_seeds=tr, donors=donor_tr)
        b = make_dataset(ev, 2, seed=2, pool_seeds=tr, donors=donor_ev)
        ga = {(g["chain_id"], g["hop"], g["claim_id"]): g["labels"] for g in a[1] if g["row_type"] == "child_claim"}
        gb = {(g["chain_id"], g["hop"], g["claim_id"]): g["labels"] for g in b[1] if g["row_type"] == "child_claim"}
        return claim_only_probe(a[0], ga, b[0], gb, n_boot=0)
    leaky = run(None, None)
    clean = run(load_donors(part="train"), load_donors(part="eval"))
    assert leaky["root_addition"]["f1"] > 0.8
    assert clean["root_addition"]["f1"] < leaky["root_addition"]["f1"] - 0.2
    assert clean["macro_f1"] < clean["chance_macro_f1"] + 0.15
