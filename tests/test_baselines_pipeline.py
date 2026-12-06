"""train / score / eval on an imported sheet (data/sheet/ layout), end to end with the cheap TF-IDF baseline."""
import csv
import json
from pathlib import Path

import pytest

import rumor_tracer.models.baselines as bl
from rumor_tracer.cli import main

PKG_SEEDS = Path(bl.__file__).resolve().parents[2] / "rt_baselines" / "data" / "seeds_govuk.jsonl"
FLAGS = ("parent_contradiction", "parent_addition", "parent_omission",
         "root_contradiction", "root_addition", "root_omission")


@pytest.fixture
def sheet(tmp_path):
    """Two passages (two real GOV.UK seeds), Chain A and Chain B each, with team flags: the layout import-sheet writes."""
    seeds = {s["seed_id"]: s for s in map(json.loads, PKG_SEEDS.read_text(encoding="utf-8").splitlines())}
    picked = [("seed_021", seeds["C006"]), ("seed_022", seeds["C021"])]
    d = tmp_path / "sheet"
    d.mkdir()
    with open(d / "sources.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed_id", "assigned_to", "source_group", "source_url", "publisher", "title", "published_date",
                    "root_text", "root_words"])
        for sid, s in picked:
            w.writerow([sid, "Zhi Kai", "GOV.UK", s["url"], s["organisation"], s["title"], "", s["text"],
                        len(s["text"].split())])
    hops = []
    for sid, s in picked:
        sents = [x.strip() + "." for x in s["text"].split(". ") if x.strip()]
        texts = [" ".join(sents[:3]),                                    # drops later facts
                 " ".join(sents[:3]).replace("2026", "2031"),            # changes a year
                 " ".join(sents[:2]) + " Officials said the plan will be reviewed by a new panel next spring.",
                 " ".join(sents[:2])]
        flags = [(0, 0, 1, 0, 0, 1), (1, 0, 0, 1, 0, 1), (0, 1, 1, 1, 1, 1), (0, 0, 0, 1, 0, 1)]
        for label, ctype in (("A", "human_ai"), ("B", "ai_only")):
            cid = f"{label}_{sid.split('_')[1]}"
            for hop, (t, f) in enumerate(zip(texts, flags), 1):
                hops.append({"row_id": f"{cid}_h{hop}", "seed_id": sid, "chain_id": cid, "chain_type": ctype,
                             "chain_label": label, "hop": hop, "author": "human" if (label == "A" and hop == 1) else "ai",
                             "model": "qwen", "model_version": "Qwen3.7-Plus", "child_text": t,
                             "labels": dict(zip(FLAGS, f)), "status": "done", "notes": ""})
    hops.append({**hops[-1], "row_id": "B_022_h5", "hop": 5, "child_text": "", "labels": dict.fromkeys(FLAGS)})
    with open(d / "hops.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(h) + "\n" for h in hops)
    (d / "import_report.json").write_text(json.dumps({"imported_at": "2026-11-28T15:00:00+00:00"}))
    return d


@pytest.fixture
def runs(tmp_path, monkeypatch):
    r = tmp_path / "runs"
    monkeypatch.setattr(bl, "RUNS", r)
    return r


def test_read_sheet(sheet):
    rows, sources = bl.read_sheet(sheet)
    assert len(rows) == 17 and set(sources) == {"seed_021", "seed_022"}
    r = next(x for x in rows if x.chain_id == "B_021" and x.hop == 2)
    assert r.chain_type == "ai_only" and r.model == "Qwen3.7-Plus" and r.flags["parent_contradiction"] == 1
    assert not next(x for x in rows if x.chain_id == "B_022" and x.hop == 5).flags      # blank flags are left out
    assert sources["seed_021"]["url"].startswith("https://www.gov.uk/")


def test_score_and_eval_end_to_end(sheet, runs, tmp_path, capsys):
    weights = tmp_path / "models"
    main(["score", "--run", "t1", "--models", "tfidf_lr", "--sheet-dir", str(sheet), "--weights-dir", str(weights),
          "--chains-per-seed", "1"])
    out = capsys.readouterr().out
    assert "left out 2 that appear in the chain log" in out                 # leak guard: C006 and C021 never trained on
    assert "16 can be scored" in out and "16 have team flags" in out
    cfg = json.loads((runs / "t1" / "config.json").read_text(encoding="utf-8"))
    assert cfg["hops_scored"] == 16 and cfg["models"][0]["model"] == "tfidf_lr"
    from rt_baselines.base import Baseline
    assert {"C006", "C021"} <= set(Baseline.load(str(weights / "tfidf_lr.pkl")).trained_excluding)

    main(["eval", "--run", "t1", "--sheet-dir", str(sheet), "--bootstrap", "200"])
    m = json.loads((runs / "t1" / "metrics.json").read_text(encoding="utf-8"))
    assert m["hops_with_flags"] == 16 and m["passages_with_flags"] == 2
    assert {(x["model"], x["context"]) for x in m["metrics"]} == {("tfidf_lr", c) for c in ("parent", "root", "both")}
    assert m["floors"]["flag_every_message"]["macro_f1"] > 0
    assert any(c["flags"] == "shared flags" for c in m["comparisons"])
    md = (runs / "t1" / "tables.md").read_text(encoding="utf-8")
    assert "Exp 1" in md and "TF-IDF + LR" in md and "Flag every message" in md and "Exp 2" in md
    tex = (runs / "t1" / "tables.tex").read_text(encoding="utf-8")
    assert tex.count(r"\begin{table}") == 3 and r"\toprule" in tex and "TF-IDF + LR" in tex
    from openpyxl import load_workbook
    assert "both_vs_single" in load_workbook(runs / "t1" / "scores.xlsx").sheetnames

    with pytest.raises(SystemExit, match="already has predictions"):
        main(["score", "--run", "t1", "--models", "tfidf_lr", "--sheet-dir", str(sheet),
              "--weights-dir", str(weights)])


def test_guards(sheet, runs):
    with pytest.raises(SystemExit, match="use --split all"):
        main(["eval", "--run", "t1", "--split", "test", "--final"])
    with pytest.raises(SystemExit, match="No predictions"):
        main(["eval", "--run", "missing", "--sheet-dir", str(sheet)])
    with pytest.raises(SystemExit, match="zero-shot"):
        main(["train", "--models", "alignscore", "--sheet-dir", str(sheet)])
    with pytest.raises(SystemExit, match="No imported sheet"):
        bl.read_sheet(sheet.parent / "nothing-here")


def test_display_names_and_tables():
    assert bl.display_name("nli_DeBERTa-v3-large-mnli-fever-anli-ling-wanli") == "DeBERTa-v3 NLI (large)"
    assert bl.display_name("nli_DeBERTa-v3-base-mnli-fever-anli") == "DeBERTa-v3 NLI (base)"
    assert bl.display_name("alignscore") == "AlignScore"
    metrics = {"hops_with_flags": 4, "floors": {}, "comparisons": [],
               "metrics": [{"model": "tfidf_lr", "context": c, "macro_f1": 0.4, "mean_auroc": 0.66,
                            "mean_auroc_ci95": [0.6, 0.7], "macro_f1_ci95": None} for c in ("parent", "root", "both")]}
    md, tex = bl.tables(metrics)
    assert "0.660 [0.600, 0.700]" in md and r"TF-IDF + LR & 0.660 [0.600, 0.700] & 0.400 \\" in tex
