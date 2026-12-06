"""Verify stored predictions and export a comparable four-warning version history."""
from collections import defaultdict
from statistics import mean

import numpy as np

from rumor_tracer.models import align_claims_v2 as v2
from rumor_tracer.models.claimdriftnet_v3 import results
from rumor_tracer.eval.fixed_split import paired_context_comparison, read_jsonl, fingerprint
from rumor_tracer.models.fixed_split import write_json
from rumor_tracer.paths import ROOT, RUNS

REPORTS = ROOT / "report/results"
rows = read_jsonl(ROOT / "data/splits/test.jsonl")


def predictions(path):
    records = read_jsonl(path)
    assert [r["row_id"] for r in records] == [r["row_id"] for r in rows]
    return np.array([[r["predictions"][k] or 0 for k in v2.LABELS] for r in records])


def verify(name):
    folder = REPORTS/name
    p = predictions(RUNS/name/"preds_test.jsonl")
    recorded = v2.read(folder/"test.json")
    actual = results(rows,p)
    np.testing.assert_allclose(recorded["macro_f1"],actual["macro_f1"])
    assert recorded["flags"] == actual["flags"]
    return p


history = []
v1 = REPORTS/"claimdriftnet-v1"
history.append(("V1 full DeBERTa model","",mean(results(rows,predictions(p))["macro_f1"]
    for p in (RUNS/"claimdriftnet-v1/claimdriftnet").glob("seed-*/preds_test.jsonl"))))
v3 = REPORTS/"claimdriftnet-v3"
for name,label in (("alignscore","Baseline AlignScore, both references"),("qwen_claims","V2 Qwen claims + AlignScore"),
                   ("single_reference","V2 separate classifiers"),("both_references","V2 both references"),("v3","V3 compare the same claim")):
    history.append((label,f'{v2.read(v3/"dev.json")[name]["macro_f1"]:.4f}',v2.read(v3/"test.json")[name]["macro_f1"]))
for version in ("v4","v5"):
    name="claimdriftnet-"+version
    folder=REPORTS/name
    p=verify(name)
    lock=v2.read(folder/"lock.json")
    assert fingerprint(RUNS/name/(lock["winner"]+".joblib")) == lock.get("sha256",lock.get("model_sha256"))
    ds=v2.read(folder/"development.json")
    history.append((version.upper()+" "+lock["winner"],f'{ds[lock["winner"]]["macro_f1"]:.4f}',results(rows,p)["macro_f1"]))
p=verify("claimdriftnet-v6")
six=REPORTS/"claimdriftnet-v6"
history.append(("V6 equal-weight ensemble",f'{v2.read(six/"development.json")["macro_f1"]:.4f}',results(rows,p)["macro_f1"]))
archived=v2.read(v1/"baseline_core_comparisons.json")
best=max(archived,key=lambda r:r["macro_f1_supported"])
old=predictions(ROOT/best["source"])
comp=paired_context_comparison(rows,[p],[old],v2.COLUMNS)
assert abs(comp["single_f1"]-best["macro_f1_supported"])<1e-12
lines=["# ClaimDriftNet experiment history","","All test scores use the same 150 retellings from 15 stories and average the same four contradiction/addition F1 scores. Training used 250 messages and development used 100. Each new round chose one model by development F1 before test scoring.","",
"| Version | Development F1 | Test F1 |","|---|---:|---:|"]
for label,dev,test in history:
    lines.append(f"| {label} | {dev or '—'} | {test:.4f} |")
lines+=["",f"The best archived individual baseline was {best['model']} using {best['context']} context, seed {best['seed']}, at {best['macro_f1_supported']:.4f}. V1 is a three-seed average. V4 and V5 each use a fixed random seed of 18. V6 averages five families using development ranks and uses the median warning threshold across ten fits, each leaving out one development story.",
"",f"V6 minus the best individual baseline was {comp['difference']:+.4f} F1. The paired 95% interval from 2,000 story resamples is [{comp['difference_ci95'][0]:+.4f}, {comp['difference_ci95'][1]:+.4f}]. The same test stories were examined in earlier versions, so the record is descriptive and needs confirmation on independent stories.",
"", "## What changed", "",
"V4 kept the v3 claim comparisons and added text overlap, length, digit strings and capitalized words. It compared logistic regression with randomized decision trees, with and without earlier local claim scores. The development winner used trees and current text. Capitalized words are an approximate name signal.",
"", "V5 added a frozen DeBERTa verifier. It checks each extracted claim and the whole retelling against the previous and original messages. Each classifier receives both references in order, with the judged reference first. Shared classifiers pool training examples across the two reference roles. They still use separate development thresholds per warning. Neither model receives hop number as an input.",
"", "V6 combines V4, fine-tuned whole-message DeBERTa (three seeds, separate and joint reference inputs), AlignScore on sentences, AlignScore on Qwen claims and whole-reference NLI. Development ranks put the five score families on the same scale. Each receives equal weight. The development score is descriptive because those same stories calibrate the ranks and cutoffs.", "", "Fine-grained factuality research motivated checking smaller units. Work on complementary factuality signals motivated trying a second verifier. These experiments used the existing claim cache, two entailment-based verifiers and text comparisons. [Goyal and Durrett](https://aclanthology.org/2020.findings-emnlp.322/) · [Fabbri et al.](https://aclanthology.org/2022.naacl-main.187/)",
"", "## Development candidates", "", "| Round | Candidate | Development F1 |","|---|---|---:|"]
for v in ('v4','v5'):
    for name,m in v2.read(REPORTS/('claimdriftnet-'+v)/'development.json').items():
        lines.append(f"| {v} | {name} | {m['macro_f1']:.4f} |")
lines+=["","Run the fit and test stages of rumor_tracer.models.claimdriftnet_v4 or the corresponding v5 and v6 modules with the baseline virtual environment and PYTHONPATH=src. The completed trained classifiers are in the local runs folders. Per-warning counts and frozen model fingerprints are in each report folder."]
(REPORTS/"claimdriftnet_progress.md").write_text("\n".join(lines)+"\n",encoding="utf8")
write_json(six/"baseline_comparison.json",comp)
print(history,comp)
