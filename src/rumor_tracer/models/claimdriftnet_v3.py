"""Run the same-claim experiment using the saved v2 evidence."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from rumor_tracer.models import align_claims_v2 as v2
from rumor_tracer.eval.fixed_split import (
    decisions, evaluate, fingerprint, fit_thresholds, read_jsonl, save_predictions, targets,
)
from rumor_tracer.models.fixed_split import write_json
from rumor_tracer.paths import ROOT, RUNS

RUN = RUNS / "claimdriftnet-v3"
REPORT = ROOT / "report/results/claimdriftnet-v3"


def paired_features(claims):
    features, _ = v2.summarize_claims(claims)
    highlights = {}
    for kind in ("contradiction", "unsupported_addition"):
        for name, parent, root in (("both", kind, kind), ("root_only", "support", kind),
                                   ("parent_only", kind, "support")):
            scores = [min(c["parent"][parent], c["root"][root]) for c in claims]
            winner = int(np.argmax(scores))
            features.append(scores[winner])
            claim = claims[winner]
            highlights[f"{kind}_{name}"] = {"claim_id": claim["claim_id"],
                                            "text": claim["child_claim"], "value": scores[winner]}
    return features, highlights


def inputs(split):
    path = ROOT / "data/splits" / f"{split}.jsonl"
    expected = v2.read(v2.RUN / "lock.json")["sources"][path.relative_to(ROOT).as_posix()]
    if fingerprint(path) != expected:
        raise ValueError("Split differs from v2")
    rows = read_jsonl(path)
    evidence = read_jsonl(v2.RUN / f"evidence_{split}.jsonl")
    if [r["row_id"] for r in rows] != [e["row_id"] for e in evidence]:
        raise ValueError("Evidence and split row order differ")
    features, highlights = [], []
    for e in evidence:
        vector, best = paired_features(e["claims"])
        features.append(vector)
        highlights.append({"row_id": e["row_id"], "patterns": best})
    write_json(RUN / f"claims_{split}.json", highlights)
    return rows, np.asarray(features)


def results(rows, pred):
    gold = targets(rows).astype(int)
    later = np.array([r["hop"] > 1 for r in rows])
    flags = {}
    root_only = {}
    for col in v2.COLUMNS:
        tp = int(np.sum((pred[:, col] == 1) & (gold[:, col] == 1)))
        fp = int(pred[:, col].sum()) - tp
        missed = int(gold[:, col].sum()) - tp
        flags[v2.LABELS[col]] = dict(caught=tp, false_alarms=fp, missed=missed,
                                     f1=2*tp/max(1, 2*tp+fp+missed))
    for k, kind in enumerate(("contradiction", "addition")):
        truth = later & (gold[:, k] == 0) & (gold[:, k+3] == 1)
        guess = later & (pred[:, k] == 0) & (pred[:, k+3] == 1)
        root_only[kind] = dict(caught=int((truth & guess).sum()), actual=int(truth.sum()),
                               false_alarms=int((guess & ~truth).sum()))
    return dict(macro_f1=float(np.mean([f["f1"] for f in flags.values()])), flags=flags,
                root_only=root_only, root_only_caught=sum(r["caught"] for r in root_only.values()))


def compare(split, rows, features, fitted):
    table = {}
    for name in v2.VARIANTS:
        records = read_jsonl(v2.RUN / f"{name}_{split}.jsonl")
        if [r["row_id"] for r in records] != [r["row_id"] for r in rows]:
            raise ValueError("Baseline order differs")
        pred = np.array([[r["predictions"][k] or 0 for k in v2.LABELS] for r in records])
        table[name] = results(rows, pred)
    scores = v2.score("v3", features, fitted["heads"], rows, split)
    cuts = fitted["thresholds"]
    save_predictions(RUN / f"preds_{split}.jsonl", rows, scores, cuts, "v3", "both", 18)
    table["v3"] = results(rows, decisions(scores, cuts))
    write_json(REPORT / f"{split}.json", table)
    return table


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    train, x = inputs("train")
    dev, xd = inputs("dev")
    heads = {}
    for flag in v2.FLAGS:
        clf = LogisticRegression(C=1., solver="lbfgs", max_iter=1000)
        clf.fit(x, [r["labels"][flag] for r in train])
        heads[flag] = dict(columns=list(range(x.shape[1])), weights=clf.coef_[0].tolist(),
                           bias=float(clf.intercept_[0]))
    fitted = {"heads": {"v3": heads}}
    scores = v2.score("v3", xd, fitted["heads"], dev, "dev")
    fitted["thresholds"] = fit_thresholds(scores, targets(dev))
    write_json(REPORT / "fitted.json", fitted)
    table = compare("dev", dev, xd, fitted)
    advance = (table["v3"]["macro_f1"] > max(table[n]["macro_f1"] for n in v2.VARIANTS)
               and table["v3"]["root_only_caught"] > table["both_references"]["root_only_caught"])
    write_json(REPORT / "decision.json", dict(advance=advance,
               fitted_sha256=fingerprint(REPORT / "fitted.json"), code_sha256=fingerprint(Path(__file__)),
               rule="Strictly improve macro F1 over all four controls and later-hop root-only correct warning count over v2 both."))
    if advance:
        test, xt = inputs("test")
        compare("test", test, xt, v2.read(REPORT / "fitted.json"))
    print(json.dumps({n: [v["macro_f1"], v["root_only_caught"]] for n, v in table.items()}))
    print("Advance:", advance)


if __name__ == "__main__":
    main()
