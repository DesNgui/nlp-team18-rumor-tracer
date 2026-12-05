"""ClaimDriftNet v2. Run fit to lock development choices, then test to score them."""
import argparse
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from rt_baselines.alignscore import AlignScoreBaseline
from rt_baselines.schema import LABEL_KEY, LABELS as FLAGS, item_from_dict
from rumor_tracer.eval.fixed_split import (
    LABELS, decisions, evaluate, fingerprint, fit_thresholds, load_fixed_data,
    paired_context_comparison, read_jsonl, save_predictions, targets,
)
from rumor_tracer.models.claim_experiment import six_scores
from rumor_tracer.models.fixed_split import write_json
from rumor_tracer.paths import CLAIMS, ROOT, RUNS, TEST_LOG

RUN = RUNS / "claimdriftnet-v2"
REPORT = ROOT / "report/results/claimdriftnet-v2"
BASELINE = RUNS / "fixed-split-v1/alignscore/both/seed-18"
VARIANTS = ("alignscore", "qwen_claims", "single_reference", "both_references")
COLUMNS = tuple(LABELS.index(flag) for flag in FLAGS)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def provenance():
    paths = [Path(__file__), CLAIMS / "messages.jsonl", BASELINE / "thresholds.json",
             BASELINE / "preds_dev.jsonl", BASELINE / "preds_test.jsonl"]
    for split in ("train", "dev", "test"):
        paths.append(ROOT / "data/splits" / f"{split}.jsonl")
    for module in ("rt_baselines/alignscore", "rt_baselines/schema", "rt_baselines/text",
                   "rumor_tracer/eval/fixed_split", "rumor_tracer/models/claim_experiment"):
        paths.append(ROOT / "src" / (module + ".py"))
    return {path.relative_to(ROOT).as_posix(): fingerprint(path) for path in paths}


def summarize_claims(scored):
    """Feature order per reference: max/mean contradiction, max/mean addition."""
    features = []
    highlights = {}
    for flag, (ref, kind) in LABEL_KEY.items():
        values = np.asarray([c[ref][kind] for c in scored], float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f"Missing claim evidence for {flag}")
        winner = scored[int(values.argmax())]
        features.extend([float(values.max()), float(values.mean())])
        highlights[flag] = {"claim_id": winner["claim_id"], "text": winner["child_claim"],
                            "score": float(values.max())}
    return features, highlights


def extract_features(model, rows, cache, split):
    features = []
    path = RUN / f"evidence_{split}.jsonl"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for i, row in enumerate(rows, 1):
            claims = cache[row["child_text"]]
            item = item_from_dict({**row, "child_claims": claims})
            scored = model._claims(item, "both")
            vector, highlights = summarize_claims(scored)
            features.append(vector)
            stream.write(json.dumps({"row_id": row["row_id"], "claims": scored,
                                     "highest_per_warning": highlights}) + "\n")
            if i % 50 == 0:
                print(f"{split}: scored {i}/{len(rows)} messages", flush=True)
    temporary.replace(path)
    return np.asarray(features, float)


def columns_for(variant, flag):
    if variant == "both_references":
        return list(range(8))
    if variant != "single_reference":
        raise ValueError(f"No classifier for {variant}")
    start = 0 if LABEL_KEY[flag][0] == "parent" else 4
    return list(range(start, start + 4))


def fit_heads(features, rows, variant):
    heads = {}
    for flag in FLAGS:
        columns = columns_for(variant, flag)
        classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        x = features[:, columns]
        classifier.fit(x, [r["labels"][flag] for r in rows])
        weights = classifier.coef_[0]
        bias = float(classifier.intercept_[0])
        heads[flag] = {"columns": columns, "weights": weights.tolist(), "bias": bias}
        np.testing.assert_allclose(expit(x @ weights + bias), classifier.predict_proba(x)[:, 1])
    return heads


def score(variant, features, heads, rows, split):
    if variant == "alignscore":
        baseline = read_jsonl(BASELINE / f"preds_{split}.jsonl")
        if [r["row_id"] for r in baseline] != [r["row_id"] for r in rows]:
            raise ValueError("Existing AlignScore predictions differ in message membership or order")
        return six_scores([[r["scores"][flag] for flag in FLAGS] for r in baseline])
    if variant == "qwen_claims":
        return six_scores(features[:, ::2])
    probabilities = []
    for flag in FLAGS:
        head = heads[variant][flag]
        probabilities.append(expit(features[:, head["columns"]] @ head["weights"] + head["bias"]))
    return six_scores(np.column_stack(probabilities))


def evaluate_versions(rows, scores, thresholds, split):
    reports, predictions = {}, {}
    gold = targets(rows).astype(int)
    later = np.array([r["hop"] > 1 for r in rows])
    without_four = np.array([r["hop"] != 4 for r in rows])
    for name in VARIANTS:
        values, cuts = scores[name], thresholds[name]
        pred = decisions(values, cuts)
        predictions[name] = pred
        result = evaluate(rows, values, cuts, bootstrap=0)
        for col in COLUMNS:
            flag = result["per_flag"][LABELS[col]]
            flag["caught"] = int((pred[:, col] * gold[:, col]).sum())
            flag["false_alarms"] = flag["predicted_positive"] - flag["caught"]
            flag["missed"] = flag["positive_labels"] - flag["caught"]
        for group, mask in (("later_hops", later), ("without_hop4", without_four)):
            subset = [r for r, selected in zip(rows, mask) if selected]
            result[group] = evaluate(subset, values[mask], cuts, bootstrap=0)["macro_f1_supported"]
        reports[name] = result
        save_predictions(RUN / f"{name}_{split}.jsonl", rows, values, cuts, name,
                         "per_warning_reference" if name == "single_reference" else "both", 18)
    comparisons = []
    def compare(first, second, mask, cols, subset_name):
        subset = [r for r, keep in zip(rows, mask) if keep]
        paired = paired_context_comparison(subset, [predictions[first][mask]],
                                           [predictions[second][mask]], cols)
        comparisons.append({"first": first, "second": second, "subset": subset_name,
                            "delta": paired["difference"], "ci95": paired["difference_ci95"],
                            "flags": paired["flags"], "messages": len(subset)})
    for name in VARIANTS[1:]:
        compare(name, "alignscore", np.ones(len(rows), bool), COLUMNS, "all")
    for cols in (COLUMNS, COLUMNS[:2], COLUMNS[2:]):
        compare("both_references", "single_reference", later, cols, "later_hops")
    output = {"split": split, "models": reports, "paired_story_comparisons": comparisons}
    write_json(REPORT / f"{split}.json", output)
    for name in VARIANTS:
        print(f"{split} {name}: {reports[name]['macro_f1_supported']:.4f}", flush=True)


def run(stage):
    RUN.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    lock_path = RUN / "lock.json"
    started = RUN / "test_started.json"
    if stage == "fit" and started.exists():
        raise ValueError("This run already opened test. Its fitted classifiers are locked.")
    if stage == "test" and not lock_path.exists():
        raise ValueError("Complete the development stage before testing.")
    source_hashes = provenance()
    if stage == "test":
        lock = read(lock_path)
        if source_hashes != lock["sources"] or fingerprint(RUN / "fitted.json") != lock["fitted_sha256"]:
            raise ValueError("Changed inputs, code or fitted parameters since development.")
        if started.exists() and read(started)["lock_sha256"] != fingerprint(lock_path):
            raise ValueError("Development lock changed after opening test.")
        if started.exists() and (REPORT / "test.json").exists():
            print("Locked test results already exist.")
            return
    raw, manifest = load_fixed_data(ROOT)
    audit = read(CLAIMS / "preparation_audit.json")
    if (audit["claims_sha256"] != fingerprint(CLAIMS / "messages.jsonl")
            or audit["dataset_sha256"] != manifest["hops_sha256"]):
        raise ValueError("Claim cache differs from the audited extraction.")
    cache = {m["text"]: m["claims"] for m in read_jsonl(CLAIMS / "messages.jsonl")}
    model = AlignScoreBaseline(size="base", batch_size=4)
    if stage == "fit":
        train = extract_features(model, raw["train"], cache, "train")
        dev = extract_features(model, raw["dev"], cache, "dev")
        heads = {name: fit_heads(train, raw["train"], name) for name in VARIANTS[2:]}
        scores = {n: score(n, dev, heads, raw["dev"], "dev") for n in VARIANTS}
        thresholds = {n: fit_thresholds(s, targets(raw["dev"])) for n, s in scores.items()}
        original = read(BASELINE / "thresholds.json")["values"]
        if any(thresholds["alignscore"][i] != original[i] for i in COLUMNS):
            raise ValueError("Baseline threshold reproduction failed.")
        write_json(RUN / "fitted.json", {"heads": heads, "thresholds": thresholds})
        evaluate_versions(raw["dev"], scores, thresholds, "dev")
        write_json(lock_path, {"sources": source_hashes, "fitted_sha256": fingerprint(RUN / "fitted.json"),
                               "primary": "both_references versus alignscore, four-warning macro F1",
                               "context": "both versus single on hops 2-5; paired 2000 story draws"})
    else:
        if not started.exists():
            write_json(started, {"lock_sha256": fingerprint(lock_path)})
        line = f"| {date.today().isoformat()} | {RUN.name} | local run | Four versions locked after development |"
        if f"| {RUN.name} |" not in TEST_LOG.read_text(encoding="utf-8"):
            with TEST_LOG.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        fitted = read(RUN / "fitted.json")
        test = extract_features(model, raw["test"], cache, "test")
        scores = {n: score(n, test, fitted["heads"], raw["test"], "test") for n in VARIANTS}
        evaluate_versions(raw["test"], scores, fitted["thresholds"], "test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    run(parser.parse_args().stage)
