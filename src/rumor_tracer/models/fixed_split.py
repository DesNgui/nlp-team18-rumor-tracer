"""Separate fit/dev and test stages for the fixed passage split.

python -m rumor_tracer.models.fixed_split fit --run fixed-split-v1
python -m rumor_tracer.models.fixed_split test --run fixed-split-v1
"""
import argparse
import gc
import importlib.metadata
import json
import os
import pickle
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from rumor_tracer.eval.fixed_split import (LABELS, evaluate, fingerprint, fit_thresholds,
                                           load_fixed_data, save_predictions, targets, paired_context_comparison)
from rumor_tracer.models.message_baselines import MessageLogReg, frozen_scores
from rumor_tracer.paths import ROOT, RUNS

TRAINED = {"tfidf_message_lr", "sbert_message_lr", "deberta_ft"}
FROZEN = {"sbert_cosine", "nli_zeroshot", "alignscore"}
DIAGNOSTICS = ("flag_every_message", "length_change", "hop4_indicator")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def free_memory():
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tasks(config):
    for model in config["models"]:
        for context in config["contexts"]:
            for seed in config["training_seeds"] if model in TRAINED else [18]:
                yield model, context, seed


def folder_for(out, model, context, seed):
    return out / model / context / f"seed-{seed}"


def build_frozen(name, config):
    from rt_baselines.registry import build
    if name == "nli_zeroshot":
        return build(name, model_name=config["checkpoint"], batch_size=4)
    if name == "alignscore":
        return build(name, size=config["alignscore_size"], batch_size=4)
    return build(name, encoder=config["encoder"], device="cpu", batch_size=16)


def diagnostic_scores(name, rows):
    if name == "flag_every_message":
        return np.ones((len(rows), 6))
    if name == "hop4_indicator":
        return np.repeat(np.array([[float(r["hop"] == 4)] for r in rows]), 6, axis=1)
    scores = np.full((len(rows), 6), np.nan)
    for i, row in enumerate(rows):
        for offset, ref in ((0, "parent"), (3, "root")):
            ratio = len(row["child_text"].split()) / max(1, len(row[ref + "_text"].split()))
            scores[i, offset + 1] = np.clip(ratio - 1, 0, 1)
            scores[i, offset + 2] = np.clip(1 - ratio, 0, 1)
    return scores


def fit_diagnostics(out, data):
    for name in DIAGNOSTICS:
        folder = folder_for(out, name, "both", 18)
        if (folder / "fit_complete.json").exists():
            continue
        scores = diagnostic_scores(name, data["dev"])
        thresholds = [.5] * 6 if name == "flag_every_message" else fit_thresholds(scores, targets(data["dev"]))
        write_json(folder / "thresholds.json", {"selected_on": "predeclared" if name == "flag_every_message" else "dev", "values": thresholds})
        write_json(folder / "fit_complete.json", {"thresholds_sha256": fingerprint(folder / "thresholds.json")})


def test_diagnostics(out, data, config):
    for name in DIAGNOSTICS:
        folder = folder_for(out, name, "both", 18)
        if (folder / "metrics_test.json").exists():
            continue
        thresholds = json.loads((folder / "thresholds.json").read_text())["values"]
        scores = diagnostic_scores(name, data["test"])
        result = evaluate(data["test"], scores, thresholds, config["bootstrap_passages"])
        result.update({"model": name, "context": "both", "training_seed": 18, "diagnostic": True})
        save_predictions(folder / "preds_test.jsonl", data["test"], scores, thresholds, name, "both", 18)
        write_json(folder / "metrics_test.json", result)


def fit_one(model_name, context, seed, config, data, folder):
    started = time.time()
    folder.mkdir(parents=True, exist_ok=True)
    if model_name == "deberta_ft":
        from rumor_tracer.models.deberta import train
        scores = train(data["train"], data["dev"], context, seed, config, folder)
        info = {"training": "full DeBERTa fine-tuning on six whole-message labels", "training_messages": len(data["train"])}
    elif model_name in TRAINED:
        model = MessageLogReg("tfidf" if model_name == "tfidf_message_lr" else "sbert", seed)
        model.fit(data["train"], targets(data["train"]), context)
        scores = model.predict(data["dev"])
        with (folder / "model.pkl").open("wb") as stream:
            pickle.dump(model, stream)
        info = {"training": "whole-message classifier; encoder frozen where applicable", "training_messages": len(data["train"])}
        del model
    else:
        model = build_frozen(model_name, config)
        scores = frozen_scores(model, data["dev"], context)
        info = {"training": "no weight updates; dev-only decision thresholds", "training_messages": 0}
        del model
    thresholds = fit_thresholds(scores, targets(data["dev"]))
    write_json(folder / "thresholds.json", {"selected_on": "dev", "messages": len(data["dev"]),
                                            "labels": list(LABELS), "values": thresholds})
    save_predictions(folder / "preds_dev.jsonl", data["dev"], scores, thresholds, model_name, context, seed)
    write_json(folder / "metrics_dev.json", evaluate(data["dev"], scores, thresholds, bootstrap=0))
    info.update({"model": model_name, "context": context, "seed": seed, "elapsed_seconds": time.time() - started,
                 "dev_predictions_sha256": fingerprint(folder / "preds_dev.jsonl"),
                 "thresholds_sha256": fingerprint(folder / "thresholds.json")})
    write_json(folder / "fit_complete.json", info)
    free_memory()
    print(f"FIT COMPLETE {model_name}/{context}/{seed}: {info['elapsed_seconds']:.1f}s", flush=True)


def test_one(model_name, context, seed, config, data, folder):
    started = time.time()
    fit = json.loads((folder / "fit_complete.json").read_text())
    if fingerprint(folder / "thresholds.json") != fit["thresholds_sha256"]:
        raise ValueError("Thresholds changed after fit completed.")
    thresholds = json.loads((folder / "thresholds.json").read_text())["values"]
    if model_name == "deberta_ft":
        from rumor_tracer.models.deberta import predict
        scores = predict(folder / "checkpoint", data["test"], context, config)
    elif model_name in TRAINED:
        with (folder / "model.pkl").open("rb") as stream:
            model = pickle.load(stream)  # only a file made by this local fit stage
        scores = model.predict(data["test"])
        del model
    else:
        model = build_frozen(model_name, config)
        scores = frozen_scores(model, data["test"], context)
        del model
    save_predictions(folder / "preds_test.jsonl", data["test"], scores, thresholds, model_name, context, seed)
    result = evaluate(data["test"], scores, thresholds, config["bootstrap_passages"])
    for name, indexes in (("later_hops", [i for i, r in enumerate(data["test"]) if r["hop"] > 1]),
                          ("without_hop4", [i for i, r in enumerate(data["test"]) if r["hop"] != 4])):
        result[name] = evaluate([data["test"][i] for i in indexes], scores[indexes], thresholds, config["bootstrap_passages"])
    result.update({"model": model_name, "context": context, "training_seed": seed,
                   "thresholds_selected_on": "dev only", "elapsed_seconds": time.time() - started})
    write_json(folder / "metrics_test.json", result)
    free_memory()
    print(f"TEST COMPLETE {model_name}/{context}/{seed}: F1={result['macro_f1_supported']:.4f}", flush=True)


def summary(out, config):
    results = []
    for model, context, seed in list(tasks(config)) + [(name, "both", 18) for name in DIAGNOSTICS]:
        path = folder_for(out, model, context, seed) / "metrics_test.json"
        if path.exists():
            results.append(json.loads(path.read_text()))
    rows = []
    for model in config["models"] + list(DIAGNOSTICS):
        for context in config["contexts"]:
            subset = [r for r in results if r["model"] == model and r["context"] == context]
            if not subset:
                continue
            row = {"model": model, "context": context, "completed_training_seeds": len(subset)}
            for metric in ("macro_f1_six", "macro_f1_supported", "macro_f1_common_four", "mean_auroc_supported", "mean_auroc_common_four"):
                values = [r[metric] for r in subset if r[metric] is not None]
                row[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))} if values else None
            rows.append(row)
    write_json(out / "summary.json", {"protocol": "fixed passage split; thresholds chosen on dev only", "rows": rows, "individual_runs": results})
    lines = ["# Fixed-split baseline results", "", "Training: 250 messages; settings: 100; test: 150. All test choices were frozen at the end of fit.",
             "", "F1 is the average positive-class F1 over flags. Four-flag results exclude contradiction for every model. Mean/std describe training seeds, not passage uncertainty.",
             "", "| Model | Input | Seeds | F1, all six | F1, common four | AUROC, common four |", "|---|---|---:|---:|---:|---:|"]
    def fmt(v):
        return "unsupported" if v is None else f"{v['mean']:.3f} +/- {v['std']:.3f}"
    for row in rows:
        lines.append(f"| {row['model']} | {row['context']} | {row['completed_training_seeds']} | {fmt(row['macro_f1_six'])} | {fmt(row['macro_f1_common_four'])} | {fmt(row['mean_auroc_common_four'])} |")
    lines += ["", "No fixed-split score here certifies unreviewed annotations or makes previously inspected passages historically unseen.",
              "The neural classifier is a whole-message DeBERTa baseline, not ClaimDriftNet. Claim extraction/alignment and factual-feature fusion are not included."]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    compare_contexts(out, config)
    return rows


def compare_contexts(out, config):
    from rumor_tracer.eval.fixed_split import read_jsonl
    data, _ = load_fixed_data(ROOT)
    later = [r for r in data["test"] if r["hop"] > 1]
    comparisons = []
    for model in config["models"]:
        seeds = config["training_seeds"] if model in TRAINED else [18]
        for single, columns in (("parent", (0, 1, 2)), ("root", (3, 4, 5))):
            predictions = {"both": [], single: []}
            for context in predictions:
                for seed in seeds:
                    path = folder_for(out, model, context, seed) / "preds_test.jsonl"
                    if not path.exists():
                        continue
                    records = {r["row_id"]: r for r in read_jsonl(path)}
                    # Cosine cannot predict contradiction; use identical supported flags in this comparison.
                    supported = tuple(k for k in columns if all(records[r["row_id"]]["predictions"][LABELS[k]] is not None for r in later))
                    values = np.array([[records[r["row_id"]]["predictions"][label] or 0 for label in LABELS] for r in later])
                    predictions[context].append(values)
            if len(predictions["both"]) != len(seeds) or len(predictions[single]) != len(seeds):
                continue
            result = paired_context_comparison(later, predictions["both"], predictions[single], supported,
                                               config["bootstrap_passages"])
            result.update({"model": model, "single_context": single, "training_seeds": seeds,
                           "interpretation": "same task flags; later hops only; difference is both minus single"})
            comparisons.append(result)
    write_json(out / "context_comparisons.json", comparisons)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "test", "summary"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--config", default=str(ROOT / "configs/models/fixed_split_baselines.yaml"))
    parser.add_argument("--only-model", help="process one configured model; useful for separate GPU processes")
    parser.add_argument("--only-context", choices=["parent", "root", "both"])
    parser.add_argument("--only-seed", type=int)
    args = parser.parse_args(argv)
    if Path(args.run).name != args.run or args.run in (".", ".."):
        parser.error("--run must be a single folder name")
    # Windows without symlink privileges: use copies in the model cache instead.
    if os.name == "nt":
        import huggingface_hub.file_download as hub_files
        hub_files.are_symlinks_supported = lambda cache_dir=None: False
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    torch.set_num_threads(4)
    data, manifest = load_fixed_data(ROOT)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if set(config["models"]) - (TRAINED | FROZEN):
        raise ValueError("Unknown configured model.")
    out = RUNS / args.run
    spec = {"config": config, "dataset_sha256": manifest["hops_sha256"], "source_sha256": manifest["source_sha256"],
            "membership_sha256": fingerprint(ROOT / "data/splits/family_splits.json")}
    if (out / "spec.json").exists():
        if json.loads((out / "spec.json").read_text()) != spec:
            raise ValueError("This run name has a different configuration or dataset. Use a new run name.")
    elif args.stage != "fit":
        raise ValueError("Fit must finish before test or summary.")
    else:
        write_json(out / "spec.json", spec)
        write_json(out / "environment.json", {"created_at": datetime.now(timezone.utc).isoformat(),
                   "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "sentence-transformers", "numpy", "scikit-learn")},
                   "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                   "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   "working_diff_sha256": __import__("hashlib").sha256(subprocess.check_output(["git", "diff"], cwd=ROOT)).hexdigest(),
                   "source_hashes": {str(p.relative_to(ROOT)): fingerprint(p) for p in [Path(__file__), ROOT / "src/rumor_tracer/models/deberta.py", ROOT / "src/rumor_tracer/models/message_baselines.py", ROOT / "src/rumor_tracer/eval/fixed_split.py"]}})
    all_tasks = list(tasks(config))
    selected = [t for t in all_tasks if (not args.only_model or t[0] == args.only_model)
                and (not args.only_context or t[1] == args.only_context) and (args.only_seed is None or t[2] == args.only_seed)]
    if not selected:
        raise ValueError("Filters select no configured task.")
    if args.stage == "test":
        missing = [t for t in all_tasks if not (folder_for(out, *t) / "fit_complete.json").exists()]
        if missing:
            raise ValueError(f"All configured fits/settings must finish before ANY test scoring. Missing: {missing}")
        if any(not (folder_for(out, name, "both", 18) / "fit_complete.json").exists() for name in DIAGNOSTICS):
            raise ValueError("Diagnostic settings must also be fixed before test.")
        if not (out / "test_started.json").exists():
            write_json(out / "test_started.json", {"started_at": datetime.now(timezone.utc).isoformat(),
                       "fit_tasks_completed": len(all_tasks), "thresholds_selected_on": "dev only",
                       "dataset_sha256": manifest["hops_sha256"],
                       "source_hashes_at_test_start": {str(p.relative_to(ROOT)): fingerprint(p) for p in
                           [Path(__file__), ROOT / "src/rumor_tracer/models/deberta.py", ROOT / "src/rumor_tracer/models/message_baselines.py", ROOT / "src/rumor_tracer/eval/fixed_split.py"]}})
            with (RUNS / "TEST_LOG.md").open("a", encoding="utf-8") as stream:
                stream.write(f"| {datetime.now(timezone.utc).astimezone(__import__('zoneinfo').ZoneInfo('Asia/Singapore')).date()} | {args.run} | local run | Fixed-split test; all dev settings frozen first |\n")
        test_diagnostics(out, data, config)
    if args.stage == "fit":
        fit_diagnostics(out, data)
    for model, context, seed in selected:
        folder = folder_for(out, model, context, seed)
        if args.stage == "fit" and not (folder / "fit_complete.json").exists():
            print(f"FIT START {model}/{context}/{seed}", flush=True)
            fit_one(model, context, seed, config, data, folder)
        elif args.stage == "test" and not (folder / "metrics_test.json").exists():
            test_one(model, context, seed, config, data, folder)
    if args.stage in ("test", "summary"):
        summary(out, config)


if __name__ == "__main__":
    main()
