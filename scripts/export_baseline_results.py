"""Copy compact, complete baseline results out of git-ignored runs/ for review."""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="fixed-split-v1")
    args = parser.parse_args()
    if Path(args.run).name != args.run:
        parser.error("Use a single run name")
    run = ROOT / "runs" / args.run
    spec = json.loads((run / "spec.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    trained = {"tfidf_message_lr", "sbert_message_lr", "deberta_ft"}
    expected = sum(len(spec["config"]["contexts"]) * (len(spec["config"]["training_seeds"]) if name in trained else 1)
                   for name in spec["config"]["models"]) + 3
    if len(summary["individual_runs"]) != expected:
        raise SystemExit(f"Only {len(summary['individual_runs'])}/{expected} test jobs complete; refusing a final result export.")
    out = ROOT / "report/results" / args.run
    out.mkdir(parents=True, exist_ok=True)
    compact = {"run": args.run, "spec": spec, "aggregate_results": summary["rows"],
               "completed_test_jobs": expected, "split_messages": {"train": 250, "dev": 100, "test": 150},
               "limitations": ["Whole-message baseline, not ClaimDriftNet", "Only seven messages received targeted annotation corrections",
                               "Reserved test passages had been inspected in prior exploratory work"],
               "individual_metrics_location": f"runs/{args.run}/<model>/<context>/seed-<n>/metrics_test.json"}
    (out / "summary.json").write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    for name in ("context_comparisons.json", "protocol_amendment.json", "input_length_audit.json", "tokenizer_reload_check.json"):
        if (run / name).exists():
            shutil.copyfile(run / name, out / name)
    lines = ["# Baselines on the fixed passage split", "", "250 learning messages; 100 settings messages; 150 reserved test messages. Settings were fixed before test scoring.",
             "", "Trainable models: mean +/- standard deviation over seeds 13, 42, 87. Frozen models have one deterministic run. All rows below use both references.",
             "", "| Model | F1, six flags | AUROC, six flags | F1, common four | AUROC, common four |", "|---|---:|---:|---:|---:|"]
    def fmt(value):
        if value is None:
            return "not supported"
        return f"{value['mean']:.3f}" + (f" +/- {value['std']:.3f}" if value["std"] >= .0005 else "")
    for row in summary["rows"]:
        if row["context"] != "both":
            continue
        auc = row["mean_auroc_supported"] if row["macro_f1_six"] is not None else None
        lines.append(f"| {row['model']} | {fmt(row['macro_f1_six'])} | {fmt(auc)} | {fmt(row['macro_f1_common_four'])} | {fmt(row['mean_auroc_common_four'])} |")
    lines += ["", "Common-four means addition/omission against previous/original, excluding contradiction for every model. F1 is positive-class F1 averaged over flags, not accuracy.",
              "", "The message-level TF-IDF/SBERT classifiers train on the actual 250 messages. Their historical sentence-level counterparts used synthetic data and are different experiments.",
              "", "Fine-tuned DeBERTa updates the full encoder with six message outputs. Frozen NLI and AlignScore use base-sized checkpoints; these are not the historical large-checkpoint results.",
              "", "Individual metrics, thresholds, selected checkpoints, later-hop results and results without hop 4 are preserved under the run directory. Context comparisons use matched later-hop examples and relevant task flags with passage-paired intervals.",
              "", "Only seven messages received targeted annotation corrections, and these test passages were inspected in earlier exploratory work. These scores describe this fixed reservation and current labels, not an independently collected unseen gold dataset."]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
