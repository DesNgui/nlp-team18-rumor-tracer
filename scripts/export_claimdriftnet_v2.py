"""Export completed ClaimDriftNet v2 results and the small trained classifiers."""
import importlib.metadata
import json
import platform
import shutil

from rumor_tracer.models.align_claims_v2 import REPORT, RUN, VARIANTS, read
from rumor_tracer.models.fixed_split import write_json


NAMES = {
    "alignscore": "Existing AlignScore",
    "qwen_claims": "AlignScore with Qwen claims",
    "single_reference": "Trained detector using each reference separately",
    "both_references": "Trained detector using both references",
}


def export():
    dev, test = read(REPORT / "dev.json"), read(REPORT / "test.json")
    if set(test["models"]) != set(VARIANTS):
        raise ValueError("All four versions must finish before exporting.")
    for filename in ("fitted.json", "lock.json", "test_started.json"):
        shutil.copyfile(RUN / filename, REPORT / filename)
    write_json(REPORT / "environment.json", {
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "numpy", "scipy", "scikit-learn")},
    })
    lines = [
        "# ClaimDriftNet v2 results", "",
        "Training used 250 messages from 25 original stories. Thresholds used 100 development messages from 10 stories. Evaluation used 150 test messages from 15 stories.",
        "The score is the average F1 across four warnings: contradiction and addition against the previous message and original.", "",
        "| Version | Development F1 | Test F1 | Test F1 excluding hop 4 |",
        "|---|---:|---:|---:|",
    ]
    for name in VARIANTS:
        d, t = dev["models"][name], test["models"][name]
        lines.append(f"| {NAMES[name]} | {d['macro_f1_supported']:.3f} | {t['macro_f1_supported']:.3f} | {t['without_hop4']:.3f} |")
    primary = test["paired_story_comparisons"][2]
    claim_change = test["paired_story_comparisons"][0]
    lines += [
        "", f"Using Qwen claims raised the observed score by {claim_change['delta']:+.3f}. Its 95% story-resampling interval is [{claim_change['ci95'][0]:+.3f}, {claim_change['ci95'][1]:+.3f}], which includes zero. This experiment leaves the direction of the underlying improvement uncertain.",
        "", f"The two-reference detector changed test F1 by {primary['delta']:+.3f} against existing AlignScore. Its 95% story-resampling interval is [{primary['ci95'][0]:+.3f}, {primary['ci95'][1]:+.3f}].",
        "", "The classifiers use fixed logistic regression with C=1, no class weights and no feature scaling. Each receives maximum and average contradiction/addition scores across claims. All four classifiers use the same settings.",
        "Qwen and AlignScore stay frozen. Eight classifiers were trained, four per trained version. The same development threshold-selection rule applies to every version. Existing AlignScore thresholds were reproduced exactly.",
        "", "## Each warning on the test messages", "",
        "| Version | Warning | F1 | Actual positive messages | Caught | False alarms | Missed |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in VARIANTS:
        for flag, metrics in test["models"][name]["per_flag"].items():
            if metrics["supported"]:
                lines.append(f"| {NAMES[name]} | {flag} | {metrics['f1']:.3f} | {metrics['positive_labels']} | {metrics['caught']} | {metrics['false_alarms']} | {metrics['missed']} |")
    lines += [
        "", "## Does using both references help?", "",
        "These comparisons use later hops, where the original and previous message can differ. Intervals resample whole stories together 2,000 times.", "",
        "| Warnings | Two-reference minus separate-reference F1 | 95% interval |",
        "|---|---:|---|",
    ]
    for comparison in test["paired_story_comparisons"][3:]:
        lower, upper = comparison["ci95"]
        lines.append(f"| {', '.join(comparison['flags'])} | {comparison['delta']:+.3f} | [{lower:+.3f}, {upper:+.3f}] |")
    lines += [
        "", "## Files and limits", "",
        "- The experiment is in src/rumor_tracer/models/align_claims_v2.py. Run scripts/run_claimdriftnet_v2.ps1 with Stage fit, test or report.",
        "- fitted.json contains every trained coefficient, intercept, input-column list and decision threshold. lock.json records the input/code hashes frozen before test.",
        "- dev.json and test.json contain the complete metrics and paired comparisons. Raw predictions and claim evidence are in runs/claimdriftnet-v2.",
        "- Claim evidence identifies the highest AlignScore warning per claim. The message classifier also uses average scores, so a highlighted claim alone does not explain its entire decision.",
        "- Existing message annotations provide supervision. Claim explanations have no independently verified claim labels. The two-reference classifiers can output different answers at hop 1 despite identical references.",
        "- The test stories were examined in earlier work. These scores describe this existing dataset. Independent new stories are needed to confirm broader improvement.",
        "- v2 covers contradiction and addition. Required-fact coverage remains in the separate v1 pipeline.",
    ]
    (REPORT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT / "results.md")


if __name__ == "__main__":
    export()
