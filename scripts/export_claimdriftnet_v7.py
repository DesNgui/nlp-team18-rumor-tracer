"""Audit V7 predictions and export the experiment comparison."""
from sklearn.metrics import f1_score
import numpy as np
from rumor_tracer.models import claimdriftnet_v7 as exp


def main():
    report=exp.REPORT
    read=exp.v4.v2.read
    rows=exp.read_jsonl(exp.v4.ROOT/"data/splits/test.jsonl")
    gold=exp.targets(rows)[:,exp.COLS]
    methods=read(report/"test.json")
    dev=read(report/"development.json")
    labels={"v6_rank":"V6 five-family average","histogram":"Claim-score histogram",
            "attention":"Attention using both references","attention_separate":"Attention using one reference per warning",
            "median_rank":"Seven-family median","expanded_rank":"Seven-family average","stacked":"Seven-family learned combiner"}
    predictions={}
    lines=["# ClaimDriftNet V7 experiments","","The learned combiner was selected on development. The equal-weight seven-family average had the highest historical test F1. The two choices are distinguished below.","",
           "| Model | Held-story development F1 | Test F1 | Test F1 excluding hop 4 |",
           "|---|---:|---:|---:|"]
    for name,m in methods.items():
        records=exp.read_jsonl(exp.RUN/f"{name}_test.jsonl")
        assert [r["row_id"] for r in records]==[r["row_id"] for r in rows]
        predictions[name]=np.array([[r["predictions"][k] or 0 for k in exp.v4.v2.LABELS] for r in records])
        p=predictions[name][:,exp.COLS]
        np.testing.assert_allclose(f1_score(gold,p,average="macro"),m["macro_f1"])
        no4=np.array([r["hop"]!=4 for r in rows])
        np.testing.assert_allclose(f1_score(gold[no4],p[no4],average="macro"),m["without_hop4"])
        lines.append(f"| {labels[name]} | {dev[name]['macro_f1']:.4f} | {m['macro_f1']:.4f} | {m['without_hop4']:.4f} |")
    old=exp.read_jsonl(exp.v6.RUN/"preds_test.jsonl")
    assert [r["row_id"] for r in old]==[r["row_id"] for r in rows]
    np.testing.assert_equal(predictions["v6_rank"],[[r["predictions"][k] or 0 for k in exp.v4.v2.LABELS] for r in old])
    extra=exp.paired_context_comparison(rows,[predictions["expanded_rank"]],[predictions["v6_rank"]],exp.COLS)
    exp.write_json(report/"exploratory_comparison.json",extra)
    low,high=extra["difference_ci95"]
    lines.extend(["",f"The expanded average gained {extra['difference']:+.4f} F1 over V6. Its exploratory 95% paired story interval is [{low:+.4f}, {high:+.4f}]. The interval uses 2,000 whole-story resamples and does not adjust for comparing several architectures. All seven prediction files reproduce the reported F1. V6 reproduced its earlier test decisions exactly.",
        "", "## Method and interpretation","",
        "The histogram classifier counts each reference's support, contradiction and addition scores in five bins across Qwen claims. It also sees mean and maximum lexical and semantic features. It adapts the histogram idea from [SummaC](https://aclanthology.org/2022.tacl-1.10/).",
        "", "The neural architecture learns attention weights for the claims and sums their warning logits. It shares weights across reference roles and averages seeds 13, 42 and 87. Its matched control removes the other reference during both training and prediction. [Attention-based multiple instance learning](https://proceedings.mlr.press/v80/ilse18a.html)",
        "", "The ensemble adds histogram and two-reference attention scores to V6's five families. The fixed versions take the mean or median of development-relative ranks. The learned version fits four regularized logistic classifiers to the seven ranked outputs. [Stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1)",
        "", "Each new standalone detector trains on 250 messages. For each of ten development stories in turn, ranks, ensemble weights and warning cutoffs use the other nine stories. The published score pools the ten sets of held-out decisions. Full development then calibrates the frozen models for the historical test. Some older base models had previously used development for checkpoint or model selection, so this checks the new combining stage rather than independently validating the entire historical pipeline.",
        "", "A separate five-fold test within the original training data retrained the new detectors from scratch. Each rotation used 15 stories to train, five to set cutoffs and five to evaluate, balanced by source group. Pooled F1 was 0.271 for histograms, 0.276 for two-reference attention and 0.276 for separate-reference attention.",
        "", "On the 120 later test hops, two-reference attention scored 0.338 versus 0.356 for its separate-reference control. The paired difference was −0.018 with a 95% interval of −0.078 to +0.058. This dataset gives no clear evidence that giving both references to this attention layer improves the warnings.",
        "", "Against V6, the expanded average reduced false addition warnings against the previous message from 35 to 10, while detecting six of 14 true cases instead of 12. It detected eight of 30 additions against the original, up from five. The original 15 test stories have been used throughout model development. Fresh independently labelled stories are needed to confirm a gain.",
        "", "See development.json, training_story_folds.json, test.json and paired.json for counts and comparisons. Use the baseline Python environment with PYTHONPATH=src and run rumor_tracer.models.claimdriftnet_v7 with fit then test. The trained models, frozen settings and message predictions are under runs/claimdriftnet-v7. Earlier versions are in [the experiment history](../claimdriftnet_progress.md)."])
    (report/"results.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(extra)


if __name__=="__main__":
    main()
