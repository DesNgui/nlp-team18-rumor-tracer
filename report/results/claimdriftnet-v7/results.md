# ClaimDriftNet V7 experiments

The learned combiner was selected on development. The equal-weight seven-family average had the highest historical test F1. The two choices are distinguished below.

| Model | Held-story development F1 | Test F1 | Test F1 excluding hop 4 |
|---|---:|---:|---:|
| V6 five-family average | 0.3589 | 0.3834 | 0.3524 |
| Claim-score histogram | 0.3059 | 0.3484 | 0.2880 |
| Attention using both references | 0.2841 | 0.3395 | 0.3079 |
| Attention using one reference per warning | 0.2771 | 0.3515 | 0.3096 |
| Seven-family median | 0.3392 | 0.3425 | 0.2845 |
| Seven-family average | 0.3483 | 0.3965 | 0.4071 |
| Seven-family learned combiner | 0.3630 | 0.3040 | 0.3026 |

The expanded average gained +0.0130 F1 over V6. Its exploratory 95% paired story interval is [-0.0700, +0.1142]. The interval uses 2,000 whole-story resamples and does not adjust for comparing several architectures. All seven prediction files reproduce the reported F1. V6 reproduced its earlier test decisions exactly.

## Method and interpretation

The histogram classifier counts each reference's support, contradiction and addition scores in five bins across Qwen claims. It also sees mean and maximum lexical and semantic features. It adapts the histogram idea from [SummaC](https://aclanthology.org/2022.tacl-1.10/).

The neural architecture learns attention weights for the claims and sums their warning logits. It shares weights across reference roles and averages seeds 13, 42 and 87. Its matched control removes the other reference during both training and prediction. [Attention-based multiple instance learning](https://proceedings.mlr.press/v80/ilse18a.html)

The ensemble adds histogram and two-reference attention scores to V6's five families. The fixed versions take the mean or median of development-relative ranks. The learned version fits four regularized logistic classifiers to the seven ranked outputs. [Stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1)

Each new standalone detector trains on 250 messages. For each of ten development stories in turn, ranks, ensemble weights and warning cutoffs use the other nine stories. The published score pools the ten sets of held-out decisions. Full development then calibrates the frozen models for the historical test. Some older base models had previously used development for checkpoint or model selection, so this checks the new combining stage rather than independently validating the entire historical pipeline.

A separate five-fold test within the original training data retrained the new detectors from scratch. Each rotation used 15 stories to train, five to set cutoffs and five to evaluate, balanced by source group. Pooled F1 was 0.271 for histograms, 0.276 for two-reference attention and 0.276 for separate-reference attention.

On the 120 later test hops, two-reference attention scored 0.338 versus 0.356 for its separate-reference control. The paired difference was −0.018 with a 95% interval of −0.078 to +0.058. This dataset gives no clear evidence that giving both references to this attention layer improves the warnings.

Against V6, the expanded average reduced false addition warnings against the previous message from 35 to 10, while detecting six of 14 true cases instead of 12. It detected eight of 30 additions against the original, up from five. The original 15 test stories have been used throughout model development. Fresh independently labelled stories are needed to confirm a gain.

See development.json, training_story_folds.json, test.json and paired.json for counts and comparisons. Use the baseline Python environment with PYTHONPATH=src and run rumor_tracer.models.claimdriftnet_v7 with fit then test. The trained models, frozen settings and message predictions are under runs/claimdriftnet-v7. Earlier versions are in [the experiment history](../claimdriftnet_progress.md).
