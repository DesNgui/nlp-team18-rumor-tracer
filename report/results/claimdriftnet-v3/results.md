# ClaimDriftNet v3 results

V3 uses the eight v2 scores plus six features that compare the same claim across the previous message and original. Four logistic classifiers learned from the same 250 training messages. The 100 development messages set the thresholds. The best development control scored 0.425403 and v3 scored 0.425524. On hops 2–5, v3 identified seven of 24 original-only warning instances versus four for v2. Both strict development criteria passed and the fitted parameters were saved before evaluating the 150 historical test messages.

| Model | Dev F1 | Test F1 | Original-only warnings caught on test, out of 42 | Original-only false alarms |
|---|---:|---:|---:|---:|
| AlignScore | .424 | .336 | 8 | 25 |
| Qwen claims with AlignScore | .408 | .351 | 20 | 69 |
| Trained separate references | .392 | .347 | 13 | 35 |
| V2 trained both references | .425 | .328 | 6 | 14 |
| V3 trained both references | .426 | .339 | 9 | 26 |

Original-only counts treat contradiction and addition as separate warnings. A correct warning requires the original flag to be on and the corresponding previous-message flag to be off. For contradictions against the previous message, both v2 and v3 caught 14 of 20 on test. False alarms fell from 65 to 48. For original-only warnings, v3 caught three more but made 12 more false alarms.

The v3 minus v2 F1 difference was +0.011. Its 95% interval from 2,000 paired story resamples was −0.020 to +0.038. Fifteen previously examined test stories provide limited evidence of general improvement.

The [training addition review](additions_review.md) covers all 20 positive training messages. The model appears to have access to most candidate wording. Causal interpretations and the difference between explicit and implied facts need clearer annotation examples.

Run `python -m rumor_tracer.models.claimdriftnet_v3` with the repository's baseline environment and `PYTHONPATH=src`. This uses the saved v2 evidence and predictions. This directory contains the fitted parameters, advancement decision and per-warning metrics. The v3 run folder contains the winning claim for each of the six patterns and the message predictions.
