# ClaimDriftNet v2 results

Training used 250 messages from 25 original stories. Thresholds used 100 development messages from 10 stories. Evaluation used 150 test messages from 15 stories.
The score is the average F1 across four warnings: contradiction and addition against the previous message and original.

| Version | Development F1 | Test F1 | Test F1 excluding hop 4 |
|---|---:|---:|---:|
| Existing AlignScore | 0.424 | 0.336 | 0.253 |
| AlignScore with Qwen claims | 0.408 | 0.351 | 0.324 |
| Trained detector using each reference separately | 0.392 | 0.347 | 0.293 |
| Trained detector using both references | 0.425 | 0.328 | 0.241 |

Using Qwen claims raised the observed score by +0.016. Its 95% story-resampling interval is [-0.079, +0.117], which includes zero. This experiment leaves the direction of the underlying improvement uncertain.

The two-reference detector changed test F1 by -0.007 against existing AlignScore. Its 95% story-resampling interval is [-0.098, +0.094].

The classifiers use fixed logistic regression with C=1, no class weights and no feature scaling. Each receives maximum and average contradiction/addition scores across claims. All four classifiers use the same settings.
Qwen and AlignScore stay frozen. Eight classifiers were trained, four per trained version. The same development threshold-selection rule applies to every version. Existing AlignScore thresholds were reproduced exactly.

## Each warning on the test messages

| Version | Warning | F1 | Actual positive messages | Caught | False alarms | Missed |
|---|---|---:|---:|---:|---:|---:|
| Existing AlignScore | parent_contradiction | 0.308 | 20 | 14 | 57 | 6 |
| Existing AlignScore | parent_addition | 0.367 | 14 | 9 | 26 | 5 |
| Existing AlignScore | root_contradiction | 0.432 | 42 | 24 | 45 | 18 |
| Existing AlignScore | root_addition | 0.235 | 30 | 6 | 15 | 24 |
| AlignScore with Qwen claims | parent_contradiction | 0.229 | 20 | 4 | 11 | 16 |
| AlignScore with Qwen claims | parent_addition | 0.370 | 14 | 5 | 8 | 9 |
| AlignScore with Qwen claims | root_contradiction | 0.496 | 42 | 34 | 61 | 8 |
| AlignScore with Qwen claims | root_addition | 0.310 | 30 | 9 | 19 | 21 |
| Trained detector using each reference separately | parent_contradiction | 0.314 | 20 | 11 | 39 | 9 |
| Trained detector using each reference separately | parent_addition | 0.264 | 14 | 7 | 32 | 7 |
| Trained detector using each reference separately | root_contradiction | 0.542 | 42 | 32 | 44 | 10 |
| Trained detector using each reference separately | root_addition | 0.267 | 30 | 8 | 22 | 22 |
| Trained detector using both references | parent_contradiction | 0.283 | 20 | 14 | 65 | 6 |
| Trained detector using both references | parent_addition | 0.242 | 14 | 4 | 15 | 10 |
| Trained detector using both references | root_contradiction | 0.521 | 42 | 31 | 46 | 11 |
| Trained detector using both references | root_addition | 0.267 | 30 | 8 | 22 | 22 |

## Does using both references help?

These comparisons use later hops, where the original and previous message can differ. Intervals resample whole stories together 2,000 times.

| Warnings | Two-reference minus separate-reference F1 | 95% interval |
|---|---:|---|
| parent_contradiction, parent_addition, root_contradiction, root_addition | -0.018 | [-0.075, +0.025] |
| parent_contradiction, parent_addition | -0.028 | [-0.148, +0.060] |
| root_contradiction, root_addition | -0.007 | [-0.024, +0.006] |

## Files and limits

- The experiment is in src/rumor_tracer/models/align_claims_v2.py. Run scripts/run_claimdriftnet_v2.ps1 with Stage fit, test or report.
- fitted.json contains every trained coefficient, intercept, input-column list and decision threshold. lock.json records the input/code hashes frozen before test.
- dev.json and test.json contain the complete metrics and paired comparisons. Raw predictions and claim evidence are in runs/claimdriftnet-v2.
- Claim evidence identifies the highest AlignScore warning per claim. The message classifier also uses average scores, so a highlighted claim alone does not explain its entire decision.
- Existing message annotations provide supervision. Claim explanations have no independently verified claim labels. The two-reference classifiers can output different answers at hop 1 despite identical references.
- The test stories were examined in earlier work. These scores describe this existing dataset. Independent new stories are needed to confirm broader improvement.
- v2 covers contradiction and addition. Required-fact coverage remains in the separate v1 pipeline.
