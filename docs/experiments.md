# Experiments

The current passage assignments are 25 learning / 10 settings / 15 final-score passages in `data/splits/`.
The separate [fixed-split runner](running_fixed_baselines.md) enforces these files. Older whole-sheet commands remain exploratory.

Completed runs and the fixed-workload follow-up are summarized in the [research report](../report/ClaimDriftNet.md).

## Labels (`configs/labels.yaml`)

The collected data has six whole-message answers: contradiction, addition and omission against the previous message and original. It does not have verified answers for each extracted claim.

ClaimDriftNet V1 trains the four contradiction/addition message flags through the maximum claim score. Separate required-fact coverage has no gold accuracy score. The original claim/provenance label sketch in `configs/labels.yaml` is not an existing claim-annotation dataset.

## Context conditions

| Condition | Model input |
|---|---|
| parent | `claim [SEP] parent` |
| root | `claim [SEP] root` |
| both | `claim [SEP] ROOT: root [SEP] PARENT: parent` |

## Experiments

| Exp | Question | Data | Primary metric |
|---|---|---|---|
| 1 (core) | Can models identify contradiction/addition? | Train 250, settings 100, final scoring 150 messages | Four-flag macro-F1 |
| 2 (core) | Does *both* beat parent-only and root-only? | The same 120 final-score messages after hop 1 | Relevant two-flag F1 difference, paired resampling of original passages |
| 3 (optional) | Does it transfer to real cross-outlet news? | DiverseSumm events | macro-F1 |

Hypothesis is supported if the 95% CI of (both − single) excludes zero for both single references.

## Models

| Model | Status |
|---|---|
| SBERT cosine threshold | frozen baseline |
| TF-IDF + LogReg | trained baseline |
| AlignScore | frozen baseline |
| DeBERTa-v3 NLI (zero-shot) | frozen baseline, fallback main model |
| DeBERTa-v3 fine-tuned | built: whole-message baseline in fixed-split runner |
| ClaimDriftNet (DeBERTa + factual features, 2 heads) | implemented in `claimdriftnet.py` / `claim_experiment.py`; see the run artifacts for completed training/evaluation |
| ClaimDriftNet + LSTM | stretch |

The executable v1 plan is [documented here](claimdriftnet.md). It has no LSTM or model ensemble. Existing six-output baselines are re-scored on the four contradiction/addition flags; their original training objective remains a difference. Hop-wise results and results without hop 4 are included because of the strong position pattern in the data.
