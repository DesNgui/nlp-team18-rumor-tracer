# ClaimDriftNet on the fixed split

250 training messages; 100 development messages; the same 150 reserved test messages as the baselines.

F1 below averages the four contradiction/addition flags. It is not accuracy and excludes omission.

| Model | Seeds | F1 mean | F1 standard deviation | F1 without hop 4 |
|---|---:|---:|---:|---:|
| claims_parent | 3 | 0.280 | 0.021 | 0.250 |
| claims_root | 3 | 0.302 | 0.044 | 0.253 |
| claims_both | 3 | 0.294 | 0.025 | 0.250 |
| claimdriftnet | 3 | 0.267 | 0.038 | 0.232 |
| claims_nli_parent | 1 | 0.321 | 0.000 | 0.230 |
| claims_nli_root | 1 | 0.331 | 0.000 | 0.244 |
| claims_nli_both | 1 | 0.310 | 0.000 | 0.221 |

Existing whole-message baselines, re-scored on the same contradiction/addition flags and original development thresholds:

| Model, both references | F1 mean | F1 standard deviation |
|---|---:|---:|
| alignscore | 0.336 | 0.000 |
| deberta_ft | 0.324 | 0.019 |
| flag_every_message | 0.294 | 0.000 |
| hop4_indicator | 0.335 | 0.000 |
| nli_zeroshot | 0.324 | 0.000 |
| sbert_message_lr | 0.201 | 0.000 |
| tfidf_message_lr | 0.297 | 0.000 |

The three frozen NLI rows use the same extracted claims and candidate retrieval, with no detector training.
The both-reference model without explicit checks is `claims_both`; `claimdriftnet` adds the eight text-based checks.

The clean context comparison is claims_both versus claims_parent/root: all lack explicit factual checks, use the same 120 later-hop messages and the relevant two flags. See context_comparisons.json for passage-paired intervals.
ClaimDriftNet versus a single-reference model changes both references and explicit checks; it cannot isolate the context effect. The separate feature_comparison.json compares ClaimDriftNet with claims_both on all four flags and all 150 messages.
Existing whole-message baseline predictions are re-scored on these same four flags in baseline_core_comparisons.json. Their trained models originally learned six flags, a remaining difference.

Required-original-fact coverage is reported separately. It has no verified claim answers, so no coverage/omission accuracy is claimed.
Claim scores learn from message-level labels. They are candidate explanations, not independently verified claim classifications.
Only seven messages received targeted annotation corrections. The test passages were inspected during earlier exploratory work; this is not a newly collected unseen dataset.

Weights, raw predictions and claim explanations remain under runs/claimdriftnet-v1/. The compact metrics and settings here are shareable without those large files.
