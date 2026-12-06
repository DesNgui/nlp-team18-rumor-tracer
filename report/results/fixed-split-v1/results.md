# Baselines on the fixed passage split

250 learning messages; 100 settings messages; 150 reserved test messages. Settings were fixed before test scoring.

Trainable models: mean +/- standard deviation over seeds 13, 42, 87. Frozen models have one deterministic run. All rows below use both references.

| Model | F1, six flags | AUROC, six flags | F1, common four | AUROC, common four |
|---|---:|---:|---:|---:|
| tfidf_message_lr | 0.413 | 0.700 | 0.501 | 0.779 |
| sbert_message_lr | 0.335 | 0.648 | 0.387 | 0.667 |
| sbert_cosine | not supported | not supported | 0.406 | 0.719 |
| nli_zeroshot | 0.414 | 0.802 | 0.411 | 0.840 |
| alignscore | 0.456 | 0.731 | 0.499 | 0.780 |
| deberta_ft | 0.392 +/- 0.012 | 0.663 +/- 0.010 | 0.421 +/- 0.015 | 0.692 +/- 0.019 |
| flag_every_message | 0.372 | 0.500 | 0.389 | 0.500 |
| length_change | not supported | not supported | 0.338 | 0.632 |
| hop4_indicator | 0.468 | 0.667 | 0.492 | 0.692 |

Common-four means addition/omission against previous/original, excluding contradiction for every model. F1 is positive-class F1 averaged over flags, not accuracy.

The message-level TF-IDF/SBERT classifiers train on the actual 250 messages. Their historical sentence-level counterparts used synthetic data and are different experiments.

Fine-tuned DeBERTa updates the full encoder with six message outputs. Frozen NLI and AlignScore use base-sized checkpoints; these are not the historical large-checkpoint results.

Individual metrics, thresholds, selected checkpoints, later-hop results and results without hop 4 are preserved under the run directory. Context comparisons use matched later-hop examples and relevant task flags with passage-paired intervals.

Only seven messages received targeted annotation corrections, and these test passages were inspected in earlier exploratory work. These scores describe this fixed reservation and current labels, not an independently collected unseen gold dataset.
