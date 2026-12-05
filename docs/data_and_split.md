# Current data and split

## What changed

The original sheet is preserved in `data/raw/sheet/`. The active copy is `data/sheet/`.
Only seven messages were corrected: thirteen flags. See `data/review/annotation_changes.csv` for the full table.
Original message text and status fields are unchanged. The other labels are not newly certified as checked.
Eleven source URL cells contain titles rather than URLs; these remain an explicit metadata issue, not guessed links.
Empty original templates and optional catalogues are archived outside `data/` in `archive/initial-data-scaffold/`. The rubric is `docs/annotation_rubric.md`.

## What the three sets mean

| Set | Purpose | Original passages | Complete chains | Messages |
|---|---|---:|---:|---:|
| Learning (`train`) | Examples a new model can learn from | 25 | 50 | 250 |
| Settings (`dev`) | Choose settings, such as the score that counts as a warning | 10 | 20 | 100 |
| Final score (`test`) | Measure the chosen model after settings are fixed | 15 | 30 | 150 |

An original passage has two chains, with five retellings each. All ten messages stay together in exactly one set.
The original and previous message are included in every exported row. No previous message is borrowed from another set.
Each geographic source group contributes five passages to learning, two to settings and three to final scoring.
Assignments use a fixed shuffle (18), without looking at model results or searching for favorable label distributions.

At the first retelling, the previous message and original are identical. For the experiment asking whether both references help, compare later retellings separately: 200 learning, 80 settings, 120 final-score messages.

The architecture PDF specifies original/previous/current comparisons, claim extraction, alignment and task-aware omission. It does not prescribe a numerical split. The 25/10/15 counts come from the repository's existing plan. Keeping complete chains together fits the architecture. The claim-level steps still need implementing; this split alone does not implement them.

## Which model uses which set

| Model | Learning set | Settings set | Final-score set |
|---|---|---|---|
| Frozen DeBERTa NLI and AlignScore | No new weight training required | Pick warning thresholds | Report final scores |
| Frozen SBERT cosine | No encoder training required | Pick similarity thresholds | Report final scores |
| TF-IDF/SBERT message classifiers | New message-level variants learn from all 250 messages and their six message flags | Pick settings and warning thresholds | Report final scores |
| Fine-tuned DeBERTa | Built whole-message baseline learns from the 250 messages | Choose model settings | Report final scores |
| ClaimDriftNet | Learns four contradiction/addition message flags through the maximum extracted-claim score; frozen Qwen/SBERT prepare inputs | Choose checkpoint and warning thresholds | Same 150 messages; claim explanations remain unverified |

Every model must use the same settings passages and same final-score passages. For parent-only/original-only/both experiments, change the input references, not the passage assignments.

The separate fixed-split runner now enforces these assignments; see `docs/running_fixed_baselines.md`. The old `train`, `score`, `eval` commands remain the historical synthetic-training / whole-sheet workflow. Its old results are not the new test scores.

The present dataset was inspected and previously scored before this reservation. Calling fifteen passages the final-score set does not make them newly collected or historically unseen.

## Files

- `data/splits/family_splits.json`: exact passage IDs in each set.
- `data/splits/passage_membership.csv`: readable 50-row assignment table.
- `data/splits/train.jsonl`, `dev.jsonl`, `test.jsonl`: complete message rows, with original and previous text retained.
- `data/splits/split_manifest.json`: counts, data fingerprints and limitations.

Run `python -m rumor_tracer status` to see actual dataset counts.
Run `python -m rumor_tracer split` only when creating an absent split. It refuses to silently replace fixed assignments.
Re-importing over the corrected working copy requires an explicit replacement option so corrections are not silently lost.

The training and test status strings in split_manifest.json record the moment the split was created. For subsequent runs use [the completed report](../report/ClaimDriftNet.md) and [test log](../runs/TEST_LOG.md).
