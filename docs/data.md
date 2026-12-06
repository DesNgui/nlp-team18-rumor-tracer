# Data

The active collected dataset is `data/sheet/`: 50 original passages, 100 chains and 500 retellings.
**All hops are in `data/sheet/hops.jsonl`.** `sources.csv` contains only original passages and source metadata.

Every hop has `row_id`, `seed_id`, `chain_id`, `hop`, `root_text`, `parent_text`, `child_text` and six message-level labels.

The fixed split is in `data/splits/`: 250 learning messages, 100 for settings, 150 for the final score. Original passages and both complete chains stay together.
See [the plain-language guide](data_and_split.md) for exact rules and [the baseline plan](baseline_plan.md) for model use.

Original imports are preserved in `data/raw/sheet/`. Thirteen targeted flag corrections across seven messages are recorded in `data/review/`. Other labels and original status fields are unchanged.

The original seed CSVs, empty chain/claim templates and optional external catalogues are archived at `archive/initial-data-scaffold/`.
The existing synthetic baseline package reads its required GOV.UK seeds and donor stories from `src/rt_baselines/data/`; it does not depend on the archived CSV pack.

Eleven source-URL cells still contain titles rather than URLs. They were not replaced with guessed links.
