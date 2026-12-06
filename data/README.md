# Working data

| Folder | Contents |
|---|---|
| `sheet/` | The full working dataset: `sources.csv` has 50 originals; **`hops.jsonl` has all 500 retellings** |
| `splits/` | Learning: `train.jsonl` (250); settings: `dev.jsonl` (100); final score: `test.jsonl` (150); passage assignments and fingerprints |
| `raw/sheet/` | Original files before the seven-message annotation corrections |
| `review/` | Exact corrections, evidence and the 13-flag change table |
| `claims/` | Qwen claim cache, source traces, pilot findings, required facts and matched split exports |

Each hop includes original (`root_text`), previous (`parent_text`) and current (`child_text`) text plus labels.
Both complete chains of one original stay in the same split.

Empty pipeline templates, the old GOV.UK CSV pack and optional dataset catalogues are preserved outside this folder in `archive/initial-data-scaffold/`.
The synthetic training passages actually used by the existing baseline package remain in `src/rt_baselines/data/`.
The annotation rubric is in `docs/annotation_rubric.md`.

See [the split guide](../docs/data_and_split.md) and [baseline plan](../docs/baseline_plan.md).
