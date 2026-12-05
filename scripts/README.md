Data maintenance tools:

- `audit_dataset.py`: checks current sheet consistency and writes `runs/audit-current/dataset_audit.json`.
- `apply_annotation_corrections.py`: reproduces the explicit seven-message corrections from the preserved original and writes the change table.
- `run_fixed_baselines.ps1`: runs all fixed-split fit/settings jobs before any test scoring; resumes completed jobs.
- `export_baseline_results.py`: verifies completion and copies compact final results to `report/results/`.
- `download_qwen_ranges.py`: resumable download of the pinned official Qwen weights, checked against official SHA256 values.
- `run_claimdriftnet.ps1`: pilot/preparation/training/test/coverage/export stages. `-Stage all` requires an existing passed extraction pilot and stops if any stage fails.
- `export_claimdriftnet_results.py`: exports compact results only when all 15 detector/control test jobs are complete.

Create a fixed passage split with `python -m rumor_tracer split`; inspect `data/splits/passage_membership.csv`.
See `docs/data_and_split.md` before running the older exploratory baseline commands.
# ClaimDriftNet v2

Run `./scripts/run_claimdriftnet_v2.ps1 -Stage fit`, then `-Stage test`, then `-Stage report`. The default all stage performs those steps sequentially. The completed run is frozen after test. See [the guide](../docs/claimdriftnet_v2.md).
