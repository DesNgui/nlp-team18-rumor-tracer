# Archived initial data scaffold

These files were moved out of `data/` on 4 December 2026 to keep the working dataset clear.

- `seeds/`: original GOV.UK CSV pack and reserves; not the team's 50-passage collected sheet.
- `chains/`, `retellings/`, `claims/`: empty initial templates/placeholders.
- `annotations/`: original claim-label template and rubric; current rubric copy is `docs/annotation_rubric.md`.
- `external/`: optional dataset catalogue and external experiment references.

Nothing here was deleted. Legacy path constants point here so older seed/data checks continue to work.
The active synthetic baseline code has its own required passage/donor files in `src/rt_baselines/data/`; those remain in place.
Current complete hops are in `data/sheet/hops.jsonl`, with the fixed split under `data/splits/`.
