# Workflow

## Git

- `main` always runs. Work on `feat/<stage>-<topic>` branches, merge by PR with one reviewer.
- Commit data files (small CSV/JSONL). Never commit checkpoints, API keys or `.env`.

## Runs

- One folder per run: `runs/<exp>-<model>-<context>-<key params>-seed<N>/`
  e.g. `runs/exp2-deberta_ft-both-lr2e-5-seed13/`
- Each holds `config.yaml`, `metrics_dev.json`, `preds_dev.jsonl`. Skip folders that already exist.
- 3 seeds per trained model; report mean ± std.

## Test-set rule

Tune on dev only. `rumor_tracer eval --split test` refuses to run without `--final`, and every final run appends a line to `runs/TEST_LOG.md`.

## Labels

Model outputs never go into `data/annotations/`. Generated labels are proposals until a human reviews them.

## Deadlines

Report + code **6 Dec 23:59** · Presentations **7–8 Dec**. Gates: pilot 19 Nov · data 22 Nov · test labels frozen 27 Nov · scope 29 Nov.
