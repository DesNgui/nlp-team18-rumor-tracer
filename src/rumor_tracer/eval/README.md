# eval — metrics and significance

**In:** `runs/<run>/preds_*.jsonl` + gold labels · **Out:** `runs/<run>/metrics_*.json`, report tables
**Owner:** Eval lead

- Macro-F1 (primary), per-class P/R, class support.
- Paired bootstrap over **source families** (1,000 resamples) for (both − single) differences.
- Cumulative drift error: predicted vs gold retention per hop.
- `--split test` needs `--final` and is logged to `runs/TEST_LOG.md`.

## Built for the baselines

`rumor_tracer eval --run <name>` scores a run from `rumor_tracer score` against the team's 6 message-level flags and
writes `runs/<name>/scores.xlsx`, `metrics.json`, `tables.md` and `tables.tex` (Exp 1, AUROC by context, Exp 2).

- AUROC per flag (threshold-free) and mean AUROC; macro-F1 with thresholds tuned on the team flags by 5-fold
  cross-validation over passages (no hop sets its own threshold).
- 95% intervals from 10,000 resamples of whole passages; Exp 2 is paired (both contexts on the same resamples).
- Floors: "flag every message" (F1) and "length change only" (AUROC).
- `--split all` only for now: `data/splits/` covers the GOV.UK pack families, not the sheet's 50 passages. The
  baselines never train on the sheet, so all flagged hops are fair to evaluate on. `--split test` still needs `--final`.

Details: [docs/baselines.md](../../../docs/baselines.md).
