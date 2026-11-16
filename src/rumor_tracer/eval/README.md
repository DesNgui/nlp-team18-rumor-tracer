# eval — metrics and significance

**In:** `runs/<run>/preds_*.jsonl` + gold labels · **Out:** `runs/<run>/metrics_*.json`, report tables
**Owner:** Eval lead

- Macro-F1 (primary), per-class P/R, class support.
- Paired bootstrap over **source families** (1,000 resamples) for (both − single) differences.
- Cumulative drift error: predicted vs gold retention per hop.
- `--split test` needs `--final` and is logged to `runs/TEST_LOG.md`.
