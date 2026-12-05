# Running baselines on the fixed split

The old `rumor_tracer train/score/eval` commands remain the historical whole-sheet experiment.
Use the separate fixed-split runner below for the new experiment.

## Setup on this Windows machine

```powershell
python -m venv --system-site-packages .venv-baselines
.\.venv-baselines\Scripts\python.exe -m pip install -r requirements-baselines.txt
$env:PYTHONPATH = 'src'
```

The environment reuses the existing CUDA-enabled PyTorch installation. The run records package versions and GPU name.

## Run

```powershell
.\scripts\run_fixed_baselines.ps1 -Run fixed-split-v1
```

The script finishes every fit/settings run before starting any final-test evaluation. Models run sequentially to conserve memory. Completed jobs are retained and skipped on resume. Changing the config or frozen dataset requires a new run name.

The two underlying commands are:

```powershell
.\.venv-baselines\Scripts\python.exe -m rumor_tracer.models.fixed_split fit --run fixed-split-v1
.\.venv-baselines\Scripts\python.exe -m rumor_tracer.models.fixed_split test --run fixed-split-v1
```

`--only-model`, `--only-context` and `--only-seed` can select a configured task. Test scoring still refuses to start until all configured fit tasks are complete.

## What is trained

| Run name | Learns from | Updates |
|---|---|---|
| `tfidf_message_lr` | 250 training messages, six actual message flags | TF-IDF vocabulary and six classifiers per context |
| `sbert_message_lr` | Same 250 messages and flags | Six classifiers per context; MiniLM is frozen |
| `deberta_ft` | Same 250 messages and flags | Full DeBERTa encoder plus a new six-output classifier |
| `sbert_cosine` | No weight training | Warning thresholds selected on the 100 dev messages |
| `nli_zeroshot` | No weight training | Same dev-only threshold selection |
| `alignscore` | No weight training | Same dev-only threshold selection |

The first two are explicit message-level variants, not relabelled copies of the group's synthetic sentence classifiers. No positive message label is copied to each sentence. The original implementations remain in `src/rt_baselines/`.

All three trainable model families use seeds 13, 42 and 87 and parent-only, original-only and both-reference conditions. The neural model uses four epochs, a 512-token maximum, training-label class weights and gradient checkpointing. Previous/original-only inputs use batches of two accumulated eight times; both-reference inputs use batches of one accumulated sixteen times. The effective batch is sixteen messages except the last partial update. The checkpoint with lowest unweighted dev loss is retained. This is whole-message fine-tuning, not ClaimDriftNet.

Before test scoring, an input-length audit changed the initial 384-token cap to 512 so all combined inputs fit (maximum 467). Completed single-reference fits are unchanged: their actual inputs were all below 384 and used dynamic padding. Both-reference fits start from the original pretrained checkpoint at the new limit. `protocol_amendment.json` records this pre-test change.

DeBERTa NLI base and AlignScore base are the predeclared checkpoint sizes for this machine. Results must not be described as the earlier AlignScore-large benchmark.

## Evaluation

- `data/splits/` is validated against working-dataset fingerprints and exact exported rows.
- Test labels never select thresholds or checkpoints. Per-flag thresholds maximize positive-class F1 on dev; ties prefer thresholds closest to 0.5, then higher thresholds.
- All test runs use the same 150 messages. The reported F1 is positive-class F1 averaged over flags, not accuracy.
- The common-four comparison excludes contradiction for every model, because cosine and length-change models cannot score contradiction. Unsupported scores remain missing, not invented zeros.
- Individual metric files include per-flag precision/recall/F1/AUROC, 2,000 passage-resampled F1 intervals, later-hop results (120 messages), and results without hop 4.
- Context comparisons use identical later-hop messages and task flags: local flags for both versus parent-only, original-relative flags for both versus original-only. Paired intervals reuse passage draws and average results over training seeds.
- Flag-every-message, length-change and hop-4-indicator checks expose class imbalance and position shortcuts.

## Files under runs/fixed-split-v1/

- `spec.json`: fixed experiment config and dataset fingerprints.
- `environment.json`: package versions, GPU, commit and source fingerprints.
- `<model>/<context>/seed-<n>/`: thresholds, dev/test predictions, per-flag metrics and completion records.
- Neural runs also contain `training_log.json` and the selected `checkpoint/`.
- `test_started.json`: records that every model's settings were fixed before test.
- `summary.json`, `results.md`, `context_comparisons.json`: combined results.

Large weights and detailed predictions remain git-ignored under `runs/`. Small final result tables can be copied to `report/results/` for version control.
The fixed split uses previously inspected data with only targeted annotation corrections; it is not newly collected unseen data or a fully re-annotated gold set.
