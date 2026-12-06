# Baselines

**Historical/exploratory workflow.** Scores below use the older sheet snapshot and whole-sheet threshold cross-validation, not the new fixed split.
The new trained/fine-tuned baseline implementation is described in [running_fixed_baselines.md](running_fixed_baselines.md). Its model variants and split-specific outputs must be distinguished from the table below.
See [the current split guide](data_and_split.md). The existing baseline commands do not yet enforce that split.
Locally available outputs from before annotation corrections are archived under `runs/archive/pre-annotation-cleanup/`.
Do not re-import over corrected annotations without reconciling the change table in `data/review/`.

Four baseline families score every hop of the team's chains, judged against its parent, the original, or both:

| Model | What it measures | Training |
|---|---|---|
| TF-IDF + LR | word overlap with the closest reference sentence, fed to a classifier | synthetic chains |
| SBERT cosine | 1 − meaning similarity (`all-MiniLM-L6-v2`); cannot see contradictions | threshold only |
| SBERT + LR | meaning vectors + a classifier | synthetic chains |
| DeBERTa-v3 NLI | P(contradiction), P(not stated) for each sentence against the reference | zero-shot |
| AlignScore | aligned / not stated / contradicted, trained for factual consistency (MIT licence) | zero-shot |

Code: `src/rt_baselines/` (models, synthetic data, statistics; tests in `tests/baselines/`) and
`src/rumor_tracer/models/baselines.py` (the repo commands). Research notes and design decisions:
[baselines_research.md](baselines_research.md).

## Run it

```bash
pip install -e ".[web,dev]"
python -m rumor_tracer import-sheet path/to/chain_log.xlsx    # team Google Sheet export -> data/sheet/
python -m rumor_tracer train                                  # optional: score trains what it needs
python -m rumor_tracer score --run baselines-cheap            # TF-IDF + LR, SBERT cosine, SBERT + LR (CPU, ~5 min)
python -m rumor_tracer eval  --run baselines-cheap
```

The full run adds NLI (base and large) and AlignScore-large. It takes about 20–30 minutes on a free Colab T4 GPU,
and AlignScore-large is a one-off 4.9 GB download:

```bash
python -m rumor_tracer score --run baselines-full \
  --models tfidf_lr,sbert_cosine,sbert_lr,alignscore --alignscore-size large \
  --nli-model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli,MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
python -m rumor_tracer eval --run baselines-full
```

On Colab: upload a zip of the repo (with `data/sheet/` freshly imported), `pip install -e .`, then the two commands.

Options: `--member "Zhi Kai"` or `--seed-range seed_021-seed_030` score part of the sheet; `--first 10` keeps the
first 10 Chain A + 10 Chain B chains. `score` refuses to overwrite a run unless `--overwrite`.

## Outputs (`runs/<run>/`, git-ignored)

| File | Contents |
|---|---|
| `preds.jsonl` | sentence-level scores per hop, model and context |
| `config.json` | models and settings, selection, sheet import time, git commit |
| `scores.xlsx` | summary, both_vs_single, thresholds, F1 with synthetic thresholds, message and sentence scores, chains |
| `metrics.json` | every number in the workbook |
| `tables.md`, `tables.tex` | report tables: Exp 1, mean AUROC by context, Exp 2 (`\input` the .tex; needs booktabs) |

## How the numbers are made

- **Message score** = the highest sentence score (contradiction, addition), or the highest "dropped" score over the
  reference's sentences (omission). The sheet flags whole messages, so one bad sentence flags the message.
- **No leakage.** Learned baselines train on synthetic chains built from GOV.UK passages; any passage that appears in
  the sheet (matched by text or URL) is left out of training. Added text in the synthetic chains comes from separate
  donor stories.
- **AUROC** per flag and its mean: needs no threshold, so it is the fair way to compare models.
- **F1 thresholds** are tuned on the team flags with 5-fold cross-validation by passage (Chain A and B of a passage
  stay together): no hop's own flag sets the threshold that judges it.
- **95% intervals** come from resampling whole passages 10,000 times. Exp 2 (both − single) is paired: both contexts
  are scored on the same resampled passages. "Shared flags" keeps only flags both contexts can score.
- **Floors to beat:** "flag every message" (F1 = 2p/(1+p) per flag) and "length change only" (AUROC of word count).

## Results on the 28 Nov sheet (Colab run, 400 flagged hops from 40 passages)

| Model (both references) | Mean AUROC [95% CI] | Macro-F1 |
|---|---|---|
| AlignScore-large | 0.785 [0.751, 0.818] | 0.505 |
| DeBERTa-v3 NLI (base) | 0.783 [0.742, 0.822] | 0.510 |
| DeBERTa-v3 NLI (large) | 0.774 [0.735, 0.815] | 0.515 |
| SBERT cosine (4 flags) | 0.741 [0.706, 0.777] | 0.319 |
| TF-IDF + LR | 0.665 [0.629, 0.704] | 0.376 |
| SBERT + LR | 0.660 [0.608, 0.711] | 0.395 |
| Flag every message | 0.500 | 0.345 |
| Length change only (4 flags) | 0.636 | – |

- The top three are tied with each other. On the 4 flags SBERT can score, they beat it by about +0.11 (paired 95%
  interval roughly +0.06 to +0.16).
- **Exp 2, AUROC change on shared flags:**

  | Model | Adding the original (both − parent only) | Adding the parent (both − original only) |
  |---|---|---|
  | AlignScore | +0.067 [0.045, 0.088] | +0.009, interval includes 0 |
  | NLI base | +0.053 [0.030, 0.080] | +0.019, interval includes 0 |
  | NLI large | +0.044 [0.025, 0.065] | +0.023, interval includes 0 |

  The original is the reference that matters most. For the zero-shot models, "both" judges each flag against its own
  reference; it does not fuse the two.
- **Caveat:** 72 of the 89 parent-omission flags are at hop 4 (Llama-3.1-8B shortens text the most). Without hop 4,
  AlignScore and NLI still reach 0.80–0.86 on that flag, while SBERT and TF-IDF fall to about 0.65; that rests on
  only 17 flagged hops.
- `rumor_tracer score` + `eval` on the same sheet reproduces the TF-IDF and SBERT rows exactly. That was checked
  locally; the NLI and AlignScore rows need a GPU.

## Tests

`pytest -q` runs everything offline. Three tests download real models only when asked:
- `RT_TEST_SBERT=1`
- `RT_TEST_NLI=<checkpoint>`
- `RT_TEST_ALIGNSCORE=base`

## Credits

- AlignScore: Zha et al. (2023), MIT licence. Loader adapted from the lm-polygraph port (MIT), with strict weight
  checks.
- NLI checkpoints: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli and -large-mnli-fever-anli-ling-wanli.
- Sentence-BERT: `all-MiniLM-L6-v2` (Reimers & Gurevych 2019).
