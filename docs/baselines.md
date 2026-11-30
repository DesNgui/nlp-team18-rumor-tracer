# Baselines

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

## Results (final run, 30 Nov 2026: 500 hops, 50 passages)

The final numbers, files and how to reproduce them are in [results/baselines/README.md](../results/baselines/README.md);
the full write-up is [report/sections/baselines_draft.md](../report/sections/baselines_draft.md). In short:

- AlignScore and the two NLI models detect drift best (mean AUROC 0.76–0.78) and are tied: paired differences are at
  most 0.02 AUROC and 0.006 F1, and every interval includes zero. Over all six flags they beat TF-IDF + LR by 0.10 to
  0.12; on the 4 flags SBERT can score they beat it by about 0.13.
- **Exp 2:** on matched targets (each flag judged against its own reference alone vs both), no baseline gains from
  seeing both references, so the hypothesis needs a model that fuses them.
- **Caveat:** 87 of the 110 parent-omission flags are at hop 4 (Llama-3.1-8B shortens text the most). Without hop 4,
  AlignScore and NLI still reach 0.85–0.88 on that flag, while SBERT and TF-IDF fall to about 0.67 (23 flagged hops).
- `rumor_tracer score` + `eval` on `data/sheet/` reproduce the TF-IDF and SBERT cosine rows exactly (checked on a
  laptop CPU); NLI and AlignScore need a GPU.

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
