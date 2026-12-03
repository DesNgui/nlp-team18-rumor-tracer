# Baseline results (final, 30 Nov 2026)

The final baseline run on the team's Chain Log: all 500 hops (50 passages × 2 chains × 5 hops), every hop with all 6 team flags. It was run on a free Google Colab T4 GPU with the code in `src/rt_baselines/`.

**Which data:** the 30 Nov sheet import. On 2 Dec, B_049 h2–h5 were re-collected in the sheet (new message texts, flags not yet re-checked), so `data/sheet/` now differs from this run in those 4 hops only. Re-run once their flags are re-checked. These 4 hops are among the 10 problem hops; dropping all 10 changed no score by more than 0.006 with the thresholds kept fixed.

| File | What it is |
|---|---|
| `baseline_scores_all_passages.xlsx` | All 50 passages: summary, `both_vs_single`, thresholds, message and sentence scores (the report's numbers) |
| `baseline_scores_seeds_021-030.xlsx` | Seeds 021–030 only (Zhi Kai's 10 Chain A + 10 Chain B chains), the per-member Excel the plan asked for |
| `E3_nli_checkpoints_synthetic.md` | NLI checkpoint comparison on synthetic chains: overstates real performance |

## Headline numbers (both references, mean AUROC [95% CI], macro-F1)

| Model | Mean AUROC | Macro-F1 |
|---|---|---|
| AlignScore-large | 0.781 [0.755, 0.808] | 0.511 |
| DeBERTa-v3 NLI (base) | 0.777 [0.741, 0.810] | 0.518 |
| DeBERTa-v3 NLI (large) | 0.760 [0.721, 0.799] | 0.513 |
| SBERT cosine (4 flags) | 0.708 [0.667, 0.748] | 0.307 |
| TF-IDF + LR | 0.661 [0.627, 0.696] | 0.403 |
| SBERT + LR | 0.630 [0.591, 0.669] | 0.411 |
| Flag every message | 0.500 | 0.356 |
| Word-count change only (4 flags) | 0.641 | – |

- **The top three tie:** paired differences are at most 0.02 AUROC and 0.006 F1, and every interval includes zero. Over all six flags they beat TF-IDF + LR by 0.10 to 0.12; on the four flags SBERT can score they beat it by about +0.13 (paired 95% interval about +0.09 to +0.18).
- **Exp 2, judging each flag against its matching reference:** no baseline gains from seeing both references.
  - AlignScore, NLI and SBERT cosine: exactly 0 by design. They judge each flag against its own reference.
  - TF-IDF + LR: +0.000 [−0.008, +0.008]. SBERT + LR: −0.006 [−0.014, +0.002].
- Full write-up, all tables and limitations: [`report/sections/baselines_draft.md`](../../report/sections/baselines_draft.md). Method: [`docs/baselines.md`](../../docs/baselines.md).

## Reproduce

```bash
python -m rumor_tracer import-sheet <final chain log export.xlsx>     # data/sheet/ as committed has the re-collected B_049
python -m rumor_tracer score --run baselines-full \
  --models tfidf_lr,sbert_cosine,sbert_lr,alignscore --alignscore-size large \
  --nli-model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli,MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
python -m rumor_tracer eval --run baselines-full
```

The repo commands reproduce the TF-IDF and SBERT cosine rows exactly, checked on a laptop CPU on 30 Nov. SBERT + LR comes out within 0.002 when retrained on a CPU: the GPU computes sentence embeddings very slightly differently. NLI and AlignScore need a GPU.
