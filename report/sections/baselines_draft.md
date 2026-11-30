# Baselines: report sections (Zhi Kai), FINAL

Source: the final Colab run, 30 Nov 2026 (`results/baselines/baseline_scores_all_passages.xlsx`), on the final team Chain Log (imported in `data/sheet/`).
- **Data:** all 500 hops, every one with all 6 team flags, over 50 passages.
- **Collection errors (included as they are):** 10 hops: B_033 h3–h5, B_037 h4–h5, B_049 h2–h5 and A_040_h5.
- **Intervals:** 95% confidence intervals from resampling whole passages: 10,000 resamples for F1, 2,000 for AUROC.
- **Checks:**
  - Every number below is recomputed from the workbook's `message_scores` sheet.
  - The method reproduces the `summary` sheet exactly for all six models.

Part A goes into the report, within its word budget. Part B is appendix and slide material.

---

# A. Report text

## Baselines (Methodology, about 170 words)

We compare four families of baselines. Each turns a hop into six scores in [0, 1], one per team flag, given the child message and its parent and/or the original.
- **TF-IDF with logistic regression** uses word overlap with the best-matching reference sentence.
- **Sentence-BERT** (all-MiniLM-L6-v2; Reimers and Gurevych, 2019) uses cosine distance, alone or with a logistic regression on the embeddings.
- **Zero-shot NLI** uses two DeBERTa-v3 checkpoints (He et al., 2023; Laurer et al., 2024): contradiction = P(contradiction), addition = P(neutral).
- **AlignScore-large** (Zha et al., 2023): contradiction = P(contradicted), addition = P(not stated), omission = 1 − P(aligned).

Claims are sentences. A message takes the maximum over its sentences, and omission the maximum over the reference's sentences. The learned baselines are trained only on synthetic chains built from GOV.UK passages outside our data.

AUROC is the main metric. We also report macro-F1, with thresholds tuned by 5-fold cross-validation over passages. 95% intervals come from a cluster bootstrap over passages (Efron and Tibshirani, 1993), and context comparisons are paired.

## Baseline results (Experiments and Results, about 250 words + 2 tables)

**Table A. Drift detection on 500 hops (50 passages).** Mean AUROC over the six flags; macro-F1 with both references.

| Model | Parent only | Original only | Both [95% CI] | Macro-F1 (both) |
|---|---|---|---|---|
| AlignScore-large | 0.721 | 0.728 | **0.781** [0.755, 0.808] | 0.511 |
| NLI DeBERTa-v3-base | 0.714 | 0.717 | 0.777 [0.741, 0.810] | **0.518** |
| NLI DeBERTa-v3-large | 0.695 | 0.698 | 0.760 [0.721, 0.799] | 0.513 |
| SBERT cosine* | 0.691 | 0.650 | 0.708 [0.667, 0.748] | 0.307 |
| TF-IDF + LR | 0.614 | 0.605 | 0.661 [0.627, 0.696] | 0.403 |
| SBERT + LR | 0.601 | 0.570 | 0.630 [0.591, 0.669] | 0.411 |
| *Flag every message* | 0.5 | 0.5 | 0.5 | 0.356 |
| *Word-count change only*† | – | – | 0.641 | – |

\* Cannot score contradiction: AUROC is the mean of 4 flags, and the two contradiction flags count as F1 = 0.
† Shorter text = omission, longer = addition; mean of 4 flags.

**Results text:**
- AlignScore and both NLI models reach mean AUROC 0.76–0.78 and macro-F1 0.51–0.52, far above the "flag every message" floor (0.356).
- Their paired differences are at most 0.020 in AUROC and 0.006 in F1, and every interval includes zero. On the four addition and omission flags, all three beat Sentence-BERT by +0.13 [0.09, 0.18].
- Word-overlap and similarity baselines detect length-like changes: 0.68–0.73 AUROC on addition and omission, above word count alone (0.641). They are near chance on contradiction, so their six-flag means fall to 0.63–0.71.
- Omission is the easiest flag (0.94–0.96 for the parent) and contradiction the hardest (0.59–0.68).
- Excluding the ten hops with collection errors changes no score by more than 0.006 (thresholds kept fixed; re-tuning them moves F1 by up to 0.012).

**Exp 2.** On matched targets (root flags with the original alone vs both, parent flags with the parent alone vs both), no baseline improves (Table B).
- For AlignScore, NLI and Sentence-BERT the difference is exactly zero by construction: with both references, each flag is still judged against its own reference.
- The two classifiers that combine both references change by at most ±0.015, with every interval including zero.
- The hypothesis therefore needs a model that fuses the references, which is the role of ClaimDriftNet.

**Table B. Exp 2 on matched targets.** Both references minus the matching single reference; paired 95% CI.

| Model | Root flags: ΔF1 | Root flags: ΔAUROC | Parent flags: ΔF1 | Parent flags: ΔAUROC |
|---|---|---|---|---|
| AlignScore, NLI ×2, SBERT | 0 (by design) | 0 | 0 | 0 |
| TF-IDF + LR | +0.009 [−0.007, 0.023] | −0.004 [−0.012, 0.004] | +0.002 [−0.010, 0.014] | +0.004 [−0.007, 0.016] |
| SBERT + LR | +0.015 [−0.004, 0.038] | −0.010 [−0.026, 0.002] | +0.004 [−0.013, 0.022] | −0.002 [−0.012, 0.010] |

## Analysis of the baselines (Discussions and Analysis, about 210 words + 1 table)

**Change status.** Only the combined condition can tell whether a change is new at a hop (parent and root flags both set), carried over (root only) or corrected back (parent only).
- In the team flags, contradictions are mostly new at hop 4 (40 of 61) and then carried to hop 5 (45 of 75). Corrections are rare: 13 of 1,500 judgements.
- Deriving the status from each model's two decisions, NLI-base reaches macro-F1 0.483 and AlignScore 0.455 (Table C), against 0.202 for always predicting the most common status.
- "Corrected back" stays almost undetectable (F1 0.19 for NLI-base and 0.07 for AlignScore).

**Shortcuts.**
- 87 of the 110 parent omissions occur at hop 4 (Llama-3.1-8B), so "this is hop 4" alone reaches AUROC 0.879.
- Without hop 4 the entailment models still score 0.85–0.88, while Sentence-BERT and TF-IDF fall to about 0.67.

**Errors.**
- The models miss shifted times and dates ("Saturday and Sunday night" for "5pm Sunday to 5am Monday").
- They miss small qualifiers added inside otherwise supported sentences ("interviews on the day").
- Some false alarms are label errors: NLI flags a retelling that moves a first-quarter figure into the second quarter, which the team did not flag (Appendix).

**Table C. Classifying change status (new / carried over / corrected back / faithful).** Pooled over contradiction, addition and omission.

| Model | Macro-F1 [95% CI] |
|---|---|
| NLI DeBERTa-v3-base | **0.483** [0.427, 0.531] |
| NLI DeBERTa-v3-large | 0.463 [0.402, 0.530] |
| AlignScore-large | 0.455 [0.419, 0.490] |
| SBERT cosine | 0.376 [0.346, 0.410] |
| TF-IDF + LR | 0.312 [0.280, 0.343] |
| SBERT + LR | 0.272 [0.250, 0.293] |
| Most common status | 0.202 [0.195, 0.209] |

## Limitations (baselines, 5 bullets)

- **Flags:** first-pass and single-annotator, with no agreement measured. Annotators differ, and some flags are wrong (see the Appendix example). The root flags for seeds 021–030 were drafted with AI help, then reviewed.
- **Collection errors:** ten hops contain copy-paste errors and are included. Excluding them changes no result by more than 0.006 with thresholds kept fixed (up to 0.012 in F1 if re-tuned).
- **Fixed model order:** every chain uses the same model at each hop, so hop position and model are confounded, especially Llama-3.1-8B at hop 4.
- **Evaluation level:** sentences stand in for claims and scoring is at message level, so a baseline can be right for the wrong sentence. The intervals hold the cross-validated decisions fixed.
- **Exp 2:** AlignScore, NLI and Sentence-BERT cannot test the hypothesis by design; only the trained baselines and ClaimDriftNet combine both references.

---

# B. Appendix and slide material

## Four error examples (context both; scores are AlignScore / NLI-base / NLI-large)

1. **Missed contradiction: a shifted time (A_025_h5, root contradiction, team = 1).**
   - The original says the exercise runs "between 5pm on Sunday 11 October and 5am on Monday 12 October".
   - The retelling says the system "will be tested on Saturday and Sunday night".
   - Scores 0.000 / 0.001 / 0.002. Entailment models read the time phrase as compatible.
2. **"False alarm" that is a missed flag (A_001_h1, parent contradiction, team = 0).**
   - The source gives "an increase from 9,400 in 1Q 2026".
   - The human retelling writes "With an increase of 9400 in second quarter in 2026".
   - Both NLI models flag that sentence (0.996 and 0.991); AlignScore gives 0.18. Moving the figure to the wrong quarter is a contradiction, so the team flag appears to be missing.
3. **Omission caught by alignment, missed by overlap (A_010_h1, parent omission, team = 1).**
   - The human retelling keeps every 2023 and 2025 screening rate but drops all four 2024 values (66.4%, 44.9%, 35.2%, 44.9%).
   - AlignScore 0.904, TF-IDF 0.148: nearly every word still overlaps, so word overlap cannot see what is missing.
4. **Missed addition: a small qualifier (A_028_h2, parent addition, team = 1).**
   - The parent says employers "conducted interviews and helped secure 193 interview opportunities".
   - The retelling says employers "held interviews on the day".
   - Scores 0.006 / 0.003 / 0.001. The sentence is mostly supported, so its added "on the day" barely moves the score.

## AUROC by hop (context both; positives in brackets; * = fewer than 10 positives)

| Flag | Model | Hop 1 | Hop 2 | Hop 3 | Hop 4 | Hop 5 |
|---|---|---|---|---|---|---|
| Root contradiction | AlignScore | 0.71 [14] | 0.70 [14] | 0.67 [15] | 0.62 [47] | 0.60 [46] |
| Root contradiction | NLI-base | 0.69 [14] | 0.61 [14] | 0.56 [15] | 0.58 [47] | 0.64 [46] |
| Root contradiction | TF-IDF | 0.60 [14] | 0.58 [14] | 0.48 [15] | 0.47 [47] | 0.47 [46] |
| Root omission | AlignScore | 0.75 [21] | 0.78 [23] | 0.75 [24] | 0.81 [90] | 0.82 [90] |
| Root omission | TF-IDF | 0.62 [21] | 0.60 [23] | 0.61 [24] | 0.64 [90] | 0.63 [90] |

- Contradictions of the original get harder to detect as they accumulate down the chain.
- TF-IDF is below chance on root contradiction from hop 3 onwards.
- By chain type, AlignScore detects root contradictions better in Chain B (0.71) than in Chain A, which is human first (0.62).

## Change status counts (team flags; 500 hops × 3 flag types)

| Status | Contradiction | Addition | Omission |
|---|---|---|---|
| New at this hop | 61 | 36 | 110 |
| Carried over | 75 | 50 | 138 |
| Corrected back | 8 | 5 | 0 |
| Faithful | 356 | 409 | 252 |

- By hop: new contradictions h1–h5 = 14 / 3 / 3 / 40 / 1; carried = 0 / 11 / 12 / 7 / 45.
- Per-status F1, best model (NLI-base): new 0.51, carried 0.51, corrected 0.19, faithful 0.71.
- Accuracy is below the majority baseline (0.62 vs 0.68), because "faithful" dominates. Macro-F1 is the fair measure here.

## Cost of having only one reference for all six flags

Both minus single, on flags both contexts can score. ΔAUROC [paired 95% CI]:

| Model | vs parent only | vs original only |
|---|---|---|
| AlignScore | +0.042 [0.022, 0.062] | +0.019 [−0.001, 0.040] |
| NLI-base | +0.046 [0.029, 0.067] | +0.028 [0.000, 0.055] |
| NLI-large | +0.039 [0.021, 0.058] | +0.023 [0.000, 0.044] |
| SBERT cosine | +0.017 [−0.005, 0.042] | +0.031 [0.007, 0.056] |
| SBERT + LR | +0.014 [−0.009, 0.040] | +0.029 [0.010, 0.046] |
| TF-IDF | +0.027 [0.008, 0.048] | +0.027 [0.011, 0.046] |

This is not Exp 2. It measures what is lost when one reference must serve all flags.

## Other checks

- **Human vs AI first hop (team flags):** the human retelling contradicts and omits more at hop 1 than Qwen (0.22 vs 0.06; 0.28 vs 0.14). Chain A ends with more root contradictions (0.54 vs 0.38) and additions (0.32 vs 0.22).
- **Threshold tuning:** thresholds learned on synthetic chains do not transfer. Tuning them on the team flags raised macro-F1 for every model (AlignScore 0.450 → 0.511, TF-IDF 0.360 → 0.403).
- **Synthetic vs real:** on synthetic chains the same NLI checkpoints reach macro-F1 0.88–0.91, against 0.51–0.52 on real chains.
- **Zhi Kai’s own 20 chains** (`results/baselines/baseline_scores_seeds_021-030.xlsx`):

  | Model | Mean AUROC (both) |
  |---|---|
  | NLI-base | 0.809 |
  | AlignScore | 0.801 |
  | NLI-large | 0.776 |
  | SBERT | 0.708 |
  | SBERT + LR | 0.610 |
  | TF-IDF | 0.593 |

## References to add

All entries were verified on 30 Nov against the ACL Anthology .bib files, the publishers' pages or the proceedings pages. Reimers and Gurevych (2019) and Zha et al. (2023) are already in the team's list, so check that their full forms match the ones below.

- Bradley Efron and Robert J. Tibshirani. 1993. An Introduction to the Bootstrap. Chapman & Hall, New York.
- Pengcheng He, Jianfeng Gao, and Weizhu Chen. 2023. DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. In Proceedings of the Eleventh International Conference on Learning Representations (ICLR 2023), Kigali, Rwanda. https://openreview.net/forum?id=sE7-XhLxHA
- Moritz Laurer, Wouter van Atteveldt, Andreu Casas, and Kasper Welbers. 2024. Less Annotating, More Classifying: Addressing the Data Scarcity Issue of Supervised Machine Learning with Deep Transfer Learning and BERT-NLI. Political Analysis, 32(1):84–100. https://doi.org/10.1017/pan.2023.20
- Alisa Liu, Swabha Swayamdipta, Noah A. Smith, and Yejin Choi. 2022. WANLI: Worker and AI Collaboration for Natural Language Inference Dataset Creation. In Findings of the Association for Computational Linguistics: EMNLP 2022, pages 6826–6847, Abu Dhabi, United Arab Emirates. Association for Computational Linguistics. https://doi.org/10.18653/v1/2022.findings-emnlp.508
- Yixin Nie, Adina Williams, Emily Dinan, Mohit Bansal, Jason Weston, and Douwe Kiela. 2020. Adversarial NLI: A New Benchmark for Natural Language Understanding. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pages 4885–4901, Online. Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.acl-main.441
- Alicia Parrish, William Huang, Omar Agha, Soo-Hwan Lee, Nikita Nangia, Alexia Warstadt, Karmanya Aggarwal, Emily Allaway, Tal Linzen, and Samuel R. Bowman. 2021. Does Putting a Linguist in the Loop Improve NLU Data Collection? In Findings of the Association for Computational Linguistics: EMNLP 2021, pages 4886–4901, Punta Cana, Dominican Republic. Association for Computational Linguistics. https://doi.org/10.18653/v1/2021.findings-emnlp.421
- Fabian Pedregosa, Gaël Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier Grisel, Mathieu Blondel, Peter Prettenhofer, Ron Weiss, Vincent Dubourg, Jake Vanderplas, Alexandre Passos, David Cournapeau, Matthieu Brucher, Matthieu Perrot, and Édouard Duchesnay. 2011. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12:2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
- Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 3982–3992, Hong Kong, China. Association for Computational Linguistics. https://doi.org/10.18653/v1/D19-1410
- James Thorne, Andreas Vlachos, Christos Christodoulopoulos, and Arpit Mittal. 2018. FEVER: a Large-scale Dataset for Fact Extraction and VERification. In Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers), pages 809–819, New Orleans, Louisiana. Association for Computational Linguistics. https://doi.org/10.18653/v1/N18-1074
- Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, and Ming Zhou. 2020. MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. In Advances in Neural Information Processing Systems 33 (NeurIPS 2020), pages 5776–5788. Curran Associates, Inc. https://proceedings.neurips.cc/paper_files/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html
- Adina Williams, Nikita Nangia, and Samuel R. Bowman. 2018. A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference. In Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers), pages 1112–1122, New Orleans, Louisiana. Association for Computational Linguistics. https://doi.org/10.18653/v1/N18-1101
- Yuheng Zha, Yichi Yang, Ruichen Li, and Zhiting Hu. 2023. AlignScore: Evaluating Factual Consistency with A Unified Alignment Function. In Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 11328–11348, Toronto, Canada. Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.acl-long.634

Note: the Efron and Tibshirani book is dated 1993 by its catalogue records, although one publisher page says "Copyright 1994".

## Appendix lines

- **Use of existing code, models and LLMs:**
  - AlignScore (Zha et al., 2023; MIT licence; checkpoint yzha/AlignScore); DeBERTa-v3 NLI checkpoints by MoritzLaurer (Hugging Face); Sentence-BERT all-MiniLM-L6-v2; scikit-learn.
  - Runs used a free Google Colab T4 GPU.
  - Claude (Anthropic) assisted with the baseline code, the analyses, and drafting and reviewing some root flags.
- **Contributions:** Zhi Kai built the GOV.UK passages (seeds 021–030) with their chains and flags; the baseline package (four baselines, chain-log scoring, cross-validated thresholds, cluster-bootstrap evaluation); the benchmark runs; and the analyses above.
