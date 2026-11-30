# Baselines: report draft (Zhi Kai), FINAL numbers

Source: the final Colab run, 30 Nov 2026 (`results/baselines/baseline_scores_all_passages.xlsx`), on the final team Chain Log (imported in `data/sheet/`).
- **Data:** all 500 hops (50 passages × 2 chains × 5 hops), every hop with all 6 team flags.
- **Collection errors:** three Chain B tails (B_033 h3–h5, B_037 h4–h5, B_049 h2–h5; 9 hops) contain copy-paste errors, and A_040_h5 repeats its parent word for word. All are included as they are.
- **Intervals:** 95% confidence intervals from resampling whole passages: 10,000 resamples for F1, 2,000 for AUROC.

Part A is the version for the report; it fits about one page. Part B holds the extra material for the Analysis section, the appendix and the slides.

---

# A. Report version (about 1 page)

## Baselines (Method)

**Models.** We compare four families of baselines. Each turns a hop into six scores in [0, 1], one per team flag; it sees the child message, its parent and/or the original.
- **TF-IDF + logistic regression:** word overlap with the best-matching reference sentence, plus a classifier.
- **Sentence-BERT** (all-MiniLM-L6-v2): cosine distance to the closest reference sentence. A logistic-regression variant uses the sentence embeddings.
- **Zero-shot NLI with DeBERTa-v3** (base and large checkpoints from Laurer et al.): contradiction = P(contradiction), addition = P(neutral).
- **AlignScore-large:** contradiction = P(contradicted), addition = P(not stated), omission = 1 − P(aligned).

**Claims and scores.**
- Claims are sentences from a rule-based splitter; ClaimDriftNet uses LLM-extracted claims.
- A message's contradiction or addition score is the maximum over its sentences.
- Its omission score is the maximum over the reference's sentences.
- The learned baselines are trained only on synthetic chains built from GOV.UK passages that are not in our data.

**Evaluation.**
- **Main metric:** AUROC, which needs no threshold. We also report macro-F1.
- **F1 thresholds:** tuned on the team's flags with 5-fold cross-validation by passage, keeping Chain A and B together, so no hop's own flag sets its threshold.
- **Intervals:** a cluster bootstrap over passages.
- **Context comparisons:** paired, on the same resamples.

## Results

**Table 1. Drift detection on 500 hops (50 passages).** Mean AUROC over the six flags; macro-F1 with both references.

| Model | Parent only | Original only | Both [95% CI] | Macro-F1, both |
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

**Findings.**
- **Entailment models detect drift best, and they are tied.** AlignScore and the two NLI models reach mean AUROC 0.76–0.78 and macro-F1 0.51–0.52, against a "flag every message" floor of 0.356.
  - Paired differences among the three are within ±0.003 on the four flags every model can score, and every interval includes 0.
  - All three beat SBERT cosine by +0.13 (AlignScore: [0.089, 0.176]).
- **Similarity and word-overlap baselines see length-like signals, not contradictions.** On the four addition and omission flags they reach 0.68–0.73 mean AUROC, above word count alone on the same four flags (0.641). Over all six flags they lag well behind, at 0.63–0.66. On contradiction they are near chance (TF-IDF: 0.548 against the parent, 0.483 against the original).
- **Omission is the easiest flag, contradiction the hardest.**
  - Parent omission: 0.94–0.96 for the entailment models.
  - Contradiction: 0.59–0.68.
  - 87 of the 110 parent omissions occur at hop 4, the Llama-3.1-8B hop. Without hop 4 the entailment models still reach 0.85–0.88, while SBERT and TF-IDF fall to about 0.67.

**Exp 2 (does combining both references help?).**
- We compare matched targets: root flags with the original only vs both, and parent flags with the parent only vs both.
- **No baseline improves.**
  - For AlignScore, NLI and SBERT cosine the difference is exactly 0 by design. With both references they judge each flag against its own reference, which is what the matching single-reference model already does.
  - The baselines that do combine both references in one classifier (TF-IDF + LR, SBERT + LR) change by at most ±0.015 in macro-F1 or AUROC, and every 95% interval includes 0 (Table 2).
- So the hypothesis is not supported by the baselines. It requires a model that fuses both references, which is the role of ClaimDriftNet.
- Separately, a model given only one reference for all six flags loses up to 0.05 AUROC against using the matching reference for each flag (Table 3, appendix).

---

# B. Extra material (Analysis, appendix, slides)

## Table 2. Exp 2, matched targets (both minus the matching single reference, paired 95% CI)

| Model | Root flags: ΔF1 | Root flags: ΔAUROC | Parent flags: ΔF1 | Parent flags: ΔAUROC |
|---|---|---|---|---|
| AlignScore, NLI-base, NLI-large, SBERT cosine | 0 (by design) | 0 | 0 | 0 |
| TF-IDF + LR | +0.009 [−0.007, 0.023] | −0.004 [−0.012, 0.004] | +0.002 [−0.010, 0.014] | +0.004 [−0.007, 0.016] |
| SBERT + LR | +0.015 [−0.004, 0.038] | −0.010 [−0.026, 0.002] | +0.004 [−0.013, 0.022] | −0.002 [−0.012, 0.010] |

## Table 3. Cost of having only one reference for all six flags

Both minus single, on the flags both contexts can score. Mean-AUROC difference [paired 95% CI], then the macro-F1 difference.

| Model | vs parent only: ΔAUROC | ΔF1 | vs original only: ΔAUROC | ΔF1 |
|---|---|---|---|---|
| AlignScore-large | +0.042 [0.022, 0.062] | +0.046 [0.025, 0.067] | +0.019 [−0.001, 0.040] | +0.003 [−0.028, 0.033] |
| NLI-base | +0.046 [0.029, 0.067] | +0.031 [0.009, 0.052] | +0.028 [0.000, 0.055] | +0.021 [−0.009, 0.050] |
| NLI-large | +0.039 [0.021, 0.058] | +0.006 [−0.018, 0.030] | +0.023 [0.000, 0.044] | +0.068 [0.034, 0.101] |
| SBERT cosine | +0.017 [−0.005, 0.042] | +0.002 [−0.022, 0.024] | +0.031 [0.007, 0.056] | +0.029 [0.002, 0.057] |
| SBERT + LR | +0.014 [−0.009, 0.040] | +0.005 [−0.012, 0.022] | +0.029 [0.010, 0.046] | +0.025 [0.006, 0.043] |
| TF-IDF + LR | +0.027 [0.008, 0.048] | +0.011 [−0.010, 0.030] | +0.027 [0.011, 0.046] | +0.010 [−0.011, 0.030] |

How to read it:
- A parent-only model must judge root flags against the parent, and an original-only model must judge parent flags against the original.
- Judging each flag against its own reference helps, mostly for the root flags.
- This is a separate question from Exp 2, which compares matched targets.

## Per-flag AUROC (both references)

| Model | Parent contradiction | Parent addition | Parent omission | Root contradiction | Root addition | Root omission |
|---|---|---|---|---|---|---|
| AlignScore-large | 0.659 | 0.776 | 0.946 | 0.660 | 0.775 | 0.868 |
| NLI-base | 0.678 | 0.773 | 0.936 | 0.619 | 0.793 | 0.861 |
| NLI-large | 0.595 | 0.784 | 0.957 | 0.590 | 0.747 | 0.885 |
| SBERT cosine | – | 0.678 | 0.790 | – | 0.656 | 0.709 |
| SBERT + LR | 0.573 | 0.643 | 0.790 | 0.484 | 0.583 | 0.709 |
| TF-IDF + LR | 0.548 | 0.684 | 0.803 | 0.483 | 0.689 | 0.757 |
| Word-count change only | – | 0.561 | 0.773 | – | 0.521 | 0.708 |

## Omission and the Llama hop

- 87 of the 110 hops flagged for parent omission are at hop 4, where Llama-3.1-8B shortens the text. Every chain uses the same model at each hop, so hop position and model cannot be separated.
- Knowing only "this is hop 4" gives AUROC 0.879 for parent omission and 0.662 for root omission.
- AUROC without hop 4:

  | Model | Parent omission (23 positives) | Root omission (158 positives) |
  |---|---|---|
  | AlignScore-large | 0.876 | 0.848 |
  | NLI-large | 0.873 | 0.863 |
  | NLI-base | 0.846 | 0.842 |
  | TF-IDF + LR | 0.666 | 0.726 |
  | SBERT cosine | 0.674 | 0.681 |
  | SBERT + LR | 0.674 | 0.681 |

- The entailment models detect omissions beyond the shortcut; the similarity baselines mostly ride it.

## Human vs AI first hop (team flags, share of hops flagged, 250 hops per chain type)

| Flag | Chain A (human first), hops 1→5 | Chain B (AI only), hops 1→5 |
|---|---|---|
| Parent omission | .28 .00 .00 .86 .02 | .14 .00 .02 .88 .00 |
| Parent contradiction | .22 .12 .06 .46 .04 | .06 .02 .02 .38 .00 |
| Root contradiction | .22 .20 .20 .56 .54 | .06 .08 .10 .38 .38 |
| Root addition | .06 .06 .14 .34 .32 | .10 .10 .18 .20 .22 |
| Root omission | .28 .32 .32 .90 .90 | .14 .14 .16 .90 .90 |

- **The human first hop** contradicts and omits more than Qwen does at hop 1: 0.22 vs 0.06, and 0.28 vs 0.14.
- **Chain A** ends with more contradictions of the original (0.54 vs 0.38) and more additions (0.32 vs 0.22).
- **Chain B** adds unsupported facts slightly earlier (hops 1–3).
- **Both chains** lose most facts at hop 4.

## Tuning thresholds on real flags

- Thresholds learned on synthetic chains do not transfer: in a first test, TF-IDF marked "adds a fact" on 96% of real hops.
- Cross-validated tuning on the team flags raised macro-F1 (both references) for every model:

  | Model | Synthetic thresholds | Tuned |
  |---|---|---|
  | AlignScore | 0.450 | 0.511 |
  | NLI-base | 0.445 | 0.518 |
  | NLI-large | 0.460 | 0.513 |
  | SBERT cosine | 0.282 | 0.307 |
  | SBERT + LR | 0.403 | 0.411 |
  | TF-IDF | 0.360 | 0.403 |

## Synthetic vs real chains

- On our synthetic chains (controlled edits), the same DeBERTa NLI checkpoints reach macro-F1 0.88–0.91 with both references, against 0.51–0.55 for `cross-encoder/nli-deberta-v3-base`.
- On the real chains they reach 0.51–0.52.
- Templated edits overstate performance: real drift is subtler (vaguer numbers, softened certainty, merged facts).

## Zhi Kai's own chains (the Excel Koko asked for: seeds 021–030, 10 Chain A + 10 Chain B)

- **Mean AUROC, both references, 100 hops:**

  | Model | AUROC |
  |---|---|
  | NLI-base | 0.809 |
  | AlignScore | 0.801 |
  | NLI-large | 0.776 |
  | SBERT cosine | 0.708 |
  | SBERT + LR | 0.610 |
  | TF-IDF | 0.593 |

- **Floors:** flag every message gives F1 0.314; word count alone gives AUROC 0.603.
- **File:** `results/baselines/baseline_scores_seeds_021-030.xlsx`.
- With only 10 passages the intervals are wide, but the pattern matches the full team set.

---

# C. Limitations (add to the Limitations section)

- **Flags:**
  - First-pass and single-annotator per passage, with no agreement measured.
  - Annotators differ: one marks additions about twice as often as another.
  - The root flags for seeds 021–030 were drafted with AI help, then reviewed.
- **Collection errors:** 9 hops in three Chain B tails contain copy-paste errors, and one hop (A_040_h5) repeats its parent word for word. All are included as they are.
- **Fixed model order:** every chain uses the same model order, so the effects of hop position and of model (especially Llama-3.1-8B at hop 4) are confounded.
- **Message-level evaluation:** a baseline can be right for the wrong sentence.
- **Intervals:** they hold the cross-validated decisions fixed, so they leave out the variance from re-tuning thresholds.
- **Exp 2:** AlignScore, NLI and SBERT cosine cannot test it (difference 0 by design). Only the trained baselines and ClaimDriftNet combine both references.

---

# D. References to add (baseline section)

- Bradley Efron and Robert J. Tibshirani. 1993. *An Introduction to the Bootstrap*. Chapman & Hall.
- Pengcheng He, Jianfeng Gao, and Weizhu Chen. 2023. DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. In *ICLR 2023*.
- Moritz Laurer, Wouter van Atteveldt, Andreu Casas, and Kasper Welbers. 2024. Less Annotating, More Classifying: Addressing the Data Scarcity Issue of Supervised Machine Learning with Deep Transfer Learning and BERT-NLI. *Political Analysis*, 32(1).
- Alisa Liu, Swabha Swayamdipta, Noah A. Smith, and Yejin Choi. 2022. WANLI: Worker and AI Collaboration for Natural Language Inference Dataset Creation. In *Findings of EMNLP 2022*.
- Yixin Nie, Adina Williams, Emily Dinan, Mohit Bansal, Jason Weston, and Douwe Kiela. 2020. Adversarial NLI: A New Benchmark for Natural Language Understanding. In *ACL 2020*.
- Alicia Parrish, William Huang, Omar Agha, Soo-Hwan Lee, Nikita Nangia, Alex Warstadt, Karmanya Aggarwal, Emily Allaway, Tal Linzen, and Samuel R. Bowman. 2021. Does Putting a Linguist in the Loop Improve NLU Data Collection? In *Findings of EMNLP 2021* (LingNLI).
- Fabian Pedregosa et al. 2011. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12:2825–2830.
- James Thorne, Andreas Vlachos, Christos Christodoulopoulos, and Arpit Mittal. 2018. FEVER: a Large-scale Dataset for Fact Extraction and VERification. In *NAACL-HLT 2018*.
- Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, and Ming Zhou. 2020. MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. In *NeurIPS 2020*.
- Adina Williams, Nikita Nangia, and Samuel Bowman. 2018. A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference. In *NAACL-HLT 2018* (MNLI).
- Already in the team's list: Reimers and Gurevych (2019) for Sentence-BERT; Zha et al. (2023) for AlignScore.

Check page numbers and venues against the ACL Anthology before submitting.

---

# E. Appendix lines

- **Use of existing code, models and LLMs:**
  - AlignScore (Zha et al., 2023; MIT licence; checkpoint yzha/AlignScore); DeBERTa-v3 NLI checkpoints by MoritzLaurer (Hugging Face); Sentence-BERT all-MiniLM-L6-v2; scikit-learn.
  - Runs used a free Google Colab T4 GPU (AlignScore-large about 5 minutes for 500 hops × 3 contexts).
  - Claude (Anthropic) assisted with the baseline code and with drafting and reviewing some root flags.
- **Contributions:** Zhi Kai built the GOV.UK passages (seeds 021–030) with their chains and flags; the baseline package (four baselines, chain-log scoring, cross-validated thresholds, cluster-bootstrap evaluation); and the benchmark runs.
