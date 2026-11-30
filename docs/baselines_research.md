# Baselines: deeper research (20 Nov 2026)

This covers what is new beyond `rumor-tracer/docs/research/B_methods.md` (checker table, NLI label orders,
claim splitting, synthetic-data pitfalls, omissions). It has three parts: new literature, experiments on our own
baselines, and a check of the code.

**Source marks:**
- **✔** = I re-opened the source and checked the number myself.
- **(A)** = found and opened by a research agent; not re-checked by me.
- **UNVERIFIED** = seen only in a search snippet.

Experiment code: `experiments/run_experiments.py`. Results: `outputs/experiments/`.

---

## 0. Bottom line

1. **Similarity cannot see contradictions.** This is well documented, and our own measurement agrees (§1, §6).
   - MiniLM rates a changed number at 0.988 and a changed month at 0.993, against 0.994 for a harmless rewording.
   - NLI flags all three kinds of edit as contradictions on the same pairs.
   - Keep MiniLM as the "naive similarity" baseline. Add one strong 2025 embedding model so nobody can say it only
     failed because the model was old.
2. **Our synthetic demo overstated the scores; this is now fixed in the package.**
   - A model that sees only the claim, with no reference, got **0.96 F1** on root additions, because the added
     clauses came from a few fixed templates (§3).
   - Added text now comes from real GOV.UK sentences, with separate donor stories for train and eval. The probe drops
     to **0.24 macro-F1** against a chance level of 0.20.
   - The honest demo score for TF-IDF with both references is **0.73** (it was 0.88).
   - Within a label group, no learned baseline gains from the second reference.
3. **NLI: keep the whole reference message as the premise.** It is the right choice for 80–120-word references.
   Report threshold-free AUROC as well as F1 or balanced accuracy. P(neutral) is the weakest single NLI signal; NLI
   is known to be weak on numbers, dates and hedges (§2).
4. **The research question is still new, but cite two 2026 papers.**
   - VeriTrail (ICLR 2026) traces evidence through intermediate steps but judges only against the source.
   - FactRot (EMNLP 2026) tracks facts against the original only.
   - No paper we found compares parent-only, root-only and both (§5).
5. **LLM judge:** if we add one, use Qwen3-8B in non-thinking mode with a 3-way prompt (§4).
6. **The model checks out** (§7):
   - F1 matches scikit-learn exactly.
   - The bootstrap matches a brute-force version.
   - 9 of 9 hand-checked synthetic labels are right.
   - The NLI label orders are read correctly for every checkpoint.
7. **On the team's real flags (28 Nov, §10):** read AUROC, not F1.
   - Thresholds are now tuned on the team's flags with cross-validation by passage.
   - "Flag every message" already gets macro-F1 0.345.
   - SBERT (mean AUROC 0.74) and TF-IDF (0.67) beat chance. On the flags length can speak to, they also beat
     word-count change alone (0.74–0.75 against 0.64).
   - Omission flags are dominated by the Llama hop (hop 4).
   - Neither cheap model shows a clear both-vs-single gain on shared flags. NLI and AlignScore on Colab are the real
     test.

---

## 1. Similarity baselines (SBERT cosine)

**What the literature shows**

| Finding | Number | Source |
|---|---|---|
| A negation-only document pair is ranked correctly far below chance (random = 25%, human = 100%) | all-mpnet-base-v2 **8.1%**; STS cross-encoder stsb-roberta-large **24.9%**; NLI cross-encoder nli-deberta-v3-base 30.2% | NevIR, EACL 2024 ✔ https://ar5iv.labs.arxiv.org/html/2305.07614 |
| Embeddings score a sentence **closer to its negation than to a true paraphrase** | e.g. bge-small 0.89 (paraphrase) vs 0.95 (negation) | Cao 2025, arXiv only, read from a figure (A) https://arxiv.org/pdf/2504.00584v2 |
| BERTScore barely moves when a number is wrong | sensitivity **0.044** for incorrect numbers (vs 0.26 tokenisation, 0.33 lowercasing) | DEMETR, EMNLP 2022 ✔ https://ar5iv.labs.arxiv.org/html/2210.13746 |
| Similarity metrics trail NLI on factual consistency | BERTScore-P (deberta-xl-mnli) average ROC AUC **71.4** vs ANLI 81.5 | TRUE, NAACL 2022 ✔ (71.4) https://ar5iv.labs.arxiv.org/html/2204.04991 |
| Embedding numeracy is near chance | MiniLM-L6 50.6%, MPNet 51.5% (chance 50%) | Deng et al., Findings EACL 2026 (A) https://aclanthology.org/2026.findings-eacl.289 |
| Counterpoint: for *graded* "same finding?" judgements across loosely related texts, cosine works | all-MiniLM-L6-v2 r = 73.98 vs NLI RoBERTa 35.71 | SPICED, EMNLP 2022 (A) https://aclanthology.org/2022.emnlp-main.117.pdf |
| BERTScore correlates mainly with *out-of-article* content errors, weakly with semantic-frame (contradiction-type) errors | Pearson 0.27 overall | FRANK, NAACL 2021 (A) https://ar5iv.labs.arxiv.org/html/2104.13346 |

So similarity should partly catch **additions** and barely catch **contradictions**. That is exactly the gap our
project is about.

**Our measurement (E2, §6):** on GOV.UK sentences, MiniLM gives a changed number 0.988 and a harmless rewording
0.994, so no threshold separates them.

**Which embedding model**

| Model | Size | Licence | STS score | Note |
|---|---|---|---|---|
| all-MiniLM-L6-v2 (current) | 22.7M | Apache-2.0 | 78.90 (MTEB v1) (A) | The canonical "naive similarity" model; SPICED and MPCG use it |
| Qwen3-Embedding-0.6B (2025) | 0.6B | Apache-2.0 | **86.57** (MTEB Eng v2) ✔ https://huggingface.co/Qwen/Qwen3-Embedding-0.6B | Strongest verified small open model; needs a task instruction on the query side |
| EmbeddingGemma-300m (2025) | 0.3B | Gemma licence, gated | 83.6 (Eng v2) (A) | Fallback; no float16 |

MTEB v1 and Eng v2 numbers are different benchmarks, so don't put them in one column of the report.

**Recommendation**
- Keep MiniLM as the main similarity baseline, and add Qwen3-Embedding-0.6B as a strong-model check.
- Don't add an STS cross-encoder: it scores 24.9% on NevIR, and STS training data rates contradictions 2–3 out of 5 by design.
- Report AUROC of (1 − max cosine) for addition and for "any change", plus score distributions per gold label.

---

## 2. Zero-shot NLI baseline

**Premise size: keep the whole message.**
- SummaC's granularity table (✔ https://ar5iv.labs.arxiv.org/html/2111.09525): with the stronger MNLI+VitaminC
  model, **full document as premise, one sentence as hypothesis, scores 73.1** balanced accuracy (zero-shot), the best
  zero-shot cell. Full vs full is 72.1. With a weaker MNLI-only model, full vs full drops to 56.4.
- SummaC also says the premise "should be coarser or equal" to the hypothesis ✔. Our hypothesis is one claim and our
  premise is an 80–120-word message, so this fits.
- InFusE (EACL 2024, (A) https://arxiv.org/html/2402.17630v1): on XSum, where documents are short, the full document
  beats SummaC-style sentence premises (72.77 vs 70.29).
- Zero-shot NLI accuracy "sharply drops" only near the ~400–512-token limit (Schuster et al. 2022, (A)
  https://ar5iv.labs.arxiv.org/html/2204.07447). Ours are about 110–170 tokens.
- **Ablation to add:** take the max over single reference sentences and over two-sentence windows, because
  retellings often merge sentences.

**Which score to use**
- P(neutral) on its own is the weakest NLI signal (SummaC Table 4 (A)). "Almost all low-scoring faithful generations
  are classified as neutral" (Steen et al., ACL 2023 (A)). "high contradiction probability [is] a more reliable
  predictor of unfaithfulness than low entailment probability" ✔ https://ar5iv.labs.arxiv.org/html/2305.16819
- **Change:**
  - keep `contradiction = P(c)`;
  - add `1 − P(e)` (any change) and `P(e) − P(c)` (support) as continuous scores for AUROC;
  - keep `P(n)` for addition, but **tune its threshold on dev**;
  - report how often verbatim or reworded claims come out as neutral.

**Known weak spots (expect errors here; slice the results by them)**

| Weak spot | Evidence | Source |
|---|---|---|
| Numbers | EQUATE: BERT 36.9 on the numerical Stress Test (majority class 33.3); 42.2 on AWPNLI (50.0) | (A) https://arxiv.org/pdf/1901.03735 |
| Dates and durations | DeBERTa-large-MNLI 51.57 on temporal order; "produced entailment for 83%" | (A) https://ar5iv.labs.arxiv.org/html/2110.01113 |
| Hedges ("probably", "likely") | RoBERTa-MNLI 41.7–54.6 against 50% chance | (A) https://arxiv.org/html/2211.03358v2 |
| Paraphrase stability | Models change their prediction on 8–16% of paraphrased inputs | PaRTE, ACL 2023 (A) https://aclanthology.org/2023.acl-short.76/ |

**Checkpoints: label orders read from each `config.json`** ✔

| Checkpoint | Order | Note |
|---|---|---|
| MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli | entailment, neutral, contradiction | Recommended strong NLI |
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | entailment, neutral, contradiction | Our default |
| cross-encoder/nli-deberta-v3-xsmall | contradiction, entailment, neutral | Laptop test model |
| tasksource/ModernBERT-large-nli (new) | entailment, neutral, contradiction | 2048 positions, Apache-2.0 |
| dleemiller/finecat-nli-v2-l (new) | entailment, neutral, contradiction | About 8k positions, Apache-2.0 |
| dleemiller/ModernCE-large-nli (new) | contradiction, entailment, neutral | Different order again |

Our code reads these names at run time, so all of them work unchanged.

**Thresholds**
- MiniCheck and LLM-AggreFact use a fixed 0.5 (MiniCheck-DeBERTa 72.6 fixed vs 73.8 tuned).
- FactCG: 75.6 fixed vs 77.2 tuned (A).
- SummaC tunes one threshold per dataset on validation data, and reports balanced accuracy because positive rates
  range from 6% to 91% (A).
- **Plan:** report a fixed rule and a dev-tuned threshold side by side. Once real dev data exists, tune with
  leave-one-seed-out cross-validation.

**The two binary checkers (MiniCheck, FactCG) are not NLI models**
- Both have 2 outputs, and index 1 = supported ✔ (MiniCheck model card and `inference.py`; FactCG `inference.py`).
- **MiniCheck input:** `doc + tokenizer.eos_token + claim` ✔.
- **FactCG input:** an instruction template, `"{doc}\n\nChoose your answer: based on the paragraph above can we
  conclude that \"{claim}\"?\n\nOPTIONS:\n- Yes\n- No\nI think the answer is "`, with `max_length=2048` and
  `truncation='only_first'` ✔.
- Our NLI loader correctly refuses them, so they need a small binary wrapper. To split "not supported" into
  contradicted vs added, use NLI as a second stage.

---

## 3. TF-IDF + LR and the synthetic training data

**E1: claim-only probe** (the model sees only the child claim, no parent or root), synthetic demo data:

| Model (sees) | parent contra. | parent add. | root contra. | root add. | macro-F1 |
|---|---|---|---|---|---|
| TF-IDF, claim only | 0.21 | 0.57 | 0.51 | **0.96** | 0.56 [0.49, 0.62] |
| SBERT, claim only | 0.25 | 0.40 | 0.34 | 0.63 | 0.40 [0.35, 0.46] |
| TF-IDF + LR, claim + both references | 0.82 | 0.95 | 0.76 | 0.98 | 0.88 [0.81, 0.93] |

**Diagnosis:** added clauses came from 7 templates ("…with N new jobs expected"), so their wording gave them away.
This is the hypothesis-only artefact known from Gururangan et al. 2018 and Falsesum (B_methods §5.2).

**The fix (now in the package; `synthetic.py`, `data/donors_govuk.jsonl`).**
- **Added text:** comes from real sentences of the 25 reserve stories, which are used nowhere else. The 13 train
  donors and 12 eval donors are different stories.
- **Antonym edits:** "increased" → "decreased", "approved" → "rejected", and so on. Contradictions are no longer
  always the word "not", a known cue (Gururangan).
- **Rewording:** "around" → "about" now applies only before numbers (no more "about the world").
- **Name swaps:** one-word names must appear at least twice (no more junk like "Reactor").
- **Standing check:** the claim-only probe now runs in every demo (`rt_baselines/probe.py`; also `python -m
  rt_baselines probe`). A test makes sure it catches the old template leak and stays low on the new data.

**After the fix:** the demo re-run on 10 held-out seeds, 367 claims:

| Model (sees) | context | parent contra. | parent add. | root contra. | root add. | macro-F1 |
|---|---|---|---|---|---|---|
| TF-IDF, claim only (probe) | – | 0.22 | 0.11 | 0.42 | 0.22 | **0.24** [0.17, 0.30]; chance 0.20 |
| TF-IDF + LR | parent | 0.55 | 0.99 | 0.35 | 0.48 | 0.59 [0.55, 0.64] |
| TF-IDF + LR | root | 0.33 | 0.36 | 0.50 | 0.97 | 0.54 [0.44, 0.60] |
| TF-IDF + LR | both | 0.48 | 0.95 | 0.52 | 0.97 | **0.73** [0.65, 0.79] |
| SBERT + LR | both | 0.49 | 0.78 | 0.55 | 0.86 | 0.67 [0.61, 0.71] |

**Reading:**
- **The probe is near chance,** so the references carry the signal. Root contradiction (0.42) is still a little
  above its base rate; inherited edits such as "not" are partly visible from the claim alone.
- **Addition is easy** for TF-IDF (0.95–0.99), because added text shares few words with the reference.
- **Contradiction is the hard label** for every baseline (about 0.3–0.6).
- **Within a label group, "both" does not help the learned baselines.**
  - Parent labels: TF-IDF −0.05 [−0.11, 0.00]; SBERT+LR −0.06 [−0.09, −0.03].
  - Root labels: TF-IDF +0.01 [−0.00, +0.04].
  - So simple models do not learn to combine references. That is the room ClaimDriftNet has to show it can use.

**TF-IDF regularisation, re-checked on the leak-free data** by 4-fold cross-validation grouped by seed over the 40
training seeds:

| Setting | Mean macro-F1 (fold SD) |
|---|---|
| L2 C=10 (new default) | **0.720** (0.004) |
| L1 C=10 | 0.708 (0.004) |
| L2 C=3 | 0.699 (0.004) |
| L1 C=3 (old default, chosen on leaky data) | 0.691 (0.012) |
| L2 C=1 | 0.677 (0.008) |
| L1 C=1 | 0.651 (0.004) |

A single 10-seed dev split had picked L2 C=10 too. On the 10 held-out seeds, though, L1 C=3 would have scored higher
(0.80 vs 0.73 with both references). We did not switch: choosing by the evaluation seeds would be tuning on test.

The lesson for the real data is that 10 seeds is a noisy basis for choosing settings, so use grouped
cross-validation over the train families.

---

## 4. LLM-as-judge baseline (optional)

- **Small open models on LLM-AggreFact** (binary, balanced accuracy):
  - Llama-3.1-8B-Instruct **70.3** ✔ https://arxiv.org/html/2510.00880v1
  - Bespoke-MiniCheck-7B 77.4, fine-tuned (A)
  - Qwen3-4B-Instruct 75.6 vs Qwen3-4B-Thinking 73.1, with thinking using about 8× more tokens (A)
    https://arxiv.org/html/2605.29712
  - Granite Guardian 3.3 8B: 0.761 (A)
- **Biases:**
  - Judges are lenient (true-negative rate lags the true-positive rate) and biased against heavily paraphrased
    outputs (Godbole & Jia (A) https://arxiv.org/html/2501.14883). Retellings are heavy paraphrases, so expect false
    "not supported".
  - 2024-era 7–14B models are poor at fine-grained error typing (ANAH (A)).
- **Recommendation:** Qwen3-8B, non-thinking, temperature 0.
  - Prompt: one claim plus one or two labelled reference blocks (PARENT / ROOT / both), output
    SUPPORTED / CONTRADICTED / NOT_MENTIONED, with "use only the reference text".
  - Read the label-token log-probabilities to get scores for AUROC.
  - Swap the block order on a subset to measure position bias.
  - The judge should be a **different model family** from the one that generated the chains.
  - Cost: about 600–700 input tokens per call; about an hour on one GPU for the whole dataset (agent estimate).

---

## 5. Related work update (novelty check)

| Paper | What it does | References used | Source |
|---|---|---|---|
| **VeriTrail**, ICLR 2026 | Traces a claim back through intermediate generation steps to find evidence. The verdict is whether the final output is supported by the root sources. Balanced accuracy 84.6 / 83.0 (FABLES+ / DiverseSumm+) | Final judgement vs the **root**; intermediate steps used only for tracing | ✔ https://arxiv.org/html/2505.21786v2 ; ✔ https://proceedings.iclr.cc/paper_files/paper/2026/hash/42ec51d1031d25eca238ccc67559fe84-Abstract-Conference.html |
| **FactRot**, EMNLP 2026 | Typed fact survival over iterative LLM rewriting: OR = 0.743 per hop; faithfulness prompts help by "0.13–0.16 absolute" | A fixed ledger of facts from the **original** | ✔ https://aclanthology.org/2026.emnlp-main.2472/ |
| **MPCG**, 2025 (arXiv only) | Multi-round misinformation rewriting; MiniLM cosine Original→Round 1 **0.644**, Round 1→Round 2 0.699 | Similarity to **both** the original and the previous round, but descriptive only | ✔ https://arxiv.org/html/2509.16564 |
| Lost Before Translation, 2026 (arXiv only) | 100-hop chains; 34% of information units survive | Original | (A) https://arxiv.org/html/2602.17674v1 |
| Hallucination Snowball, 2026 (arXiv only) | A judge with no ground-truth access falls from 72.0% to 50.9% over 4 agents; a checker with source access from 91.9% to 67.1% | Indirect support that access to the source helps | (A) https://arxiv.org/html/2608.14588 |

**Wording for the report:** prior work measures drift against the source (FactRot, Lost Before Translation) or
traces evidence through intermediate steps to judge against the source (VeriTrail). We found no work that labels each
claim against both the parent and the root and tests whether combining them improves detection.

---

## 6. Experiments on real models

### E2: how each model reacts to each kind of edit

Pairs: (original GOV.UK sentence, edited sentence) for every sentence of the 50 main seeds.

**Similarity:** mean cosine between the original and the edited sentence (1.0 = identical):

| Edit (correct answer) | n | TF-IDF | all-MiniLM-L6-v2 | all-mpnet-base-v2 |
|---|---|---|---|---|
| identical (same) | 205 | 1.000 | 1.000 | 1.000 |
| light rewording (same) | 57 | 0.943 | 0.994 | 0.995 |
| number change (contradicted) | 116 | 0.938 | **0.988** | **0.980** |
| month change (contradicted) | 52 | 0.957 | **0.993** | **0.995** |
| negation (contradicted) | 160 | 0.985 | 0.928 | 0.870 |
| name swap (contradicted) | 127 | 0.904 | 0.857 | 0.877 |
| added clause (added) | 205 | 0.860 | 0.933 | 0.923 |

**NLI:** share of pairs whose top label is entailment / neutral / contradiction. Premise = original,
hypothesis = edited; a fixed random sample of 25 pairs per edit type, because the CPU was overloaded:

| Edit | xsmall | MoritzLaurer base (our default) | MoritzLaurer large (ling-wanli) |
|---|---|---|---|
| identical | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |
| light rewording | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |
| number change | 0 / 0 / **100** | 0 / 0 / **100** | 4 / 8 / **88** |
| month change | 0 / 0 / **100** | 0 / 0 / **100** | 0 / 0 / **100** |
| negation | 0 / 0 / **100** | 0 / 0 / **100** | 0 / 0 / **100** |
| name swap | 0 / 36 / 64 | 4 / 20 / 76 | 4 / 36 / 60 |
| added clause | 0 / **100** / 0 | 0 / **100** / 0 | 0 / **100** / 0 |

**What this shows**
1. **Similarity can't separate a changed number or month from a harmless rewording.**
   - MiniLM gives 0.988 (number) and 0.993 (month) against 0.994 for rewording, so no threshold can separate them.
     This matches NevIR and DEMETR (§1).
   - Similarity reacts more to negation and name swaps (0.86–0.93), but those scores overlap with added clauses
     (0.92–0.93), so it can't tell a contradiction from an addition either.
2. **TF-IDF is just as blind to numbers** (0.938 vs 0.943 for rewording). It only catches them once the classifier
   learns which words differ, which is why TF-IDF + LR does well on contradictions and plain cosine does not.
3. **NLI gets almost every clean minimal pair right.** Number, month and negation edits come out as contradiction;
   added clauses as neutral; rewording as entailment. Name swaps are split between contradiction and neutral
   (60–76% contradiction), which is defensible: a different organisation may just be another fact.
4. **But these pairs are easy on purpose.** One edit, light rewording, a single sentence. The literature (§2) shows
   NLI is weaker on real paraphrases, numbers inside longer text, dates and hedges. Two consequences:
   - Expect real-chain numbers to be lower.
   - Follow FactCG's adversarial filtering: drop synthetic training items that NLI already gets right with high
     confidence, or the trained models learn only the easy cases.
5. **The large NLI model was no better than base here** (88% vs 100% on numbers). At n = 25 per type that is within
   noise, so keep base as the default and decide large vs base on real dev data.

With n = 25 per edit type, a 100% cell has a 95% interval of roughly 86–100%.

### E3: NLI checkpoints on the full synthetic eval set (deferred)

This experiment needs about 2,300 NLI pairs per checkpoint. On this laptop (100% CPU, about 500 MB free RAM) that is
hours, while on a GPU it is minutes. The command is ready:
`python experiments/run_experiments.py nli --models <checkpoints>`. It reports a fixed 0.5 rule and thresholds
tuned on a synthetic dev split, side by side.

---

## 7. Double-check of the model (code audit)

| Check | Result |
|---|---|
| Per-label F1 and macro-F1 vs `sklearn.metrics.f1_score`, all 4 models × 3 contexts × 4 labels | Identical to 4 decimal places (largest gap 5e-05 = rounding) |
| Bootstrap CI vs an independent brute-force loop (TF-IDF, both) | [0.808, 0.928] vs [0.809, 0.927]: same within resampling noise |
| Synthetic labels, 9 random claims read by hand (inherited, reverted, added, copied cases) | 9/9 correct |
| NLI label order | Read from `config.id2label` by name; verified on the 6 configs above, including both label orders |
| Binary checkers (MiniCheck, FactCG) | Correctly refused by the NLI loader, since their labels are not NLI names |
| Tests | 42 tests; 40 pass on every run, and the 2 real-model tests (SBERT, MoritzLaurer NLI) pass when switched on |

**Issues found:**
1. **NLI speed bug, fixed.**
   - What happened: the `MoritzLaurer/*` checkpoints are stored in float16, and transformers 5 keeps that dtype, so
     on a CPU they ran in slow float16 maths.
   - Measured: 922 pairs took **2,649 s** for MoritzLaurer base vs 240 s for the same-size `cross-encoder` base.
   - Fix: `nli.py` now converts to float32 on CPU (64 pairs: 19 s base, 56 s large). Predictions are unchanged, and a
     test now checks the dtype.
2. **Template leak in the synthetic additions (§3). Fixed:** additions now come from real donor sentences, and the
   probe runs in every demo.
3. **Rewording rule** "around" → "about" applied everywhere. **Fixed:** now only before numbers.
4. **Junk single-word names in the swap pool. Fixed:** a one-word name must appear at least twice.
5. **TF-IDF default (L1 C=3) had been chosen on the leaky data. Fixed:** re-chosen by grouped cross-validation
   (L2 C=10).

Issues 2–5 affected how realistic the data and settings were; none made a label wrong.

---

## 8. Recommended changes, most important first

1. ~~Synthetic additions from real sentences, with separate donor stories for train and eval.~~ **Done** (§3).
2. ~~Keep the claim-only probe as a standing check.~~ **Done**: it runs in every demo. Report it in the paper, as
   Falsesum does.
3. **NLI:** add the `1 − P(e)` and `P(e) − P(c)` scores, AUROC, the sentence/window premise ablation, and results
   sliced by number/date/hedge.
4. **Similarity:** add Qwen3-Embedding-0.6B. Report AUROC and per-edit-type scores.
5. **Binary checkers:** add MiniCheck-DeBERTa-L and FactCG-DeBERTa-L wrappers, with NLI as the second stage for
   contradicted vs added.
6. **LLM judge:** add one (Qwen3-8B non-thinking, 3-way prompt, log-probability scores).
7. **Thresholds:** report fixed and dev-tuned side by side, tuning with leave-one-seed-out cross-validation once real
   dev labels exist.
8. ~~Small fixes: the rewording rule and the name pool.~~ **Done**, plus antonym edits.
9. **Choose settings by grouped cross-validation** over the train families, not a single small dev split (§3).

## 9. Second round (24 Nov): Colab, AlignScore, and sentence scores → message flags

**Running on Colab (checked ✔).**
- **Free tier:** GPUs are "heavily restricted" and "Colab does not publish these limits". Free notebooks run "at most
  12 hours" (https://research.google.com/colaboratory/faq.html).
- **Current GPU image** (https://raw.githubusercontent.com/googlecolab/backend-info/main/pip-freeze.gpu.txt): torch
  2.14.1+cu130, transformers 5.23.0, sentence-transformers 5.7.0, **scikit-learn 1.6.1**, numpy 2.4.6.
  - Our code already handles scikit-learn below 1.8, where the L1/L2 setting is spelled `penalty=`.
  - transformers is the same version we tested with.
- **If no free GPU is offered,** the same run works on CPU with the same results, just slower.

**The exact notebook command was run end to end** on a copy of the real chain log, with two NLI checkpoints at once.
Both kept separate names in every sheet. This laptop could only manage the small checkpoints; Colab runs base + large.

**Sentence scores → message flags (E4).**
- **Literature (✔ = re-checked):**
  - Papers tune the threshold on the combined score using validation data (SummaC ✔).
  - SummaC Table A1 ✔: max over the document, then mean over summary sentences = 72.1, against 68.8 for min (the
    "any sentence" rule) and 69.1 for max.
  - MiniCheck's 7B model uses the "any sentence fails" rule (`final_score = np.min(...)` ✔), the same rule as our flags.
  - With a per-sentence false-alarm rate p, a k-sentence message is falsely flagged with probability 1−(1−p)^k: 23%
    for p = 0.05, k = 5. Hence tuning per message.
- **Our test:** synthetic held-out seeds; thresholds tuned on half the seeds and tested on the other half
  (`experiments/run_experiments.py aggregation`). Message-level macro-F1 over the 6 flags:

  | Model | max @ sentence threshold (current) | max @ message-tuned | mean @ tuned | noisy-OR @ tuned | AUROC max / mean |
  |---|---|---|---|---|---|
  | tfidf_lr | 0.883 | 0.890 | 0.888 | 0.871 | 0.936 / 0.941 |
  | sbert_cosine | **0.871** | 0.865 | 0.869 | 0.857 | 0.968 / 0.971 |
  | sbert_lr | 0.813 | 0.804 | **0.823** | 0.809 | 0.912 / 0.915 |

  All methods are within about 0.02 of each other, which is within noise for 10 seeds. So the current rule does
  **not** lose accuracy on this data.
- **For the real chains:**
  - Once you have about 50+ flagged messages, re-tune the threshold per message by cross-validation.
  - Keep "max", because it matches the labels' "any sentence" rule.
  - Always read the threshold-free AUROC, now in the workbook, alongside F1.

**AlignScore: now included and tested (`rt_baselines/alignscore.py`).**
- **Why the pip routes fail** (research agent): upstream needs torch < 2, Lightning < 2 and transformers < 5, and has
  no Python 3.13 wheels. The PyPI fork `alignscore-SpeedOfMagic` 0.1.4 still pins numpy < 2 and transformers < 5.
- **What we did:** a scoring-only re-implementation adapted from AlignScore (MIT) via lm-polygraph's Lightning-free
  port (MIT ✔ via the GitHub API and LICENSE.md).
  - I read the whole port (906 lines).
  - Dropped: training code, spaCy, and its automatic `pip install`.
  - Added: the loader refuses to run if any needed weight is missing, instead of silently ignoring it as the port's
    `strict=False` did.
- **3-way class order, checked ✔ in AlignScore's own training code** (`generate_training_data.py`):
  VitaminC / FEVER "convert to nli style label": SUPPORTS → 0, REFUTES → 2, else → 1; MNLI uses the HF order.
  So 0 = aligned, 1 = not stated, 2 = contradicted. Our mapping: contradiction = P(2), addition = P(1),
  omitted = 1 − P(0). The official AlignScore score P(0) is kept as `support`.
- **Real-weights test with AlignScore-base** (`yzha/AlignScore`, MIT, 1.97 GB):
  - **Loading:** 0 missing weights; only `position_ids` unused. The safe loader (`weights_only=True`) accepted the
    file.
  - **Known pairs:** identical 0.999 aligned; rewording 0.999 aligned; changed number 0.994 contradicted; changed
    year 0.796 contradicted; negation 0.998 contradicted; added fact 0.985 not stated; unrelated 0.890 not stated.
  - **Edit-sensitivity run** (25 pairs per edit type; re-run with the updated edit generator, so the pairs differ
    slightly from the NLI run in §6). Top label aligned / not stated / contradicted:

    | Edit | Result |
    |---|---|
    | rewording | 100 / 0 / 0 |
    | number change | 4 / 0 / **96** |
    | month change | 0 / 0 / **100** |
    | negation | 0 / 0 / **100** |
    | name swap | 0 / 12 / **88** (NLI: 60–76) |
    | added clause | 0 / **100** / 0 |

- **Default for the real chains:** AlignScore-large, the paper's main model (4.9 GB file), run on Colab.
  Thresholds are fixed at 0.5, as MiniCheck does; tune them per message once your flags exist (now done, §10).

## 10. Third round (28 Nov): thresholds tuned on the team's flags, and the paired both-vs-single test

**Why.** The finished Chain Log has real flags. With the thresholds learned on synthetic chains, TF-IDF marked
"adds a fact" on 96% of real hops: the thresholds do not transfer. Exp 2 also needs a both-vs-single test at
message level.

**What changed** (`chainlog.py`: `tune_thresholds`, `_group_stats`, `compare_contexts_messages`):
- **Thresholds tuned on team flags, cross-validated by passage.** For each model, context and flag, the flagged
  passages are split into k = 5 groups (one fixed shuffle, seed 18; Chain A and B of a passage stay together). Each
  group's messages are judged with the F1-maximising threshold from the other 4 groups. So no message's own flag
  sets its threshold. A test checks this: flipping one message's flag never changes its decision, or any decision in
  its passage. Messages without team flags use the threshold tuned on all flagged messages. Fewer than 2 flagged
  passages, or no positives, means the synthetic threshold is kept, and the `thresholds` sheet says so.
- **Intervals.** Whole passages are resampled 10,000 times. The same draws are shared by every model and context,
  which makes the context comparison paired.
  - F1 intervals come from summing per-passage TP/FP/FN.
  - AUROC intervals use the first 2,000 draws, as a weighted Mann-Whitney statistic (weight = times the passage was
    drawn). A test checks it against the plain AUROC on duplicated data.
  - The intervals hold the out-of-fold decisions fixed, so they do not include the spread from re-tuning thresholds.
- **Both vs single.** For each model, both minus parent and both minus root, in macro-F1 and in mean AUROC, with
  paired 95% intervals.
  - "Shared flags": only flags both contexts can score. This is the fair test.
  - "All flags": a flag one reference cannot see counts as F1 = 0, for example root omission with the parent only.
    This favours "both" by construction, so it is not evidence on its own.
- **Floor row.** "Flag every message": F1 = 2p / (1 + p) per flag, where p is the share of messages flagged yes.

**First real numbers (laptop, cheap models only).** Chain Log downloaded 28 Nov:
- 480 of 500 hops filled.
- 400 messages flagged, from 40 passages: Shani, Esther and Desmond all 6 flags; Zhi Kai parent flags only so far.
- The NLI and AlignScore runs are still to do on Colab.

| Model | Context | Mean AUROC [95% CI] | Macro-F1, tuned [95% CI] | Macro-F1, synthetic thresholds |
|---|---|---|---|---|
| SBERT cosine | parent | 0.722 [0.682, 0.762] | 0.198 [0.170, 0.224] | 0.171 |
| SBERT cosine | root | 0.686 [0.626, 0.750] | 0.199 [0.167, 0.227] | 0.191 |
| SBERT cosine | both | **0.741** [0.706, 0.777] | 0.319 [0.285, 0.349] | 0.288 |
| TF-IDF + LR | parent | 0.626 [0.593, 0.658] | 0.276 [0.237, 0.313] | 0.233 |
| TF-IDF + LR | root | 0.611 [0.568, 0.655] | 0.290 [0.247, 0.328] | 0.263 |
| TF-IDF + LR | both | 0.665 [0.629, 0.704] | **0.376** [0.330, 0.417] | 0.354 |
| Flag every message | – | 0.5 | 0.345 | – |

- **Read AUROC, not F1.** "Flag every message" already reaches macro-F1 0.345, above SBERT and close to TF-IDF.
  SBERT's F1 is also pulled down because it cannot see contradictions (F1 = 0 on those 2 flags).
- **Per flag.** Omission is the easiest flag (TF-IDF AUROC 0.82 against the parent, 0.77 against the root; SBERT
  0.82 / 0.74). Addition is moderate (about 0.70). Contradiction is at chance for TF-IDF (0.49–0.52), as expected
  from word overlap.
- **Both vs single, shared flags.** No F1 difference is clear for either model.
  - SBERT: both − parent +0.005 [−0.023, +0.032]; both − root +0.027 [−0.006, +0.063].
  - TF-IDF: −0.017 [−0.045, +0.005] and −0.007 [−0.036, +0.016].
  - Mean AUROC leans towards "both" for every pair (+0.019 to +0.028), but only TF-IDF both − root excludes 0
    (+0.024 [+0.008, +0.042]).
  - So the cheap baselines give little support for the hypothesis yet. The NLI and AlignScore runs are the real test.

**Length and hop are strong shortcuts for omission (check before claiming a model "detects omissions").**
- 72 of the 89 hops flagged `parent_omission` are hop 4, the Llama-3.1-8B hop, which shortens text the most.
- For `parent_omission`, "is this hop 4?" alone gets AUROC 0.892, above TF-IDF and SBERT (both 0.820). Word-count
  drop alone gets 0.771.
- For `root_omission` the shortcuts are weaker: 0.682 for "is hop 4", 0.686 for length.
- The workbook now has a `reference: length change only` row: AUROC of word count alone per flag (shorter =
  omission, longer = addition; contradiction left out). Results:

  | | parent_addition | parent_omission | root_addition | root_omission | Mean (4 flags) |
  |---|---|---|---|---|---|
  | Length only | 0.523 | 0.771 | 0.566 | 0.686 | 0.636 |
  | TF-IDF, both | 0.695 | 0.820 | 0.698 | 0.769 | 0.746 |
  | SBERT, both | 0.711 | 0.820 | 0.694 | 0.739 | 0.741 |

  So both models beat length, mostly on additions, but the omission margin is small.
- **For the report:**
  - Show the length row next to the models.
  - Break omission results down by hop.
  - Say that hop and model cannot be separated, because every chain uses the same model at each hop.
  - "Is hop 4" is a property of this data design, not a method, so it is not a row in the workbook.
- The two models' identical `parent_omission` AUROC (0.8202) is a coincidence, checked: the models order 4,404 of
  the 27,679 positive–negative pairs differently, but both totals come to 22,701 wins.

## Not verified / limits

- **Agent findings marked (A) were not re-opened by me.** That includes all EQUATE, dates, hedging, InFusE, SPICED,
  FRANK, Deng, Cao and LLM-judge numbers except Llama-3.1-8B.
- **Cao 2025's similarity values were read off a figure.**
- **Evaluation-only datasets with separate contradicted vs unsupported labels**, found by an agent (A) and not checked:
  RAGTruth (MIT), FaithBench, ANAH.
- **All our numbers are on synthetic chains.** They test the pipeline and the label logic, not real AI drift.
