# ClaimDriftNet v1 results (2 Dec 2026)

ClaimDriftNet v1 was built from Ko Ko's architecture notes (`NLP ARCHITECTURE.pdf`) and
`configs/models/claimdriftnet.yaml`, because the repo had no ClaimDriftNet code yet. **Ko Ko to confirm** it matches
the design, or to compare his own version on the same protocol.

- Code: `src/rt_baselines/claimdriftnet.py`. Tests: `tests/baselines/test_claimdriftnet.py`.
- Input: the final baseline scores (`results/baselines/baseline_scores_all_passages.xlsx`). No GPU is needed: it
  re-uses the verifier scores from the Colab run.
- Files here: `results.json` (every number below) and `hop_scores.jsonl` (scores and yes/no decisions for every hop,
  for the web app).

Run it again (CPU, about 4 minutes):

```bash
python -m rt_baselines.claimdriftnet --scores results/baselines/baseline_scores_all_passages.xlsx \
  --sheet-dir data/sheet --out runs/claimdriftnet
```

## How it follows the architecture

| Architecture step | v1 | Not yet (v2) |
|---|---|---|
| Claim extraction | Sentences: the same claims the baselines use | Qwen3-4B-Instruct-2507 atomic claims (needs a GPU) |
| Verification, child-centred (does a child claim contradict or add?) | Each claim scored against the parent and against the root by 3 frozen verifiers (AlignScore-large, NLI DeBERTa-v3 base and large), averaged | Explicit claim alignment before NLI |
| Verification, reference-centred (does a key reference claim survive?) | Coverage-style omission score of each verifier against each reference, averaged | Key vs supporting claims |
| D_local(t) = D(S_t−1, S_t) | **Local head:** child against parent | – |
| D_cumulative(t) = D(S_0, S_t) | **Cumulative head:** child against root, *or inherited*: the parent already contradicted the root (scored at the previous hop) and this hop kept that part | – |
| Model learning | Zero-shot: no training, nothing tuned on labels | A learned head (tried, see below) |

Hop number and model identity are never inputs, so the model cannot learn the hop-4 shortcut.

## Results (all 500 hops, same protocol as the baselines)

Cross-validated thresholds, a cluster bootstrap over passages, and paired differences.

| Model (both references) | Macro-F1 [95% CI] | Mean AUROC [95% CI] | P-C | P-A | P-O | R-C | R-A | R-O |
|---|---|---|---|---|---|---|---|---|
| **ClaimDriftNet v1** | **0.532** [0.485, 0.575] | **0.795** [0.763, 0.827] | .673 | **.810** | **.957** | .643 | **.798** | **.890** |
| AlignScore-large | 0.511 [0.464, 0.555] | 0.781 [0.755, 0.808] | .659 | .776 | .946 | **.660** | .775 | .868 |
| NLI DeBERTa-v3-base | 0.518 [0.469, 0.561] | 0.777 [0.741, 0.810] | **.678** | .773 | .936 | .619 | .793 | .861 |
| NLI DeBERTa-v3-large | 0.513 [0.461, 0.560] | 0.760 [0.721, 0.799] | .595 | .784 | **.957** | .590 | .747 | .885 |
| ClaimDriftNet, learned heads | 0.469 [0.426, 0.513] | 0.695 [0.654, 0.739] | .706 | .691 | .919 | .540 | .440 | .876 |

P = against the parent, R = against the root; C = contradiction, A = addition, O = omission (AUROC per flag).

**Paired differences: ClaimDriftNet v1 minus each baseline (both references)**

| Against | ΔAUROC [95% CI] | ΔF1 [95% CI] | Verdict |
|---|---|---|---|
| AlignScore | +0.015 [−0.005, 0.034] | +0.021 [−0.010, 0.049] | **tied** |
| NLI-base | +0.018 [0.001, 0.037] | +0.014 [−0.007, 0.035] | slightly better on AUROC, tied on F1 |
| NLI-large | +0.035 [0.010, 0.062] | +0.019 [−0.008, 0.047] | better on AUROC |

**Exp 2, on matched targets**

| Labels | Comparison | ΔF1 [95% CI] | ΔAUROC [95% CI] |
|---|---|---|---|
| Root labels | both − root only | −0.007 [−0.024, 0.010] | +0.004 [−0.006, 0.014] |
| Parent labels | both − parent only | 0 (the local head uses the parent only) | 0 |

**Change status** (new / carried over / corrected back / no change, pooled over the 3 types)

| Model | Macro-F1 [95% CI] |
|---|---|
| ClaimDriftNet v1 | 0.450 [0.416, 0.486] |
| NLI-base | 0.483 [0.427, 0.531] |
| AlignScore | 0.455 [0.419, 0.490] |

ClaimDriftNet v1 minus NLI-base: [−0.062, 0.001], so the two are tied.

## What this means

1. ClaimDriftNet v1 has the best point estimates on both metrics, but it is **tied with AlignScore**. Its edge over
   single verifiers comes from **averaging three verifiers**, not from using a second reference.
2. **The hypothesis is not supported.** ClaimDriftNet can use both references, and the root head gains nothing
   measurable from the parent (+0.004 AUROC, interval includes zero).
3. **Why fusing gives no gain.** Inherited-error evidence only helps when the verifier caught the error one hop
   earlier. Of the 75 carried-over root contradictions, the verifiers miss 52 at this hop (score below 0.1), and only
   7 of those 52 were caught one hop earlier; scores at the two hops correlate at 0.61. The bottleneck is the
   verifier, not the number of references.

## What we changed after seeing results (disclose this)

1. **The learned heads were planned first, and failed.**
   - The plan was a logistic regression per label on 37–120 features (verification, factual and cross-reference),
     5-fold cross-validation by passage, settings fixed before the run.
   - It overfits 400 training hops per fold and scores below its own inputs: root-addition AUROC is 0.44, while its
     NLI input alone reaches 0.79.
   - We report it as a negative result. The zero-shot fusion was designed after this failure and is not tuned on
     labels.
2. **We removed the "corrected back" term from the local head.**
   - A unit test showed that a verifier missing an inherited error looks exactly like a correction. Because that
     happens 52 times in 75, the term raised false alarms: parent-contradiction AUROC fell from 0.673 to 0.630.
   - With the term, ClaimDriftNet scored AUROC 0.788 and F1 0.519. Without it, 0.795 and 0.532.
   - Because of these two post-hoc choices, don't over-read the narrow wins over NLI-base and NLI-large.

## Data note

`results.json` and `hop_scores.jsonl` come from the 30 Nov Chain Log, the same data as the baseline results. The main
model uses only the verifier scores, so it does not change with the B_049 h2–h5 texts re-collected on 2 Dec:
re-running the command above on today's `data/sheet/` (4 Dec) gives every main-model number exactly. The learned
variant also reads the message texts, so it moves slightly: AUROC 0.695 [0.652, 0.739], F1 0.469 [0.426, 0.512].

## Suggested report text (if the team agrees)

**§4.3 ClaimDriftNet** (about 140 words)

> ClaimDriftNet follows our architecture's two levels of analysis. Each child claim (a sentence in v1) is verified
> against the parent and against the root by three frozen entailment verifiers (AlignScore-large and both NLI models),
> whose scores are averaged; omission is the averaged coverage score against each reference. A local head scores the
> parent labels from the child against the parent, D(S_t−1, S_t). A cumulative head scores the root labels from the
> child against the root, D(S_0, S_t), and also counts an error as inherited when the parent already contradicted the
> root and this hop kept that part. Nothing is trained on our labels. A learned version (a logistic regression per
> label on verification, factual and cross-reference features, with passage cross-validation) overfit the 500 hops and
> scored lower (AUROC 0.70), so we report it only as a negative result. Atomic claims from Qwen3-4B-Instruct-2507 are
> left for future work.

**§5.1:** ClaimDriftNet has the highest scores (macro-F1 0.532, AUROC 0.795) but is tied with AlignScore (+0.015 AUROC
[−0.005, 0.034]); its edge over single verifiers comes from averaging three of them.

**§5.2:** ClaimDriftNet, which can use both references, gains nothing on root labels either (+0.004 AUROC [−0.006,
0.014]): of 75 carried-over root contradictions, the verifiers miss 52 at that hop, and only 7 of those were caught
one hop earlier, so inheriting evidence from the parent rarely helps.

## Next (v2, Ko Ko)

- Your v2 ideas plug in at step 1 (Qwen atomic claims) and at the verifier (fine-tuned DeBERTa with factual
  features). The finding above suggests the verifier is where a gain would come from.
- To compare another implementation on the same protocol: pass its per-hop scores to `evaluate_messages` in
  `rt_baselines.chainlog`, as `run()` in `claimdriftnet.py` does (same thresholds, bootstrap and paired tests).
