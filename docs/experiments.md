# Experiments

## Labels (`configs/labels.yaml`)

Per child claim, per reference: `preserved` · `contradicted` · `added`; reference claims with no match: `omitted`.
Derived provenance: `new_at_hop` · `inherited` · `faithful` (needs both references).

## Context conditions

| Condition | Model input |
|---|---|
| parent | `claim [SEP] parent` |
| root | `claim [SEP] root` |
| both | `claim [SEP] ROOT: root [SEP] PARENT: parent` |

## Experiments

| Exp | Question | Data | Primary metric |
|---|---|---|---|
| 1 (core) | Can models tell paraphrase from factual change? | 500 adjacent pairs | macro-F1 |
| 2 (core) | Does *both* beat parent-only and root-only? | 400 triples | macro-F1 difference, paired bootstrap over families |
| 3 (optional) | Does it transfer to real cross-outlet news? | DiverseSumm events | macro-F1 |

Hypothesis is supported if the 95% CI of (both − single) excludes zero for both single references.

## Models

| Model | Status |
|---|---|
| SBERT cosine threshold | frozen baseline |
| TF-IDF + LogReg | trained baseline |
| AlignScore | frozen baseline |
| DeBERTa-v3 NLI (zero-shot) | frozen baseline, fallback main model |
| DeBERTa-v3 fine-tuned | trained |
| ClaimDriftNet (DeBERTa + factual features, 2 heads) | trained, main model |
| ClaimDriftNet + LSTM | stretch |
