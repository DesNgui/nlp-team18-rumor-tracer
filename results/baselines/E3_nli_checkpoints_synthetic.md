# E3: NLI checkpoints on the synthetic evaluation set

From the optional Colab step (rt_baselines `experiments/run_experiments.py nli`), 30 Nov 2026. Synthetic chains with controlled edits, not the team data: these scores overstate real-chain performance (see docs/baselines.md).

| Checkpoint @ threshold | context | parent_contradiction | parent_addition | root_contradiction | root_addition | macro-F1 [95% CI] | omitted F1 |
|---|---|---|---|---|---|---|---|
| nli-deberta-v3-base @0.5 | both | 0.59 | 0.25 | 0.68 | 0.52 | 0.51 [0.46, 0.56] | 0.26 |
| nli-deberta-v3-base @0.5 | parent | 0.59 | 0.25 | 0.34 | 0.48 | 0.42 [0.35, 0.47] | 0.16 |
| nli-deberta-v3-base @0.5 | root | 0.44 | 0.24 | 0.68 | 0.52 | 0.47 [0.43, 0.51] | 0.36 |
| nli-deberta-v3-base @dev-tuned | both | 0.51 | 0.40 | 0.77 | 0.52 | 0.55 [0.50, 0.61] | 0.51 |
| nli-deberta-v3-base @dev-tuned | parent | 0.51 | 0.40 | 0.44 | 0.47 | 0.45 [0.40, 0.53] | 0.52 |
| nli-deberta-v3-base @dev-tuned | root | 0.42 | 0.36 | 0.77 | 0.52 | 0.52 [0.47, 0.56] | 0.50 |
| DeBERTa-v3-base-mnli-fever-anli @0.5 | both | 0.94 | 0.74 | 0.97 | 0.85 | 0.88 [0.82, 0.93] | 0.46 |
| DeBERTa-v3-base-mnli-fever-anli @0.5 | parent | 0.94 | 0.74 | 0.54 | 0.54 | 0.69 [0.63, 0.74] | 0.39 |
| DeBERTa-v3-base-mnli-fever-anli @0.5 | root | 0.55 | 0.50 | 0.97 | 0.85 | 0.72 [0.67, 0.76] | 0.50 |
| DeBERTa-v3-base-mnli-fever-anli @dev-tuned | both | 0.85 | 0.88 | 0.96 | 0.85 | 0.89 [0.82, 0.94] | 0.47 |
| DeBERTa-v3-base-mnli-fever-anli @dev-tuned | parent | 0.85 | 0.88 | 0.55 | 0.49 | 0.69 [0.63, 0.75] | 0.42 |
| DeBERTa-v3-base-mnli-fever-anli @dev-tuned | root | 0.49 | 0.52 | 0.96 | 0.85 | 0.70 [0.65, 0.76] | 0.50 |
| DeBERTa-v3-large-mnli-fever-anli-ling-wanli @0.5 | both | 0.97 | 0.88 | 0.89 | 0.91 | 0.91 [0.87, 0.97] | 0.52 |
| DeBERTa-v3-large-mnli-fever-anli-ling-wanli @0.5 | parent | 0.97 | 0.88 | 0.56 | 0.53 | 0.73 [0.69, 0.78] | 0.44 |
| DeBERTa-v3-large-mnli-fever-anli-ling-wanli @0.5 | root | 0.52 | 0.49 | 0.89 | 0.91 | 0.70 [0.65, 0.77] | 0.56 |
| DeBERTa-v3-large-mnli-fever-anli-ling-wanli @dev-tuned | both | 0.94 | 0.89 | 0.86 | 0.91 | 0.90 [0.84, 0.97] | 0.54 |
| DeBERTa-v3-large-mnli-fever-anli-ling-wanli @dev-tuned | parent | 0.94 | 0.89 | 0.53 | 0.54 | 0.73 [0.68, 0.78] | 0.53 |
| DeBERTa-v3-large-mnli-fever-anli-ling-wanli @dev-tuned | root | 0.49 | 0.50 | 0.86 | 0.91 | 0.69 [0.63, 0.76] | 0.54 |
