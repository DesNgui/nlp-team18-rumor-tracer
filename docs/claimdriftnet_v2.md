# ClaimDriftNet v2

The completed experiment tests whether the saved Qwen claims and learning how to combine AlignScore evidence improve the four contradiction/addition warnings.

| Version | Input | What learns |
|---|---|---|
| Existing AlignScore | Retelling sentences and full previous/original messages | Development decision thresholds |
| AlignScore with Qwen claims | Saved extracted claims and full previous/original messages | Development decision thresholds |
| Separate-reference detector | Highest and average contradiction/addition scores for the reference being judged | Four logistic regression classifiers |
| Two-reference detector | The same scores from both references | Four logistic regression classifiers |

Each trained classifier uses C=1, the lbfgs solver and at most 1,000 iterations. Features are probabilities without scaling or class weighting. Coefficients are stored as plain JSON and reproduced exactly on reload. Qwen and AlignScore weights stay frozen. Both trained versions learn from all 250 training messages, with thresholds set from the same 100 development messages. There is one deterministic fit per classifier.

The existing passage split groups every story with both its chains and all hops. The evaluation covers four warnings. Omissions continue through the separate v1 required-fact coverage procedure.

## Run and inspect

Use the existing .venv-baselines environment and requirements-claimdriftnet.txt.

```powershell
./scripts/run_claimdriftnet_v2.ps1 -Stage fit
./scripts/run_claimdriftnet_v2.ps1 -Stage test
./scripts/run_claimdriftnet_v2.ps1 -Stage report
```

Training, evidence scoring, evaluation and locking are implemented in src/rumor_tracer/models/align_claims_v2.py. The completed run has opened test and prevents further fitting into that folder. Test can resume after an interruption, provided the frozen code, data, classifier coefficients and thresholds match.

Every feature compares a current claim with the full reference using the repo's existing AlignScore scoring method. v2 bypasses v1's top-three claim retrieval. The highest and mean warning scores become eight features, four per reference. The separate-reference classifier sees four features and the two-reference classifier sees eight.

Outputs are under runs/claimdriftnet-v2. evidence_train/dev/test.jsonl retain every scored claim and highlight the strongest evidence per warning. The eight version/split prediction files contain the actual message predictions. fitted.json contains the eight trained classifiers and all thresholds. lock.json contains the hashes frozen after development.

The shareable [results](../report/results/claimdriftnet-v2/results.md) include the development/test table, each warning's caught/missed cases and false alarms, and comparisons resampling whole stories 2,000 times. Report JSON and copies of the small trained models are beside it.

## Completed outcome

AlignScore with Qwen claims scored 0.351 F1 against existing AlignScore's 0.336. The separate-reference trained detector scored 0.347 and the two-reference detector scored 0.328. The claim version improved the observed score by 0.016, with a 95% interval from -0.079 to +0.117. The data does not establish a reliable gain from combining the two references.

All 105 tests passed with four optional tests skipped. Saved parameters reproduced all development and test probabilities exactly. The existing baseline's four thresholds were reproduced exactly, and dataset/claim/source hashes matched the frozen run after completion.

These scores use the existing, previously examined test stories. Claim highlights have no independently checked claim answers. They show where AlignScore found the strongest warning, while the trained message decision also uses average evidence. At hop 1 the references are identical, but independently trained output classifiers can still produce different warnings.
