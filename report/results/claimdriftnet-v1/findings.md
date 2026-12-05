# What the completed run tells us

Training is complete. ClaimDriftNet did not beat the strongest existing baseline on this fixed test set.

| Model, using both references | Test F1 |
|---|---:|
| AlignScore-base | 0.336 |
| Existing fine-tuned whole-message DeBERTa | 0.324 |
| Unchanged whole-message NLI | 0.324 |
| Claim detector without extra factual checks | 0.294 |
| Full ClaimDriftNet | 0.267 |

These are the same four warnings: contradiction and added information against the previous message and original. They are not the old six-warning scores. Existing whole-message trained baselines originally learned six warnings; the new detector learns four. Trained-model scores average three seeds.

## What was done

1. Kept the existing 250 training / 100 development / 150 test messages and their annotations.
2. Extracted 2,512 source-traced claims from all 548 distinct original/hop texts. Checked five training stories in detail and recorded remaining limits. All detector inputs fit within 512 tokens.
3. Trained previous-only, original-only, both, and both-with-checks versions, each with three seeds. Every encoder changed and every saved model reproduced its development scores exactly after reloading.
4. Fixed thresholds using development messages, then completed all 15 test jobs, including three unchanged NLI controls using the same claims.
5. Saved separate required-original-fact coverage for all 500 hops. All 103 tests passed; four optional tests were skipped.

## Does combining the messages help?

On later hops, using both gave a small average gain against the previous-message model (+0.004 F1) and original-message model (+0.038). Both uncertainty ranges include zero. This does not establish a reliable improvement. This comparison uses models without extra factual checks so reference access is the only changed component.

Adding the factual checks lowered the observed overall score by 0.027. Its uncertainty range also includes zero. We should report this result rather than change settings after seeing the test scores.

## What still needs better data?

The existing answers label whole messages, not individual claims. The model learns through the highest-scoring claim in each message; its highlighted claims are not verified explanations.

The coverage system marked only 219 of 237 selected original facts as preserved when given the original itself. Check those 18 cases before treating coverage as a dependable omission measure. This is a diagnostic, not 92.4% omission accuracy. There are no task-specific verified required-fact/omission answers yet.

Only seven messages received targeted annotation corrections, and the test passages were inspected in earlier work. We should check claim-level answers and required facts, and add independent source stories, before making stronger claims about this architecture.

## Where the files are

- `data/claims/`: extracted claims, source positions, pilot findings, required facts and matched train/development/test inputs.
- `src/rumor_tracer/models/claimdriftnet.py`: the trained encoder and two output layers.
- `src/rumor_tracer/models/claim_experiment.py`: training, development-only choices and test scoring.
- `src/rumor_tracer/eval/coverage.py`: the separate required-fact check.
- `runs/claimdriftnet-v1/`: all 12 checkpoints, thresholds, predictions and training logs.
- `report/results/claimdriftnet-v1/`: compact scores, settings and comparisons.
- `scripts/run_claimdriftnet.ps1`: commands to run individual stages; see `docs/claimdriftnet.md`.

The existing web app still displays its baseline outputs; these new offline model outputs are not wired into it.
