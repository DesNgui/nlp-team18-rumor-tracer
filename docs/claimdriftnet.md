# ClaimDriftNet version 1

Training and evaluation are complete: 12 trained runs plus three frozen NLI controls. Full ClaimDriftNet scored four-warning F1 **0.267**, below AlignScore-base **0.336** on the same 150 messages. The current experiment does not establish a reliable benefit from combining both references. Read the [plain-language findings](../report/results/claimdriftnet-v1/findings.md) and [full score table](../report/results/claimdriftnet-v1/results.md).

## Input and output

Input is one current message plus its previous message and original. The split remains 250 learning / 100 settings / 150 reserved test messages.
Qwen extracts factual claims without correcting the source. SBERT retrieves three candidate facts from each reference. A missing supporting fact remains possible: retrieval similarity never means factual support.

The trained detector outputs contradiction/addition scores against previous and original. Each message takes its highest claim score for each of the four flags. A separate frozen NLI check reports required-original-fact coverage.

The detector updates DeBERTa and two two-output layers. Qwen and SBERT stay frozen. There is no model ensemble. Claim scores are learned through message labels, not directly verified claim answers.

| Step | Input | Output | Learns from our 250 messages? |
|---|---|---|---|
| Extract | Each original and hop text | Factual source quotes and source positions | No; Qwen stays frozen |
| Find candidates | A current claim and previous/original claims | Three related facts from each reference | No; SBERT stays frozen |
| Detect | Current claim, reference candidates, optional text checks | Contradiction/addition scores against previous and original | Yes; DeBERTa and its two output layers are updated |
| Combine | All current-claim scores | Four whole-message warning scores | Uses the highest claim score per warning |
| Check required facts | Required original facts and current message | Facts classified preserved/contradicted/not supported; coverage fraction | No; separate frozen NLI check |

We are training a detector of changed/unsupported information, not a model that generates retellings. Training uses existing whole-message answers. The claim scores help locate a possible reason, but cannot be treated as verified claim-level answers without further labelling.

## Preparation

1. Run `python -m rumor_tracer extract --stage pilot` using `.venv-baselines` and `PYTHONPATH=src`.
2. Compare the five learning stories (001, 011, 021, 033, 041) and all their extracted facts against their source messages. Save the actual findings in `data/claims/pilot_check.json`. Zero invented facts, changed critical quantities/conditions/uncertainty, or missing required original facts are required to pass. Existing message annotations and statuses stay unchanged.
3. Freeze the prompt and extractor revision. Run `python -m rumor_tracer extract --stage all`. No full run is allowed without a passed pilot for that prompt.
4. Run `python -m rumor_tracer align`. Aligned exports keep the original split and message answers. Expected answers never enter extraction or retrieval.

The selected Qwen model runs locally with frozen NF4 weights to fit the RTX 3070. Large official weight files can be downloaded with `scripts/download_qwen_ranges.py`; assembled files must match the official SHA256. No replacement model or sentence fallback is silently used. The source-quote prompt is `extract_claims_v5.txt`. Up to two source-only retries are permitted for invalid output; all attempts are kept locally. Conditional clauses are grouped when splitting would detach their qualification. A few clauses may remain combined or depend on surrounding source context.

The checked training pilot contains 55 texts and 274 claims. The actual findings, corrections and minor remaining extraction incompleteness are recorded in `data/claims/pilot_check.json`. This was assistant inspection, not independent human annotation. The existing source annotations/statuses were not altered.
Subsequent source-format bugs required handling damaged quote punctuation, whitespace beside punctuation, and hard-wrapped lines. These changes and their triggering splits are recorded in the pilot check. All 55 checked claim outputs remained identical, and no detector scores or expected drift labels were used for those formatting fixes.

Full preparation produced 2,512 distinct claims from 548 distinct texts (50 originals plus 500 hops, with two repeated training texts). Aligned claim instances are 1,179 for training, 443 for development and 653 for testing. Every detector input fits within 512 tokens, including both-reference inputs. These are derived inputs, not newly labelled claim answers.

## Training and evaluation

Install `requirements-claimdriftnet.txt` into `.venv-baselines` using the existing CUDA PyTorch installation. The PowerShell launcher runs stages in order and stops on a failure:

```powershell
./scripts/run_claimdriftnet.ps1 -Stage all
```

This requires the checked pilot first. Completed extraction texts and fit/test jobs are reused; a failed unfinished training job restarts from its declared seed. `-Stage prepare`, `fit`, `test`, `coverage`, or `export` runs a single stage. The default run name is `claimdriftnet-v1`.

```powershell
$env:PYTHONPATH = 'src'
.\.venv-baselines\Scripts\python.exe -m rumor_tracer.models.claim_experiment fit
.\.venv-baselines\Scripts\python.exe -m rumor_tracer.models.claim_experiment test
.\.venv-baselines\Scripts\python.exe -m rumor_tracer.eval.coverage
```

`configs/models/claimdriftnet_v1.yaml` declares the run. Four variants are trained with seeds 13/42/87: previous-only, original-only, both, and both plus number/date/negation/certainty checks. Training uses four epochs, learning rate 0.00002, effective batch 16 messages and dev-loss checkpoint selection. Claim chunks are a memory-management choice; no claims are intentionally dropped.

Four independent message flags are trained using the actual message labels. For each flag only the maximum claim logit enters the message loss. A positive message does not mark every extracted fact positive.
Thresholds come only from the 100 settings messages. All model fits and matched-claim frozen-NLI settings must finish before any reserved-test scores are produced. Checkpoints, thresholds and predictions are saved under `runs/claimdriftnet-v1/`.

Comparison is on contradiction/addition only (four flags), not the earlier addition/omission common-four table. Existing baseline predictions are re-scored on exactly these flags using their original dev thresholds. Their original six-output training objective remains a documented difference.
Matched-claim unchanged NLI is included to separate the effect of claim processing from fine-tuning. Parent-only/original-only/both comparisons use identical later-hop examples and the relevant task flags. Report by hop and without hop 4, since position is strongly correlated with the present labels.
Use `claims_both` versus `claims_parent`/`claims_root` to isolate adding the second reference: all three lack explicit checks. Comparing `claimdriftnet` with a single-reference variant changes two things at once. The feature comparison instead uses `claimdriftnet` versus `claims_both`, averaging the same four flags on the same 150 messages, with passage-paired intervals over the three seeds.

## Required facts and coverage

The fixed task is: preserve the original's main findings, including important quantities, directions, conditions and uncertainty.
Required facts are selected from the original alone using a fixed policy; the selection is checked on the learning pilot. Qwen assists the policy selection but receives no retelling or expected drift label.
The explicit rules retain the first finding/context, quantified findings and their scope, and conditional/uncertain findings. Qwen supplements these with important nonnumeric findings using `required_claims_v2.txt`. This inclusive task policy can retain broad background facts; it is not a gold omission annotation.
Frozen NLI compares each required fact with the current message and reports preserved, contradicted or not supported. Coverage is the fraction classified as preserved.
An original-versus-its-own-facts positive control is also saved in `coverage_identity_checks.json`, to reveal cases where the frozen verifier fails even on source quotes. This check does not measure real omission accuracy or choose new thresholds.
Not supported is not proof that a fact disappeared, and a contradicted fact is also not preserved. Coverage loss is therefore not a pure omission rate. No gold omission/coverage accuracy is claimed without task-specific expected answers.

## Limits

The existing dataset received seven targeted message corrections, not comprehensive re-annotation. A successful extraction pilot does not certify every later extraction or claim explanation. Test passages were previously inspected during exploratory work; the present reservation is not a newly collected unseen dataset.
The web app's old baseline display is not automatically wired to these new claim outputs.
