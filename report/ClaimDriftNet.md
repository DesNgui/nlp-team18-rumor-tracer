# ClaimDriftNet: detecting drift across retellings

Team 18 · SUTD Natural Language Processing · Fixed-split research report · 5 December 2026

## 1. The question and the dataset

Can we tell when a retelling changes a fact, and whether the change first appeared at this hop or was carried forward? Consider an original that says “10 clinics.” If the previous retelling says “20 clinics” and the current message repeats it, the current message contradicts the original while faithfully repeating its predecessor. A useful detector should identify both relationships.

**Main finding.** The seven-family average had the best observed four-warning F1 on the historical test, 0.3965. At a budget of 30 reviews it located 24 of the 64 messages labelled with drift. V6 located 20 at the same budget. The apparent advantage depends on the review rule and development stories. A controlled comparison of attention models found no reliable benefit from giving each detector both references.

| Dataset unit | Training | Development | Historical test |
|---|---:|---:|---:|
| Original passages | 25 | 10 | 15 |
| Five-hop chains | 50 | 20 | 30 |
| Retellings | 250 | 100 | 150 |

The dataset contains 50 government-source passages, each with two five-hop retelling chains. The passage split keeps its original, both chains and all descendants together. Five source groups each contribute five training, two development and three test passages. At hop 1 the previous message and the original coincide. Hops 2–5 provide 120 test cases where the two references can differ.

Each message has six binary labels for contradiction, unsupported addition and omission against the two references. Our primary score averages F1 across the four contradiction/addition warnings. F1 rewards identifying genuine cases while limiting false alarms. A message can contribute several warnings. The separate queue evaluation counts each message once if any of those four answers is positive.

**Annotation quality.** Thirteen individual flags were corrected across seven messages before this training series. We preserved original backups, corrections and review statuses. The dataset has message-level supervision. Independent claim-level agreement has yet to be measured. One development story has a known version issue, examined on page 4.

## 2. How the detector works

![ClaimDriftNet V7 seven-family architecture](figures/claimdriftnet-architecture.png)

**Input and extraction.** Each example contains the original passage, previous retelling and current retelling. Frozen Qwen3-4B-Instruct-2507 extracted text-grounded claims. The cache contains 2,512 distinct claims from 548 distinct texts across 50 originals and 500 hops. Two training retellings repeat other texts. Five training stories formed the detailed extraction pilot. Later models reuse the cached claims.

**From claims to warnings.** V1 retrieved up to three candidate reference claims with SBERT and fine-tuned a DeBERTa detector on message labels. V2 instead checked each extracted claim against each full reference with AlignScore. V3 kept scores for the same claim together across both references. V4 added word overlap, quantities, approximate name changes and length. V5 tested a second verifier and shared classifiers. V6 combined five model families. V7 added a histogram classifier and a model that learns how much weight to give each claim. The best observed V7 variant gives all seven families equal weight after converting each warning score to a rank against development examples.

**Outputs.** Four cutoffs give yes/no warnings. A reviewer can instead take a fixed number of high-scoring messages. A separate V1 coverage module checks whether selected original facts survive. When given the original itself, the verifier marked 219 of 237 required facts as preserved. This is a diagnostic for the coverage module. Measuring omission accuracy requires verified required-fact and survival answers.

The histogram, learned pooling and ensemble tests adapt ideas from [SummaC](https://aclanthology.org/2022.tacl-1.10/), [attention-based multiple-instance learning](https://proceedings.mlr.press/v80/ilse18a.html), [AlignScore](https://aclanthology.org/2023.acl-long.634/) and [stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1). The diagram describes the evaluated offline detector. The existing web app displays its historical baseline outputs.

## 3. What the model experiments established

| Detector on the same 150 test messages | Four-warning macro F1 |
|---|---:|
| Frozen whole-message NLI / fine-tuned both-reference DeBERTa (mean) | 0.324 / 0.324 |
| AlignScore-base, sentence inputs, both references | 0.336 |
| Best individual archived DeBERTa baseline, parent only, seed 13 | 0.3823 |
| V1, fine-tuned DeBERTa on extracted claims, three-seed mean | 0.2668 |
| V2, Qwen claims + AlignScore / trained two-reference classifier | 0.3514 / 0.3282 |
| V3, same-claim comparison | 0.3391 |
| V4, trees using text and claim scores | 0.3802 |
| V5, shared classifier with a second verifier | 0.2181 |
| V6, five-family equal-weight average | 0.3834 |
| V7, seven-family average / median / learned combiner | **0.3965** / 0.3425 / 0.3040 |

The group’s separate final-results branch reported 0.532 for its frozen ensemble over 500 hops with six warnings and cross-validated thresholds. Earlier exploratory work also used a 400-message sheet. Those protocols answer different questions from the fixed four-warning comparison. We independently rescored the team ensemble’s frozen scores on our tasks. We matched all three texts after whitespace normalization, selected four thresholds on the 96 matching development messages and scored all 150 matching test messages. This gave **0.2663**. This comparator has four fewer calibration examples. The earlier fixed-split six-warning AlignScore-base result was 0.456.

**Development did not reliably select the best historical test model.** V5 scored 0.4904 during its development protocol, then missed 28 of 30 additions against the original on test. In V7, holding out each development story during calibration selected the learned combiner, which scored 0.3040 on test. The equal-weight average was best only after comparing the historical test results. Its 0.0130 advantage over V6 had a paired 95% story-resampling interval of −0.0700 to +0.1142.

**Does the second reference help?** On the 120 later test hops, matched attention models scored 0.338 with both references and 0.356 with the judged reference alone. The difference was −0.018, with a paired interval of −0.078 to +0.058. In five rotations on training stories, each model trained on 15 stories, calibrated on five and predicted five. The two attention variants both scored about 0.276. V7’s ensemble gain therefore gives limited evidence for the specific two-reference hypothesis. Excluding hop 4, the V7 average still scored 0.4071 versus V6’s 0.3524.

## 4. Detection at a fixed review workload

A reviewer reads messages, so the practical unit is a retelling. On the 150 test messages, 64 had at least one labelled contradiction or addition. At each model’s own four cutoffs, V6 sent 66 for review, caught 45 and missed 19. V7 sent 54, caught 39 and missed 25. Fewer alerts accounted for some of V7’s apparent precision advantage.

**Matched workload test.** We ranked each message by its highest warning rank and broke ties by message ID. A 20% budget means 20 of 100 development messages or 30 of 150 test messages. Development ranks were calculated with the scored story excluded from the calibration pool. We also checked budgets of 10% and 30%, and an alternative priority equal to the average of the two strongest warnings.

| Historical review policy | Slots | V6 caught | V7 caught |
|---|---:|---:|---:|
| Highest warning, 10% | 15 | 10 | 10 |
| Highest warning, 20% | 30 | 20 | **24** |
| Highest warning, 30% | 45 | 30 | 33 |
| Average of two strongest warnings, 20% | 30 | 22 | 22 |

At 30 reviews, the highest-warning V7 queue contained six clean messages and missed 40 of the 64 drifted messages. Its review precision was 80% and its recall was 37.5%. On development both methods caught 13 at the primary budget. Resampling entire test stories and rebuilding both queues 2,000 times gave a 95% interval of 0 to 6 additional detections for V7. The result supports a possible review-prioritization benefit at this workload. It gives limited evidence for broad reliability.

**Attribution and data sensitivity.** V7 correctly marked 18 of 42 later-hop instances where a warning applied only against the original. V6 marked 11. Incorrect original-only warnings also doubled, from 14 to 28. The team documented four recollected B_049 development retellings with unresolved labels. Holding the component models fixed and excluding the entire story during final rank and threshold calibration gave V6 **0.3908** and V7 **0.3911**. That near tie makes the development-set sensitivity material.

**Where the evidence breaks down.** In a targeted training review, an added phrase could be identified in 19 of 20 previous-message addition cases, and Qwen retained all 19. Six further training examples document quotes from the current message and both references, including three faithfully retained details. For example, “Alongside improved economic growth” became “Driven by stronger overall economic performance,” and the next hop retained the causal interpretation. Exact wording survived extraction, but deciding whether a stronger inference is an addition or contradiction requires an agreed rubric. These are working interpretations from one review. Human double annotation and validation on fresh stories remain outstanding.

**Conclusion.** Use V7’s strongest-warning ranking when the deliverable is a limited review queue, with the workload stated. Present V6 alongside it for threshold-based detection. Report the four warnings, the number of actual messages caught and the attribution errors separately. All experiments reused previously examined stories, so the measured differences describe this dataset.
