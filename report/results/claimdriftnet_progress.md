# ClaimDriftNet experiment history

All test scores use the same 150 retellings from 15 stories and average the same four contradiction/addition F1 scores. Training used 250 messages and development used 100. Each new round chose one model by development F1 before test scoring.

| Version | Development F1 | Test F1 |
|---|---:|---:|
| V1 full DeBERTa model | — | 0.2668 |
| Baseline AlignScore, both references | 0.4235 | 0.3357 |
| V2 Qwen claims + AlignScore | 0.4084 | 0.3514 |
| V2 separate classifiers | 0.3916 | 0.3469 |
| V2 both references | 0.4254 | 0.3282 |
| V3 compare the same claim | 0.4255 | 0.3391 |
| V4 text_trees | 0.4372 | 0.3802 |
| V5 shared_trees | 0.4904 | 0.2181 |
| V6 equal-weight ensemble | 0.4719 | 0.3834 |

The best archived individual baseline was deberta_ft using parent context, seed 13, at 0.3823. V1 is a three-seed average. V4 and V5 each use a fixed random seed of 18. V6 averages five families using development ranks and uses the median warning threshold across ten fits, each leaving out one development story.

V6 minus the best individual baseline was +0.0011 F1. The paired 95% interval from 2,000 story resamples is [-0.1070, +0.1085]. The same test stories were examined in earlier versions, so the record is descriptive and needs confirmation on independent stories.

## What changed

V4 kept the v3 claim comparisons and added text overlap, length, digit strings and capitalized words. It compared logistic regression with randomized decision trees, with and without earlier local claim scores. The development winner used trees and current text. Capitalized words are an approximate name signal.

V5 added a frozen DeBERTa verifier. It checks each extracted claim and the whole retelling against the previous and original messages. Each classifier receives both references in order, with the judged reference first. Shared classifiers pool training examples across the two reference roles. They still use separate development thresholds per warning. Neither model receives hop number as an input.

V6 combines V4, fine-tuned whole-message DeBERTa (three seeds, separate and joint reference inputs), AlignScore on sentences, AlignScore on Qwen claims and whole-reference NLI. Development ranks put the five score families on the same scale. Each receives equal weight. The development score is descriptive because those same stories calibrate the ranks and cutoffs.

Fine-grained factuality research motivated checking smaller units. Work on complementary factuality signals motivated trying a second verifier. These experiments used the existing claim cache, two entailment-based verifiers and text comparisons. [Goyal and Durrett](https://aclanthology.org/2020.findings-emnlp.322/) · [Fabbri et al.](https://aclanthology.org/2022.naacl-main.187/)

## Development candidates

| Round | Candidate | Development F1 |
|---|---|---:|
| v4 | text_logistic | 0.4333 |
| v4 | text_trees | 0.4372 |
| v4 | history_logistic | 0.4108 |
| v4 | history_trees | 0.4028 |
| v5 | shared_trees | 0.4904 |
| v5 | shared_linear | 0.4600 |
| v5 | separate_trees | 0.4857 |
| v5 | separate_linear | 0.4659 |

Run the fit and test stages of rumor_tracer.models.claimdriftnet_v4 or the corresponding v5 and v6 modules with the baseline virtual environment and PYTHONPATH=src. The completed trained classifiers are in the local runs folders. Per-warning counts and frozen model fingerprints are in each report folder.
