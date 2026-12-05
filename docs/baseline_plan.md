# Baselines after the fixed split

## Current status (4 December 2026)

The fixed-split implementation is now available in `src/rumor_tracer/models/fixed_split.py`, with executed artifacts under `runs/fixed-split-v1/`. See [the run guide](running_fixed_baselines.md).
The archived local TF-IDF diagnostic scored all 500 messages before correction, not the new final-test subset.
Published group results in `docs/baselines.md` are historical 400-message results, not new-split results.

Git commit `2044157` is authored by Chong Zhi Kai and adds the baseline implementation.
It implements TF-IDF + logistic regression, frozen MiniLM cosine, MiniLM + logistic regression, frozen DeBERTa NLI, and AlignScore.

## How the existing work was done

1. Construct deliberately altered synthetic sentences from separate GOV.UK passages: change numbers/dates, add statements, remove facts and sometimes restore an earlier fact.
2. Exclude source passages matching the collected sheet by text or URL.
3. Train the two logistic-regression classifiers on the synthetic sentence labels. MiniLM itself stays frozen. Cosine only needs thresholds.
4. Run already-trained DeBERTa NLI and AlignScore without new weight training.
5. Treat sentences as claims. Score each sentence against the previous and/or original text. A message takes its highest sentence warning score.
6. On the real labelled messages, choose warning thresholds with five passage groups, judging each group using thresholds selected from the other four.
7. Report per-flag AUROC and F1, averages, and intervals that resample complete original passages.

That protocol has no fixed final-test reservation within the real sheet. The code is available; historical raw predictions and weights were not committed with the reported 400-message table.

## Implemented protocol

1. The new runner validates `data/splits/` against dataset fingerprints and exact passage membership. Old exploratory commands remain separate.
2. Start with frozen DeBERTa NLI base, AlignScore and MiniLM cosine. These models do not need to learn new weights from the 250 learning messages. Use only the 100 settings messages to select warning thresholds.
3. Train explicit TF-IDF and MiniLM whole-message classifier variants on the actual 250 learning messages, and fully fine-tune DeBERTa on those same six message labels. Do not copy a message label to every sentence. All use the same 100 settings messages. The old synthetic sentence classifiers remain available separately.
4. Once model settings are fixed, evaluate every model on the same 150 reserved messages. Thresholds must be loaded from the settings run, never reselected using final-test labels.
5. Report each of six flags separately. MiniLM cosine cannot detect contradictions: compare its four supported flags separately, rather than averaging different flag sets as if equivalent.
6. For the architecture's original-versus-previous question, compare later hops separately (120 reserved messages); original and previous are identical at hop 1. Show parent-only, original-only and both on identical examples.
7. Include flag-every-message, length-change and hop-position checks, particularly the hop-4 concentration of omission labels. Save dataset fingerprints, model settings, thresholds, predictions and scores.

## How the 250 learning messages fit

They are reserved for models trained on this collected dataset, including future ClaimDriftNet and fine-tuned DeBERTa once suitable claim labels exist.
The present sheet labels entire messages; the existing learned baseline interface expects labels for individual sentences/claims. Do not stamp a whole-message positive onto every sentence: a message may have only one incorrect sentence.
The new `tfidf_message_lr`, `sbert_message_lr` and `deberta_ft` implement the message-level path. They are named and documented separately from the historical sentence-level implementations.

Data-folder cleanup itself did not train models. Subsequent fixed-split training and evaluation are recorded separately in `runs/fixed-split-v1/`. The ClaimDriftNet implementation and its separate run procedure are now described in [the guide](claimdriftnet.md).
The reserved passages were inspected/scored earlier in this project, so they are not newly collected unseen examples.

## Completed fixed-split run

`fixed-split-v1` completed 36 model/context/seed jobs plus three diagnostic checks. See [the result table](../report/results/fixed-split-v1/results.md).
On both-reference inputs, AlignScore-base has six-flag F1 0.456; unchanged DeBERTa NLI base 0.414; TF-IDF message classifier 0.413; fine-tuned DeBERTa 0.392 +/- 0.012; SBERT message classifier 0.335.
Cosine is reported on its four supported flags only (F1 0.406).
The dev-calibrated hop-4 indicator reaches six-flag F1 0.468. This is a position-based diagnostic, not a language model, and demonstrates a strong shortcut in the present labels/data.
Fine-tuning has not demonstrated a both-reference improvement in this baseline experiment. No test-based settings changes were made after seeing these scores. ClaimDriftNet uses the same reservation and distinguishes message supervision from claim explanations; its comparison uses contradiction/addition flags only.
