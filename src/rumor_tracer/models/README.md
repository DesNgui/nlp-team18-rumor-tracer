# models — baselines and trained models

**In:** `data/sheet/` (import-sheet) for the baselines; aligned pairs + labels + `configs/models/*.yaml` for the trained models · **Out:** `runs/<run-name>/`
**Owner:** Modelling lead

| Model | File | Config |
|---|---|---|
| SBERT cosine, SBERT + LR, TF-IDF + LR, AlignScore, zero-shot NLI | `baselines.py` (built; models in `src/rt_baselines/`) | command-line options, see [docs/baselines.md](../../../docs/baselines.md) |
| Fine-tuned DeBERTa-v3 (whole-message baseline, built) | `deberta.py`, `fixed_split.py` | `fixed_split_baselines.yaml` |
| ClaimDriftNet | `claimdriftnet.py`, `claim_experiment.py` | `claimdriftnet_v1.yaml` |

Context controls use `parent`, `root`, `both`. The fixed-split experiments train on the actual 250 message labels, never on dev/test. There is no silver-label augmentation in this run.

Historical baselines: `rumor_tracer train` (synthetic sentence labels), `rumor_tracer score --run <name>` (whole-sheet scoring). Sentences stand in for claims and a message's score is its highest sentence score.

Fixed split: `python -m rumor_tracer.models.fixed_split fit/test --run fixed-split-v1`. `message_baselines.py` trains TF-IDF/SBERT classifiers on actual whole-message labels; `deberta.py` fine-tunes the full encoder with six message outputs. Thresholds come only from dev; test is blocked until all fits finish. See `docs/running_fixed_baselines.md`.

ClaimDriftNet uses frozen Qwen extraction and SBERT candidate retrieval, then updates a DeBERTa encoder and two two-output layers. Message labels supervise the maximum score over claims; a positive message is not copied onto every claim. Coverage of required original facts is reported separately with frozen NLI. See [the guide](../../../docs/claimdriftnet.md).
