# models — baselines and trained models

**In:** aligned pairs + labels + `configs/models/*.yaml` · **Out:** `runs/<run-name>/`
**Owner:** Modelling lead

| Model | File (to add) | Config |
|---|---|---|
| SBERT threshold, TF-IDF+LR, AlignScore, zero-shot NLI | `baselines.py` | `baselines.yaml` |
| Fine-tuned DeBERTa-v3 | `deberta.py` | `deberta_ft.yaml` |
| ClaimDriftNet | `claimdriftnet.py` | `claimdriftnet.yaml` |

Every model runs under three contexts: `parent`, `root`, `both`. Train on silver train + augmentation; never on dev/test.
