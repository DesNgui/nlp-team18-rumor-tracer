# models — baselines and trained models

**In:** `data/sheet/` (import-sheet) for the baselines; aligned pairs + labels + `configs/models/*.yaml` for the trained models · **Out:** `runs/<run-name>/`
**Owner:** Modelling lead

| Model | File (to add) | Config |
|---|---|---|
| SBERT cosine, SBERT + LR, TF-IDF + LR, AlignScore, zero-shot NLI | `baselines.py` (built; models in `src/rt_baselines/`) | command-line options, see [docs/baselines.md](../../../docs/baselines.md) |
| Fine-tuned DeBERTa-v3 | `deberta.py` | `deberta_ft.yaml` |
| ClaimDriftNet | `claimdriftnet.py` | `claimdriftnet.yaml` |

Every model runs under three contexts: `parent`, `root`, `both`. Train on silver train + augmentation; never on dev/test.

Baselines are built: `rumor_tracer train` (learned baselines, on synthetic GOV.UK chains that are not in the sheet), `rumor_tracer score --run <name>` (every hop, 3 contexts). Sentences stand in for claims and a message's score is its highest sentence score, matching the sheet's whole-message flags. `deberta.py` and `claimdriftnet.py` are still to add.
