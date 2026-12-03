# Rumor Tracer

**Same topic, different facts: detecting claim drift in telephone-game chains.**
50.040 Natural Language Processing · SUTD · Team 18

> **Research question.** When a message is retold hop by hop, does comparing each claim against **both** its parent message and the original detect contradictions and added details better than using either one alone?

A government press release (the *original*) is retold five times in a row. Each retelling is a *hop*, made by a chatbot from the hop before it (its *parent*), so facts can drift while the topic stays the same. The team flagged every hop by hand. We then test which models detect the drift, and whether seeing both references helps.

## Status (4 Dec 2026)

| Part | State | Where |
|---|---|---|
| Data: 50 passages × 2 chains × 5 hops = 500 hops, all flagged | done (B_049 h2–h5 flags to re-check, see below) | `data/sheet/` |
| Web app: evolution graph, hop inspector, fact tracker, drift charts | done | `webapp/` |
| Baselines (TF-IDF + LR, SBERT, DeBERTa NLI, AlignScore) and evaluation | done | `src/rt_baselines/`, `results/baselines/` |
| ClaimDriftNet v1 (zero-shot fusion of 3 verifiers, both references) | built from the architecture notes; Ko Ko to confirm | `src/rt_baselines/claimdriftnet.py`, `results/claimdriftnet/` |
| Report (ACL, max 6 pages, due 6 Dec) | in progress | `report/` |

## Key results (500 hops)

| Model, both references | Mean AUROC [95% CI] | Macro-F1 |
|---|---|---|
| ClaimDriftNet v1 | 0.795 [0.763, 0.827] | 0.532 |
| AlignScore-large | 0.781 [0.755, 0.808] | 0.511 |
| DeBERTa-v3 NLI (base) | 0.777 [0.741, 0.810] | 0.518 |
| DeBERTa-v3 NLI (large) | 0.760 [0.721, 0.799] | 0.513 |
| SBERT cosine (4 flags) | 0.708 [0.667, 0.748] | 0.307 |
| TF-IDF + LR | 0.661 [0.627, 0.696] | 0.403 |
| SBERT + LR | 0.630 [0.591, 0.669] | 0.411 |
| Flag every message | 0.500 | 0.356 |

- **Fact-checking models find drift best,** and the top three baselines are tied with each other.
- **None of the baselines gains from seeing both references** when each flag is judged against its matching reference.
- **ClaimDriftNet v1 scores highest but is tied with AlignScore** (+0.015 AUROC [−0.005, 0.034]). Its edge comes from averaging three verifiers. Its root head can use both references, and gains nothing measurable from the parent (+0.004 AUROC [−0.006, 0.014]), so the hypothesis is not supported.
- Details: [results/baselines/](results/baselines/README.md), [results/claimdriftnet/](results/claimdriftnet/README.md) and [report/sections/baselines_draft.md](report/sections/baselines_draft.md).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[web,dev]"
pytest -q                                              # all checks run offline
```

**Web app** (browse every chain and see what changed at each hop):

```bash
cd webapp && npm install && npm run build && cd ..
python -m rumor_tracer serve                           # http://127.0.0.1:8000
```

**Baselines** (score and evaluate the chains in `data/sheet/`):

```bash
python -m rumor_tracer score --run baselines-cheap     # TF-IDF + LR, SBERT cosine, SBERT + LR (CPU, a few minutes)
python -m rumor_tracer eval  --run baselines-cheap     # runs/baselines-cheap/: scores.xlsx, metrics.json, tables.md/.tex
```

- **NLI and AlignScore** need a GPU; a free Colab T4 works. Commands: [docs/baselines.md](docs/baselines.md).
- **New sheet data:** after the team updates the Google Sheet, refresh `data/sheet/` with `python -m rumor_tracer import-sheet <export.xlsx>`.

## How the data was made

- **Passages:** 50 passages of 80–120 words, from government press releases:
  - Singapore (MOM, MOH)
  - the European Commission
  - GOV.UK
  - US federal agencies
  - the Australian Government
- **Chains:** each passage gets two chains of 5 hops.
  - **Chain A** starts with a team member's own retelling.
  - **Chain B** is AI only.
- **Chatbots:** every AI hop is a new chat with one fixed prompt, and every chain uses the same model at each hop: Qwen3.7-Plus → DeepSeek-V4.1 → Claude Sonnet 5.5 → Llama-3.1-8B → GPT-6 Luna.
- **Flags:** 6 yes/no flags per hop, each judged against the parent and against the original:
  - contradiction
  - addition
  - omission

  Rubric: `data/annotations/rubric.md` and the sheet's Guide tab.
- **Known collection issues:** these hops are kept as collected.
  - Two Chain B tails contain copy-paste errors: B_033 h3–h5, B_037 h4–h5.
  - A_040_h5 is identical to its parent.
  - B_049 h2–h5 had copy-paste errors too. They were re-collected on 2 Dec, but their 6 flags are still the ones given to the old text, so they need re-checking. The results in `results/` use the 30 Nov import, with the old B_049 text.

## Pipeline

| # | Stage | Command | Writes to | State |
|---|---|---|---|---|
| 1 | Seeds (GOV.UK data pack) | `rumor_tracer seeds` | `data/seeds/` | built |
| 2 | Chains collected in the team sheet | `rumor_tracer import-sheet <export.xlsx>` | `data/sheet/` | built; this is what we used |
| 2a | Chains generated locally | `rumor_tracer generate` | `data/chains/` | not used: the chains were collected by hand |
| 3–4 | Claim extraction and alignment | `rumor_tracer extract`, `align` | `data/claims/` | not built: the baselines treat each sentence as a claim |
| 5 | Annotation | in the team sheet | `data/sheet/` | done: 6 message-level flags per hop |
| 6 | Baselines: train / score / evaluate | `rumor_tracer train`, `score`, `eval` | `runs/` | built ([docs](docs/baselines.md)) |

## Repo map

```
configs/     decisions as YAML: labels, transforms, splits, models
data/        sheet/ (the team's chains and flags), seeds/, annotations/ (rubric), external/
src/         rumor_tracer (pipeline, web API, commands) and rt_baselines (baseline models and statistics)
tests/       data, web app and baseline checks; tests/baselines/ for rt_baselines
results/     final result files committed for the report (baselines/)
runs/        local experiment outputs (git-ignored, except TEST_LOG.md)
webapp/      React + React Flow web app
report/      ACL LaTeX report (main.tex) and section drafts (sections/)
docs/        data, experiments, workflow, baselines (+ research notes)
demo/        Gradio demo (stub)
```

## Docs

- [Data](docs/data.md): sources, licence, schemas
- [Experiments](docs/experiments.md): experiments, context conditions, metrics
- [Baselines](docs/baselines.md): models, commands, how thresholds and intervals are computed. In plain words: [docs/four_scores_explained.md](docs/four_scores_explained.md). Research notes: [docs/baselines_research.md](docs/baselines_research.md)
- [Workflow](docs/workflow.md): branches, run naming, test-set rule
- [Web app](webapp/README.md): views and API

## Team

Boh Chue Yee Shani · Esther Ching Jing Xuan · Chong Zhi Kai · Htet Myat Ko Ko · Desmond Ngui You Hong

## This repository

- **Access:** private. Only the team has access.
- **Copies:** the team's working repo is `DesNgui/nlp-team18-rumor-tracer`. `Julius846/nlp-team18-rumor-tracer` is a private fork of it; GitHub's "Sync fork" button pulls in later changes.
- **Licences:**
  - Code: MIT.
  - GOV.UK passages: Crown copyright, Open Government Licence v3.0.
  - Other publishers' passages are quoted for research under their own terms; see [DATA_LICENCE.md](DATA_LICENCE.md).
