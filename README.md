# Rumor Tracer

**Same topic, different facts: detecting claim drift in telephone-game chains.**
50.040 Natural Language Processing · SUTD · Team 18

> **Research question.** When a message is retold hop by hop, does comparing each claim against **both** its parent message and the root claim detect contradictions and added details better than using either one alone?

## Research report

[Full report (PDF)](report/ClaimDriftNet.pdf) ? [Editable report](report/ClaimDriftNet.md) ? [Architecture diagram](report/figures/claimdriftnet-architecture.png)

At 30 reviews on the fixed 150-message test, V7 found 24 of 64 drifted messages and V6 found 20. The [review workload experiments](report/results/review-workload/README.md) explain how that changes with the budget and ranking rule.

The [V1?V6 progression](report/results/claimdriftnet_progress.md), [V7 comparisons](report/results/claimdriftnet-v7/results.md) and [baseline results](report/results/fixed-split-v1/results.md) give the individual runs. The [split guide](docs/data_and_split.md) describes all 500 retellings and their 50 source stories.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m rumor_tracer status      # what exists, what is missing
pytest -q                          # data integrity checks
```

## Pipeline

Each stage reads one folder and writes the next. Re-run a stage without touching the others.

| # | Stage | Command | Writes to | Docs |
|---|---|---|---|---|
| 1 | Collected messages | existing working copy | `data/sheet/hops.jsonl` | [data](docs/data.md) |
| 2 | Targeted corrections | `python scripts/apply_annotation_corrections.py` | `data/review/` and working hops | [changes](data/review/README.md) |
| 3 | Fixed passage split | `rumor_tracer split` (already frozen) | `data/splits/` | [split guide](docs/data_and_split.md) |
| 4 | Existing exploratory baselines | `rumor_tracer train`, `score`, `eval` | `runs/` | [history](docs/baselines.md) |
| 5 | Baselines on fixed split | `scripts/run_fixed_baselines.ps1` | `runs/fixed-split-v1/` | [run guide](docs/running_fixed_baselines.md) |
| 6 | Claim extraction / alignment / ClaimDriftNet | `scripts/run_claimdriftnet.ps1` | `data/claims/`, `runs/claimdriftnet-v1/` | [ClaimDriftNet guide](docs/claimdriftnet.md) |

## Repo map

```
configs/     decisions as YAML: labels, transforms, splits, models
prompts/     versioned LLM prompts (referenced by prompt_id)
data/        full working hops, fixed split, original backup and corrections
archive/     old seed CSV pack, empty templates and optional catalogues
src/         rumor_tracer package (one subpackage per stage) and rt_baselines (the baseline models and statistics)
tests/       data checks, web app, baseline pipeline; tests/baselines/ for rt_baselines
runs/        experiment outputs (git-ignored, except TEST_LOG.md)
demo/        Gradio demo (stub)
webapp/      React + React Flow web app (evolution graph, hop inspector, drift charts)
report/      research report, architecture diagram and measured results
docs/        short guides: data, experiments, workflow
```

## Baselines

```bash
pip install -e ".[web,dev]"
# Do not re-import over the corrected working copy without reconciling corrections.
python -m rumor_tracer score --run baselines-cheap                      # TF-IDF + LR, SBERT cosine, SBERT + LR
python -m rumor_tracer eval --run baselines-cheap                       # runs/baselines-cheap/: scores.xlsx, metrics.json, tables.md/.tex
```

NLI and AlignScore need a GPU (Colab works). How the numbers are made, and the commands for the full run:
[docs/baselines.md](docs/baselines.md).

## Web app

```bash
pip install -e ".[web,dev]"
# The corrected dataset is already in data/sheet/.
cd webapp && npm install && npm run build && cd ..
python -m rumor_tracer serve                                  # http://127.0.0.1:8000
```

Details and the API: [webapp/README.md](webapp/README.md).

## Docs

- [Data](docs/data.md): sources, licence, schemas
- [Baseline plan](docs/baseline_plan.md): what the group ran and how to use the new split
- [Experiments](docs/experiments.md): Exp 1–3, context conditions, metrics
- [Workflow](docs/workflow.md): branches, run naming, test-set rule
- [Baselines](docs/baselines.md): models, commands, how thresholds and intervals are computed; research notes in
  [docs/baselines_research.md](docs/baselines_research.md)

## Team

Boh Chue Yee Shani · Esther Ching Jing Xuan · Chong Zhi Kai · Htet Myat Ko Ko · Desmond Ngui You Hong

Code: MIT. Seed passages: Crown copyright, Open Government Licence v3.0 (see [DATA_LICENCE.md](DATA_LICENCE.md)).
