# Rumor Tracer

**Same topic, different facts: detecting claim drift in telephone-game chains.**
50.040 Natural Language Processing · SUTD · Team 18

> **Research question.** When a message is retold hop by hop, does comparing each claim against **both** its parent message and the root claim detect contradictions and added details better than using either one alone?

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m rumor_tracer seeds       # data pack -> data/seeds/seeds.csv
python -m rumor_tracer status      # what exists, what is missing
pytest -q                          # data integrity checks
```

## Pipeline

Each stage reads one folder and writes the next. Re-run a stage without touching the others.

| # | Stage | Command | Writes to | Docs |
|---|---|---|---|---|
| 1 | Seeds | `rumor_tracer seeds` | `data/seeds/` | [data](docs/data.md) |
| 2 | Chains (AI hops + team retellings) | `rumor_tracer generate` | `data/chains/` | [generate](src/rumor_tracer/generate/README.md) |
| 2b | Chains collected in the team sheet | `rumor_tracer import-sheet <export.xlsx>` | `data/sheet/` | [web app](webapp/README.md) |
| 3 | Claim extraction | `rumor_tracer extract` | `data/claims/` | [extract](src/rumor_tracer/extract/README.md) |
| 4 | Claim alignment | `rumor_tracer align` | `data/claims/` | [align](src/rumor_tracer/align/README.md) |
| 5 | Annotation (human) | — | `data/annotations/` | [rubric](data/annotations/rubric.md) |
| 6 | Baselines: train / score / evaluate | `rumor_tracer train`, `score`, `eval` | `runs/` | [baselines](docs/baselines.md), [models](src/rumor_tracer/models/README.md), [eval](src/rumor_tracer/eval/README.md) |

## Repo map

```
configs/     decisions as YAML: labels, transforms, splits, models
prompts/     versioned LLM prompts (referenced by prompt_id)
data/        seeds -> chains -> claims -> annotations; splits; external refs
src/         rumor_tracer package (one subpackage per stage) and rt_baselines (the baseline models and statistics)
tests/       data checks, web app, baseline pipeline; tests/baselines/ for rt_baselines
runs/        experiment outputs (git-ignored, except TEST_LOG.md)
demo/        Gradio demo (stub)
webapp/      React + React Flow web app (evolution graph, hop inspector, drift charts)
report/      ACL LaTeX report
docs/        short guides: data, experiments, workflow
```

## Baselines

```bash
pip install -e ".[web,dev]"
python -m rumor_tracer import-sheet path/to/chain_log.xlsx              # data/sheet/
python -m rumor_tracer score --run baselines-cheap                      # TF-IDF + LR, SBERT cosine, SBERT + LR
python -m rumor_tracer eval --run baselines-cheap                       # runs/baselines-cheap/: scores.xlsx, metrics.json, tables.md/.tex
```

NLI and AlignScore need a GPU (Colab works). How the numbers are made, and the commands for the full run:
[docs/baselines.md](docs/baselines.md).

## Web app

```bash
pip install -e ".[web,dev]"
python -m rumor_tracer import-sheet path/to/chain_log.xlsx   # refresh data/sheet/
cd webapp && npm install && npm run build && cd ..
python -m rumor_tracer serve                                  # http://127.0.0.1:8000
```

Details and the API: [webapp/README.md](webapp/README.md).

## Docs

- [Data](docs/data.md): sources, licence, schemas
- [Experiments](docs/experiments.md): Exp 1–3, context conditions, metrics
- [Workflow](docs/workflow.md): branches, run naming, test-set rule
- [Baselines](docs/baselines.md): models, commands, how thresholds and intervals are computed; research notes in
  [docs/baselines_research.md](docs/baselines_research.md)

## Team

Boh Chue Yee Shani · Esther Ching Jing Xuan · Chong Zhi Kai · Htet Myat Ko Ko · Desmond Ngui You Hong

Code: MIT. Seed passages: Crown copyright, Open Government Licence v3.0 (see [DATA_LICENCE.md](DATA_LICENCE.md)).
