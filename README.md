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
| 6 | Train / evaluate | `rumor_tracer train`, `rumor_tracer eval` | `runs/` | [models](src/rumor_tracer/models/README.md), [eval](src/rumor_tracer/eval/README.md) |

## Repo map

```
configs/     decisions as YAML: labels, transforms, splits, models
prompts/     versioned LLM prompts (referenced by prompt_id)
data/        seeds -> chains -> claims -> annotations; splits; external refs
src/         rumor_tracer package, one subpackage per stage
tests/       data checks (one parent per message, no family across splits)
runs/        experiment outputs (git-ignored, except TEST_LOG.md)
demo/        Gradio demo (stub)
webapp/      React + React Flow web app (evolution graph, hop inspector, drift charts)
report/      ACL LaTeX report
docs/        short guides: data, experiments, workflow
```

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

## Team

Boh Chue Yee Shani · Esther Ching Jing Xuan · Chong Zhi Kai · Htet Myat Ko Ko · Desmond Ngui You Hong

Code: MIT. Seed passages: Crown copyright, Open Government Licence v3.0 (see [DATA_LICENCE.md](DATA_LICENCE.md)).
