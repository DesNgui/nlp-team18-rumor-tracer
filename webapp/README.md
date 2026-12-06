# Web app

Browse every telephone-game chain the team collected, see what changed at each hop, and compare
Chain A (team member first) with Chain B (AI only).

- **Chains**: pick a source passage; the original feeds both chains as a graph. Colour hops by wording
  kept, numbers kept, or team flags. **Play the chain** passes the message along hop by hop.
- **Hop inspector**: click a hop for a word diff against the previous hop or the original, the numbers
  kept / dropped / added, the team's 6 flags, an automatic check, and the prompt the hop was given.
- **Drift by hop**: averages per hop for both chain types, and per retelling model.

Wording and number measures compare text, not meaning. They point at hops worth reading; the team flags
(and later Esther's claim labels) are the actual labels.

## Run it

```bash
# from the repo root
pip install -e ".[web,dev]"

# 1. refresh the data from the team sheet (File > Download > Microsoft Excel)
python -m rumor_tracer import-sheet ~/Downloads/NLP_RumourTracer_Chain_Log.xlsx

# 2a. one server for API + built UI
cd webapp && npm install && npm run build && cd ..
python -m rumor_tracer serve            # http://127.0.0.1:8000  (API docs at /docs)

# 2b. or, while editing the UI: two terminals
python -m rumor_tracer serve --reload   # API on :8000
cd webapp && npm run dev                # UI on :5173, forwards /api to :8000
```

Links are shareable: `#/chains/seed_041/A_041_h3` opens that hop, `#/drift` opens the charts.

## API

| Endpoint | Returns |
|---|---|
| `GET /api/meta` | import report (counts, warnings), models, members, scorers |
| `GET /api/seeds` | passages that have chains, with a drift summary per chain |
| `GET /api/seeds/{seed_id}` | source metadata + Chain A and Chain B hops |
| `GET /api/chains/{chain_id}/graph` | nodes (original + hops) and edges for one chain |
| `GET /api/hops/{row_id}` | one hop: texts, word diffs vs parent and root, number checks, flags, prompt |
| `GET /api/stats` | averages by chain type and hop, and by model |
| `GET /api/export/standard.jsonl` | all hops in the team's standardized input schema |
| `POST /api/score` / `GET /api/hops/{row_id}/score?scorer=` | scores from a registered scorer |

## Adding a model (baselines, ClaimDriftNet)

Register a function in `src/rumor_tracer/api/scorers.py` (or import a module there that does):

```python
@register("sbert", description="Sentence-BERT similarity, thresholded")
def sbert(root: str, parent: str, child: str) -> dict:
    return {"parent": {"contradiction": p1, "unsupported_addition": p2, "omission": p3},
            "root":   {"contradiction": p4, "unsupported_addition": p5, "omission": p6}}
```

It then appears in `/api/meta` and can be called from the inspector. Load heavy models lazily.

## Not built yet

- Claim-level view: waits for claim splits and labels in `data/claims/` (`claims` is `null` in `/api/hops`).
- Flag-rate charts: appear once the sheet's flag columns are filled in.
