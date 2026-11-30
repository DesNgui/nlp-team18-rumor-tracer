# data/

| Folder | Holds | Made by |
|---|---|---|
| `sheet/` | the team's chains and 6 flags per hop: `sources.csv`, `hops.jsonl`, `import_report.json` | `rumor_tracer import-sheet <export.xlsx>` |
| `seeds/` | GOV.UK seed passages and reserves | data pack, `rumor_tracer seeds` |
| `retellings/` | 50 team retellings (hop 1 of human→AI) | team, by hand |
| `chains/` | `chains.csv`, `messages.csv` | `rumor_tracer generate` |
| `claims/` | extracted claims + alignments | `extract`, `align` |
| `annotations/` | rubric, gold and silver labels | annotators |
| `splits/` | frozen family split | `rumor_tracer split` |
| `external/` | dataset catalogue, Exp 3 events, all source links | data pack |

Details: [docs/data.md](../docs/data.md).
