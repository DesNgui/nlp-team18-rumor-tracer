# Data

## Dataset A (core)

50 GOV.UK seeds × 2 paths × 5 hops = **100 chains, 500 messages, 400 root–parent–child triples** (rounds 2–5).

| Path | Hop 1 | Hops 2–5 |
|---|---|---|
| Human→AI | Team member retells from memory | AI |
| AI→AI | AI | AI |

- Seeds: `data/seeds/01_seeds_proposed.csv` (50 main + 3 pilot), reserves in `02_seed_reserves.csv`. All checked against live pages on 16 Nov 2026.
- Every hop sees **only its parent**. Both paths of a seed use the same transformation schedule.
- A source family (seed + both paths + all descendants) always stays in one split.

## Team retelling protocol

Read the seed for 60 s → hide it → wait ~2 min → retell from memory as if telling a friend.
No re-reading, no deliberate errors. Log `actor_id` (H01–H05), `seed_ref`, time.
Do not annotate chains that start with your own retelling.

## Schemas

| File | Key columns |
|---|---|
| `seeds/seeds.csv` | `seed_id, source_family_id, role, seed_text, source_reference` |
| `chains/chains.csv` | `chain_id, seed_id, condition, actor_schedule` |
| `chains/messages.csv` | `message_id, chain_id, round_index, parent_message_id, author_type, transformation_type, text, model_revision, prompt_id` |
| `annotations/claim_relations.csv` | `reference_type, reference_claim_id, target_claim_id, relation_status, reviewer_id` |

Full column lists live in `src/rumor_tracer/schema.py`.

## Team sheet data (`data/sheet/`)

The chains the team collected by hand in the Google Sheet are imported with
`python -m rumor_tracer import-sheet <export.xlsx>`:

| File | Holds |
|---|---|
| `sheet/sources.csv` | one row per seed: `seed_id, assigned_to, source_group, source_url, publisher, title, published_date, root_text, root_words` |
| `sheet/hops.jsonl` | one record per filled hop: the standard input fields (`seed_id, chain_id, hop, root_text, parent_text, child_text, chain_type`) plus model, prompt, the 6 flags, `parent_change`, `root_change`, status, notes |
| `sheet/import_report.json` | counts and data-quality warnings (gaps, parent mismatches, root length, bad flags) |

Re-run the import after each round of sheet edits; the files are overwritten.

## Other data

`data/external/datasets_catalogue.csv` lists 28 public datasets with licence and label mapping. Priority: FRANK (validation), VitaminC (optional pre-fine-tuning), Broken Telephone (comparison). Experiment 3 candidates: `exp3_diversesumm_events.csv`.
