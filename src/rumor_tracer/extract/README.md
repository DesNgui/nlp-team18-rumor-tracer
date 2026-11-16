# extract — atomic claims

**In:** `data/seeds/seeds.csv`, `data/chains/messages.csv`, `prompts/extract_claims_v*.txt`
**Out:** `data/claims/claims.jsonl` — `{claim_id, message_id, text, span}`
**Owner:** Pipeline lead

- One fact per claim; keep numbers, dates, names, hedges verbatim.
- Hand-check 10 messages before the full run. If precision is poor, fall back to sentences.
