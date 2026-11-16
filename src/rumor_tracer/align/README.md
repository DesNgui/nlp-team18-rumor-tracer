# align — match child claims to reference claims

**In:** `data/claims/claims.jsonl`
**Out:** `data/claims/alignments_parent.jsonl`, `alignments_root.jsonl` — `{target_claim_id, reference_claim_id | null, score}`
**Owner:** Pipeline lead

- SBERT (`all-MiniLM-L6-v2`) cosine + Hungarian matching; threshold tuned on the pilot.
- Unmatched child claim → candidate `added`. Unmatched reference claim → `omitted`.
