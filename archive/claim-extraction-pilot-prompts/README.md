# Earlier ClaimDriftNet preparation prompts

These local pilot attempts were replaced before detector training. They are kept for provenance, not used by the current pipeline.

- Extraction v2: paraphrasing introduced an incorrect resident-employment category.
- Extraction v3/v4: quote output needed stronger completeness and qualification checks.
- Required selection v1: missed important timing and a qualified future benefit.

Current prompts are `prompts/extract_claims_v5.txt` and `prompts/required_claims_v2.txt`. The actual checked findings are in `data/claims/pilot_check.json`. Earlier raw outputs remain in the ignored `runs/claim_extraction/` directory.
