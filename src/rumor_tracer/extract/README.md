# Claim extraction

`claims.py` reads original/current texts from the frozen split and deduplicates exact text. Drift labels never enter model prompts.

Frozen Qwen3-4B-Instruct-2507 uses `prompts/extract_claims_v5.txt`. Quotes are traced to source spans. Clauses sharing a condition are grouped to retain its scope. Source-only validation permits at most two retries; failure stops the run. There is no replacement sentence extractor.

The five-story training pilot must pass before full extraction. `data/claims/pilot_check.json` records the actual checks and known limits. Prompt, model revision and extractor code are frozen at that point.

Outputs: `data/claims/messages.jsonl`, inventory and extraction manifest. Required original facts are selected separately using `required_claims_v2.txt` plus explicit primary/quantity/condition/uncertainty rules. See [the guide](../../../docs/claimdriftnet.md).
