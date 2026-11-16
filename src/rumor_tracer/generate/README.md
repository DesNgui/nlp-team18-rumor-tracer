# generate — build the chains

**In:** `data/seeds/seeds.csv`, `data/retellings/retellings.csv`, `configs/transforms.yaml`, `prompts/`
**Out:** `data/chains/chains.csv`, `data/chains/messages.csv`
**Owner:** Data lead

- Per seed, draw one 5-hop transformation schedule; reuse it for both paths.
- AI→AI: 5 AI hops. Human→AI: hop 1 = team retelling, hops 2–5 AI.
- Each hop gets only its parent text, in a fresh context.
- Log `model_revision`, `prompt_id`, `decoding_settings` on every message.
- Pilot on C004, C011, C115 first; count changed claims by hand (gate: ≥ ~15%).
