# Claim candidates

`claims.py` validates the complete frozen extraction cache, then uses frozen MiniLM embeddings to retrieve up to three candidate previous/original claims for each current claim.

Similarity chooses candidates, not factual verdicts. A candidate need not support the current claim. The detector can flag unsupported content even when candidates are present.

Outputs: `data/claims/aligned_{train,dev,test}.jsonl` and `alignment_manifest.json`. Message order, split membership and existing answers remain unchanged. Each claim also has approximate number/date/negation/uncertainty checks against its highest-ranked candidate.

This replaces the old unimplemented Hungarian-matching sketch. See [the guide](../../../docs/claimdriftnet.md).
