# Annotation rubric (v0, draft — finalise at kickoff)

Judge one **target claim** against one **reference text** (parent or root). Judge against the text, not the world.

| Label | Use when | Example (ref → target) |
|---|---|---|
| preserved | Same fact; wording may differ | "60% reported fewer headaches" → "six in ten said their headaches eased" |
| contradicted | Conflicts with the reference: number, date, entity, polarity, certainty or scope | "helped 60%" → "works for most" |
| added | Not stated in the reference | ref has no cure claim → "a cure has been found" |
| omitted | (reference side) A reference fact with no matching target claim | sample size dropped |

Rules
1. Vaguer but compatible (e.g. "£8.9bn" → "billions") = preserved; record tag `quantity` if useful.
2. Stronger certainty ("may" → "will") = contradicted, tag `certainty`.
3. Unsure after 30 s → `flag` in `review_status`; adjudicate later.
4. Do not label chains that start with your own retelling.

Agreement target: κ ≥ 0.6 on 20 calibration triples before gold annotation.
