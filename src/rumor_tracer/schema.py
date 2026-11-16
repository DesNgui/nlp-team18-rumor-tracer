"""Column lists for every table. Change a schema here and in docs/data.md together."""

SEEDS = [
    "seed_id", "source_family_id", "role", "title", "source_type", "source_reference",
    "licence_status", "evidence_status", "seed_text", "attribution",
]
CHAINS = [
    "chain_id", "seed_id", "condition", "replicate_id", "target_rounds",
    "actor_schedule", "protocol_version", "status",
]
MESSAGES = [
    "message_id", "chain_id", "round_index", "parent_message_id", "author_type", "actor_id",
    "transformation_type", "text", "model_revision", "prompt_id", "decoding_settings",
    "previous_message_visibility",
]
CLAIM_RELATIONS = [
    "comparison_id", "chain_id", "reference_type", "reference_message_id", "target_message_id",
    "reference_claim_id", "target_claim_id", "relation_status", "mutation_tags", "spans",
    "reviewer_id", "review_status",
]
CONDITIONS = ("human_ai", "ai_ai")
AUTHOR_TYPES = ("seed", "human", "ai")
