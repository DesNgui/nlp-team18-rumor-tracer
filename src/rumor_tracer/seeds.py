"""Stage 1: data-pack seeds -> data/seeds/seeds.csv (one row per seed, one family per seed)."""
import pandas as pd

from rumor_tracer import schema
from rumor_tracer.paths import SEEDS_CSV, SEEDS_RAW


def build(include_pilot: bool = True) -> pd.DataFrame:
    raw = pd.read_csv(SEEDS_RAW, dtype=str).fillna("")
    if not include_pilot:
        raw = raw[raw["role"] == "main"]
    out = pd.DataFrame({
        "seed_id": raw["seed_ref"],
        "source_family_id": raw["seed_ref"],
        "role": raw["role"],
        "title": raw["title"],
        "source_type": raw["doc_type"],
        "source_reference": raw["url"],
        "licence_status": raw["licence"],
        "evidence_status": raw["live_check"],
        "seed_text": raw["passage"],
        "attribution": raw["attribution"],
    })[schema.SEEDS]
    out.to_csv(SEEDS_CSV, index=False)
    return out
