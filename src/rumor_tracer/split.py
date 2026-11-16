"""Assign source families to train/dev/test (configs/splits.yaml). Run once, then freeze."""
import json
import random

import pandas as pd

from rumor_tracer.config import load
from rumor_tracer.paths import SEEDS_CSV, SPLIT_JSON


def build(overwrite: bool = False) -> dict:
    if SPLIT_JSON.exists() and not overwrite:
        raise SystemExit(f"{SPLIT_JSON} is frozen. Pass --overwrite only if the team agreed.")
    cfg = load("splits")
    seeds = pd.read_csv(SEEDS_CSV, dtype=str)
    families = sorted(seeds.loc[seeds["role"] == "main", "source_family_id"].unique())
    need = cfg["train"] + cfg["dev"] + cfg["test"]
    if len(families) != need:
        raise SystemExit(f"{len(families)} main families but splits.yaml expects {need}.")
    random.Random(cfg["random_seed"]).shuffle(families)
    a, b = cfg["train"], cfg["train"] + cfg["dev"]
    split = {"train": sorted(families[:a]), "dev": sorted(families[a:b]), "test": sorted(families[b:])}
    SPLIT_JSON.write_text(json.dumps(split, indent=2))
    return split
