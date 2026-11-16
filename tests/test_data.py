"""Data integrity checks. Each test skips until its data exists."""
import json

import pandas as pd
import pytest

from rumor_tracer import paths, schema


def test_seed_pack_has_50_main_seeds():
    df = pd.read_csv(paths.SEEDS_RAW, dtype=str)
    assert (df["role"] == "main").sum() == 50
    assert df["seed_ref"].is_unique
    assert df["attribution"].str.len().gt(0).all()


def test_seeds_csv_schema():
    if not paths.SEEDS_CSV.exists():
        pytest.skip("run `rumor_tracer seeds` first")
    assert list(pd.read_csv(paths.SEEDS_CSV, nrows=0).columns) == schema.SEEDS


def test_messages_have_one_valid_parent():
    m = pd.read_csv(paths.MESSAGES_CSV, dtype=str)
    if m.empty:
        pytest.skip("no messages yet")
    assert m["message_id"].is_unique
    m["round_index"] = m["round_index"].astype(int)
    ids = set(m["message_id"])
    hops = m[m["round_index"] > 0]
    assert hops["parent_message_id"].isin(ids | set(pd.read_csv(paths.SEEDS_CSV, dtype=str)["seed_id"])).all()


def test_no_family_in_two_splits():
    if not paths.SPLIT_JSON.exists():
        pytest.skip("split not frozen yet")
    s = json.loads(paths.SPLIT_JSON.read_text())
    seen = [f for fams in s.values() for f in fams]
    assert len(seen) == len(set(seen))
