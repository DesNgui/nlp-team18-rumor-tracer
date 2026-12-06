import json
import os
import re
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
PKG_DATA = os.path.join(ROOT, "src", "rt_baselines", "data")

from rt_baselines.schema import load_gold, load_items, write_jsonl  # noqa: E402
from rt_baselines.synthetic import load_donors, make_dataset  # noqa: E402


@pytest.fixture(scope="session")
def seeds():
    with open(os.path.join(PKG_DATA, "seeds_govuk.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="session")
def small_data(seeds, tmp_path_factory):
    """Synthetic train (12 seeds) and held-out eval (4 other seeds), written and re-read like real files.
    Added text comes from different donor stories for train and eval, as in the demo."""
    main = [s for s in seeds if s["role"] == "main"]
    train, held = main[:12], main[12:16]
    d = tmp_path_factory.mktemp("data")
    out = {}
    for name, ss, n, seed in (("train", train, 3, 1), ("eval", held, 2, 2)):
        items, gold = make_dataset(ss, chains_per_seed=n, seed=seed, pool_seeds=train, donors=load_donors(part=name))
        write_jsonl(d / f"{name}_inputs.jsonl", [it.to_input_dict() for it in items])
        write_jsonl(d / f"{name}_gold.jsonl", gold)
        out[name] = (load_items(str(d / f"{name}_inputs.jsonl")), *load_gold(str(d / f"{name}_gold.jsonl")))
    out["dir"] = d
    return out


class HashEncoder:
    """Offline stand-in for SentenceTransformer: hashed bag of words, L2-normalised (same words -> cosine 1)."""

    def __init__(self, dim=256):
        self.dim = dim

    def encode(self, texts, **_):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, hash(w) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)

    def get_sentence_embedding_dimension(self):
        return self.dim


@pytest.fixture
def offline_encoder(monkeypatch):
    """Patch the SBERT encoder so its code paths run without downloading a model."""
    from rt_baselines import sbert
    monkeypatch.setattr(sbert.Encoder, "model", property(lambda self: HashEncoder()))
    return HashEncoder
