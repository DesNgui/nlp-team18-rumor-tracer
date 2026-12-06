"""The interface every detector follows, so baselines and ClaimDriftNet are run and scored the same way.

    model = SomeModel(...)
    model.fit(train_items, claim_gold, omission_gold)   # no-op for zero-shot models (may tune thresholds)
    records = model.predict(items, context)            # context: "parent", "root" or "both"
    model.save(path); SomeModel.load(path)

`predict` returns one standardized prediction record per item (see schema.make_record).

What a context means:
- Learned models (TF-IDF+LR, SBERT+LR, ClaimDriftNet) get features from the references in the context only.
  "parent" and "root" give one block of features; "both" gives both blocks and lets the classifier combine them.
- Zero-shot models (SBERT cosine, NLI) judge every label against the one reference they are given.
  In "both", each label is judged against its own reference (parent_* vs parent, root_* vs root).
"""
from __future__ import annotations

import pickle

import numpy as np

from .schema import CONTEXTS, LABELS, Item


def refs_in(context: str) -> tuple[str, ...]:
    if context not in CONTEXTS:
        raise ValueError(f"context must be one of {CONTEXTS}, got {context!r}")
    return ("parent", "root") if context == "both" else (context,)


def reference_for_label(label: str, context: str) -> str:
    """Zero-shot rule: which reference a label is judged against in a context."""
    own = label.split("_")[0]
    return own if context == "both" else context


def claim_targets(items: list[Item], claim_gold: dict) -> tuple[list[tuple], np.ndarray]:
    """Rows (item index, claim index) that have gold labels, and their label matrix (n x 4)."""
    rows, ys = [], []
    for i, it in enumerate(items):
        for j, c in enumerate(it.child_claims):
            g = claim_gold.get((it.chain_id, it.hop, c.claim_id))
            if g is not None:
                rows.append((i, j))
                ys.append([g[k] for k in LABELS])
    return rows, np.array(ys, dtype=int).reshape(-1, len(LABELS))


def best_f1_threshold(scores, y) -> float:
    """Threshold on a score (higher = more likely positive) that maximises F1. 0.5 if there are no positives."""
    scores, y = np.asarray(scores, dtype=float), np.asarray(y, dtype=int)
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return 0.5
    cands = np.unique(np.quantile(scores, np.linspace(0, 1, 201)))
    best_t, best_f = 0.5, -1.0
    for t in cands:
        pred = scores >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def omission_targets(items: list[Item], omission_gold: dict, refs=("parent", "root")):
    """[(item index, ref, reference claim index, gold 0/1)] for reference claims that have omission gold."""
    out = []
    for i, it in enumerate(items):
        for ref in refs:
            for j, rc in enumerate(it.reference_claims(ref)):
                g = omission_gold.get((it.chain_id, it.hop, ref, rc.claim_id))
                if g is not None:
                    out.append((i, ref, j, g))
    return out


class Baseline:
    name = "baseline"
    version = "v1"
    needs_training = True

    def __init__(self):
        self.thresholds: dict[str, float] = {}

    def fit(self, items: list[Item], claim_gold: dict, omission_gold: dict | None = None) -> "Baseline":
        return self

    def predict(self, items: list[Item], context: str) -> list[dict]:
        raise NotImplementedError

    def predict_all(self, items: list[Item], contexts=CONTEXTS) -> list[dict]:
        out = []
        for ctx in contexts:
            out += self.predict(items, ctx)
        return out

    def describe(self) -> dict:
        """Settings shown in the Excel 'about' sheet."""
        return {"model": self.name, "version": self.version}

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "Baseline":
        # Only load model files you made yourself: pickle can run code.
        with open(path, "rb") as f:
            model = pickle.load(f)
        if not isinstance(model, Baseline):
            raise TypeError(f"{path} is not a saved baseline")
        return model
