"""Baselines 2 and 3: Sentence-BERT.

sbert_cosine (zero-shot, the "similarity" baseline):
    unsupported_addition = 1 - (highest cosine between the claim and any sentence of the reference).
    contradiction = None. A contradiction ("50 jobs" -> "500 jobs") stays highly similar, so plain similarity
    cannot see it. That blind spot is the point of this baseline: it shows why similarity is not enough.
    Thresholds are tuned on training labels when they exist.

sbert_lr (frozen embeddings + logistic regression):
    features per reference = [u, v, |u - v|, u * v, cos(u, v)] with u = claim, v = best-matching reference sentence;
    "both" concatenates the parent and root blocks. One logistic regression per label and context.

Omissions (both): a reference claim is dropped when its best cosine to any child claim is below a tuned threshold.
Default encoder: sentence-transformers/all-MiniLM-L6-v2 (about 90 MB, runs on a laptop CPU).
"""
from __future__ import annotations

import numpy as np

from .base import Baseline, best_f1_threshold, claim_targets, omission_targets, reference_for_label, refs_in
from .schema import CONTEXTS, LABEL_KEY, LABELS, Item, make_record

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


class Encoder:
    """Lazy, cached SentenceTransformer wrapper. Embeddings are L2-normalised, so dot product = cosine."""

    def __init__(self, model_name: str = DEFAULT_ENCODER, device: str | None = None, batch_size: int = 64):
        self.model_name, self.device, self.batch_size = model_name, device, batch_size
        self._model = None
        self._cache: dict[str, np.ndarray] = {}

    def __getstate__(self):  # never pickle the network or the cache
        return {"model_name": self.model_name, "device": self.device, "batch_size": self.batch_size}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._model, self._cache = None, {}

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # imported here so TF-IDF works without torch
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dim(self) -> int:
        m = self.model
        fn = getattr(m, "get_sentence_embedding_dimension", None) or getattr(m, "get_embedding_dimension")
        return int(fn())

    def encode(self, texts: list[str]) -> np.ndarray:
        todo = sorted({t for t in texts if t not in self._cache})
        if todo:
            emb = self.model.encode(todo, batch_size=self.batch_size, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)
            self._cache.update(zip(todo, emb.astype(np.float32)))
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._cache[t] for t in texts])


def _all_texts(items: list[Item]) -> list[str]:
    return [c.text for it in items for c in it.child_claims + it.parent_claims + it.root_claims]


class _SbertBase(Baseline):
    def __init__(self, encoder: str = DEFAULT_ENCODER, device: str | None = None, batch_size: int = 64):
        super().__init__()
        self.encoder = Encoder(encoder, device, batch_size)

    def _sims(self, it: Item, ref: str):
        """(cosine matrix claims x reference sentences, reference claims) for one item and reference."""
        U = self.encoder.encode([c.text for c in it.child_claims])
        refs = it.reference_claims(ref)
        R = self.encoder.encode([r.text for r in refs])
        return (U @ R.T if len(refs) else np.zeros((len(it.child_claims), 0))), refs

    def _omissions(self, it: Item, context: str) -> list[dict]:
        out = []
        U = self.encoder.encode([c.text for c in it.child_claims])
        for ref in refs_in(context):
            refs = it.reference_claims(ref)
            if not refs:
                continue
            R = self.encoder.encode([r.text for r in refs])
            best = (R @ U.T).max(axis=1) if len(U) else np.zeros(len(refs))
            out += [{"reference_type": ref, "reference_claim_id": rc.claim_id, "reference_claim": rc.text,
                     "omitted": round(float(np.clip(1 - s, 0, 1)), 4)} for rc, s in zip(refs, best)]
        return out

    def _tune_omission(self, items, omission_gold):
        if not omission_gold:
            return
        scores, ys = [], []
        for i, ref, j, g in omission_targets(items, omission_gold):
            it = items[i]
            U = self.encoder.encode([c.text for c in it.child_claims])
            rv = self.encoder.encode([it.reference_claims(ref)[j].text])[0]
            scores.append(float(1 - (U @ rv).max()) if len(U) else 1.0)
            ys.append(g)
        self.thresholds["omitted"] = best_f1_threshold(scores, ys)

    def describe(self) -> dict:
        return {"model": self.name, "version": self.version, "encoder": self.encoder.model_name}


class SbertCosine(_SbertBase):
    name = "sbert_cosine"
    version = "v1"
    needs_training = False

    def _scores(self, it: Item, context: str) -> tuple[list[dict], dict]:
        sims = {}
        for ref in ("parent", "root"):
            S, refs = self._sims(it, ref)
            sims[ref] = (S, refs)
        claims = []
        for j, c in enumerate(it.child_claims):
            entry = {"claim_id": c.claim_id, "child_claim": c.text, "parent": {}, "root": {}}
            for label in LABELS:
                ref, kind = LABEL_KEY[label]
                used = reference_for_label(label, context)
                S, _ = sims[used]
                best = float(S[j].max()) if S.shape[1] else 0.0
                entry[ref][kind] = None if kind == "contradiction" else round(float(np.clip(1 - best, 0, 1)), 4)
            for ref in refs_in(context):
                S, refs = sims[ref]
                entry[f"{ref}_match"] = refs[int(S[j].argmax())].text if S.shape[1] else None
            claims.append(entry)
        return claims, sims

    def fit(self, items, claim_gold, omission_gold=None):
        self.encoder.encode(_all_texts(items))
        rows, Y = claim_targets(items, claim_gold)
        per_item = {i: self._scores(items[i], "both")[0] for i in {i for i, _ in rows}}
        for label in ("parent_addition", "root_addition"):
            k = LABELS.index(label)
            ref, kind = LABEL_KEY[label]
            scores = [per_item[i][j][ref][kind] for i, j in rows]
            self.thresholds[label] = best_f1_threshold(scores, Y[:, k]) if rows else 0.5
        self._tune_omission(items, omission_gold)
        return self

    def predict(self, items, context):
        self.encoder.encode(_all_texts(items))
        out = []
        for it in items:
            claims, _ = self._scores(it, context)
            th = {label: self.thresholds.get(label, 0.5) for label in LABELS}
            th["omitted"] = self.thresholds.get("omitted", 0.5)
            out.append(make_record(it, self.name, self.version, context, claims, self._omissions(it, context), th))
        return out


class SbertLR(_SbertBase):
    name = "sbert_lr"
    version = "v1"

    def __init__(self, encoder: str = DEFAULT_ENCODER, device: str | None = None, batch_size: int = 64,
                 C: float = 1.0, seed: int = 18):
        super().__init__(encoder, device, batch_size)
        self.C, self.seed = C, seed
        self.models: dict = {}

    def describe(self) -> dict:
        return {**super().describe(), "C": self.C, "features": "[u, v, |u-v|, u*v, cos] per reference",
                "class_weight": "balanced"}

    def _features(self, it: Item, context: str):
        U = self.encoder.encode([c.text for c in it.child_claims])
        blocks, matches = [], {}
        for ref in refs_in(context):
            refs = it.reference_claims(ref)
            if refs:
                R = self.encoder.encode([r.text for r in refs])
                S = U @ R.T
                best = S.argmax(axis=1)
                V = R[best]
                cos = S.max(axis=1, keepdims=True)
                matches[ref] = [refs[b].text for b in best]
            else:
                V = np.zeros_like(U)
                cos = np.zeros((len(U), 1), dtype=U.dtype)
                matches[ref] = [None] * len(U)
            blocks.append(np.hstack([U, V, np.abs(U - V), U * V, cos]))
        return np.hstack(blocks), matches

    def fit(self, items, claim_gold, omission_gold=None):
        from sklearn.linear_model import LogisticRegression
        self.encoder.encode(_all_texts(items))
        rows, Y = claim_targets(items, claim_gold)
        if not rows:
            raise ValueError("no gold labels match the training inputs (check chain_id/hop/claim_id)")
        for ctx in CONTEXTS:
            feats = {}
            X = []
            for i, j in rows:
                if i not in feats:
                    feats[i] = self._features(items[i], ctx)[0]
                X.append(feats[i][j])
            X = np.stack(X)
            for k, label in enumerate(LABELS):
                y = Y[:, k]
                if y.min() == y.max():
                    from .tfidf_lr import _Constant
                    self.models[(ctx, label)] = _Constant(float(y[0]))
                else:
                    self.models[(ctx, label)] = LogisticRegression(
                        C=self.C, class_weight="balanced", max_iter=3000, random_state=self.seed).fit(X, y)
        self._tune_omission(items, omission_gold)
        return self

    def predict(self, items, context):
        if not self.models:
            raise RuntimeError("train the model first (fit or load)")
        self.encoder.encode(_all_texts(items))
        out = []
        for it in items:
            claims = []
            if it.child_claims:
                X, matches = self._features(it, context)
                probs = {label: self.models[(context, label)].predict_proba(X)[:, 1] for label in LABELS}
                for j, c in enumerate(it.child_claims):
                    entry = {"claim_id": c.claim_id, "child_claim": c.text, "parent": {}, "root": {}}
                    for label in LABELS:
                        ref, kind = LABEL_KEY[label]
                        entry[ref][kind] = round(float(probs[label][j]), 4)
                    for ref in ("parent", "root"):
                        entry[f"{ref}_match"] = matches.get(ref, [None] * len(it.child_claims))[j]
                    claims.append(entry)
            th = {label: 0.5 for label in LABELS}
            th["omitted"] = self.thresholds.get("omitted", 0.5)
            out.append(make_record(it, self.name, self.version, context, claims, self._omissions(it, context), th))
        return out
