"""Baseline 1: TF-IDF + logistic regression (lexical floor).

For each child claim and each reference the model can see:
  1. find the reference sentence with the highest TF-IDF cosine to the claim;
  2. features = claim (x) best sentence, |claim - best sentence|   (word-level: which words match or differ)
              + [max cosine, share of claim words not in the reference, share of best-sentence words not in the claim];
  3. one logistic regression per label and context ("both" concatenates the parent and root feature blocks).
Omissions: a reference claim counts as dropped when its best cosine to any child claim is below a tuned threshold.

Two TF-IDF spaces: the word features use the training vocabulary (the LR has weights for those words only); the
cosines use hashed TF-IDF, so words never seen in training ("cured" vs "helped") still count as different.

Regularisation: L2, C=10. Chosen by 4-fold cross-validation grouped by seed over the 40 synthetic training seeds
(leak-free data, added text from real sentences); the held-out evaluation seeds were not used. Mean macro-F1 over
the three contexts (fold SD in brackets):

    L2 C=10  0.720 (0.004)   L1 C=10  0.708 (0.004)   L2 C=3  0.699 (0.004)
    L1 C=3   0.691 (0.012)   L2 C=1   0.677 (0.008)   L1 C=1  0.651 (0.004)

Strong regularisation hurts. At hop 1 the parent IS the root, so in "both" the two feature blocks are identical for
those rows, and strong L2 splits the weight between them. With C=10 the model learns which block matters.

An earlier choice (L1 C=3) was made on template-based data that leaked labels, so it was re-checked and replaced.
"""
from __future__ import annotations

import numpy as np
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .base import Baseline, best_f1_threshold, claim_targets, omission_targets, refs_in
from .schema import CONTEXTS, LABEL_KEY, LABELS, Item, make_record
from .text import novelty

TOKEN_PATTERN = r"(?u)[\w£$€%]+(?:[.,]\w+)*"   # keeps "8.9bn", "1,200", "60%", "£5"


def logistic_regression(C: float, penalty: str, seed: int) -> LogisticRegression:
    """Class-balanced liblinear LR. scikit-learn 1.8+ spells the L1/L2 choice as l1_ratio; older versions as penalty."""
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    choice = {"l1_ratio": 1.0 if penalty == "l1" else 0.0} if (major, minor) >= (1, 8) else {"penalty": penalty}
    return LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=5000, random_state=seed,
                              **choice)


class _Constant:
    """Stands in for a classifier when the training labels have only one class."""

    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X):
        n = X.shape[0]
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])


class TfidfLR(Baseline):
    name = "tfidf_lr"
    version = "v1"

    def __init__(self, C: float = 10.0, penalty: str = "l2", ngram_range=(1, 2), min_df: int = 1,
                 max_features: int = 50000, seed: int = 18):
        super().__init__()
        if penalty not in ("l1", "l2"):
            raise ValueError("penalty must be 'l1' or 'l2'")
        self.C, self.penalty, self.seed = C, penalty, seed
        self.ngram_range, self.min_df, self.max_features = tuple(ngram_range), min_df, max_features
        self.vec: TfidfVectorizer | None = None
        self.hasher = HashingVectorizer(n_features=2 ** 18, alternate_sign=False, norm=None, lowercase=True,
                                        token_pattern=TOKEN_PATTERN)
        self.sim_idf: TfidfTransformer | None = None
        self.models: dict = {}

    def describe(self) -> dict:
        return {"model": self.name, "version": self.version, "C": self.C, "penalty": self.penalty,
                "ngram_range": list(self.ngram_range),
                "min_df": self.min_df, "max_features": self.max_features, "class_weight": "balanced",
                "vocabulary": len(self.vec.vocabulary_) if self.vec else 0,
                "similarity": "hashed TF-IDF (no out-of-vocabulary words)"}

    # ------------------------------------------------------------------ features
    def _vectors(self, items: list[Item]) -> dict:
        """{text: (vocabulary TF-IDF row, hashed TF-IDF row)} for every claim and reference sentence."""
        texts = sorted({c.text for it in items for c in it.child_claims + it.parent_claims + it.root_claims})
        if not texts:
            return {}
        words = self.vec.transform(texts)
        sims = self.sim_idf.transform(self.hasher.transform(texts))       # l2-normalised
        return {t: (words[k], sims[k]) for k, t in enumerate(texts)}

    def _block(self, it: Item, ref: str, cache: dict):
        """Feature block (k claims x (2V + 3)) for one item and one reference, plus best-match texts."""
        claims = it.child_claims
        V = len(self.vec.vocabulary_)
        C = sparse.vstack([cache[c.text][0] for c in claims]).tocsr()
        ref_claims = it.reference_claims(ref)
        ref_text = it.reference_text(ref)
        if ref_claims:
            R = sparse.vstack([cache[r.text][0] for r in ref_claims]).tocsr()
            Cs = sparse.vstack([cache[c.text][1] for c in claims])
            Rs = sparse.vstack([cache[r.text][1] for r in ref_claims])
            cos = (Cs @ Rs.T).toarray()
            best = cos.argmax(axis=1)
            maxcos = cos.max(axis=1)
            B = R[best]
            matches = [ref_claims[b].text for b in best]
        else:
            B = sparse.csr_matrix((len(claims), V))
            maxcos = np.zeros(len(claims))
            matches = [None] * len(claims)
        scal = np.column_stack([maxcos,
                                [novelty(c.text, ref_text) for c in claims],
                                [novelty(m or "", c.text) for c, m in zip(claims, matches)]])
        X = sparse.hstack([C.multiply(B), abs(C - B), sparse.csr_matrix(scal)]).tocsr()
        return X, matches

    def _matrix(self, items: list[Item], context: str, cache: dict):
        blocks, matches = [], []
        for it in items:
            if not it.child_claims:
                continue
            parts, m = [], {}
            for ref in refs_in(context):
                X, mm = self._block(it, ref, cache)
                parts.append(X)
                m[ref] = mm
            blocks.append(sparse.hstack(parts).tocsr())
            matches.append(m)
        X = sparse.vstack(blocks).tocsr() if blocks else None
        return X, matches

    # ------------------------------------------------------------------ fit / predict
    def fit(self, items, claim_gold, omission_gold=None):
        corpus = sorted({c.text for it in items for c in it.child_claims + it.parent_claims + it.root_claims})
        self.vec = TfidfVectorizer(lowercase=True, ngram_range=self.ngram_range, min_df=self.min_df,
                                   max_features=self.max_features, token_pattern=TOKEN_PATTERN, sublinear_tf=True)
        self.vec.fit(corpus)
        self.sim_idf = TfidfTransformer(sublinear_tf=True).fit(self.hasher.transform(corpus))
        cache = self._vectors(items)
        rows, Y = claim_targets(items, claim_gold)
        if not rows:
            raise ValueError("no gold labels match the training inputs (check chain_id/hop/claim_id)")
        for ctx in CONTEXTS:
            X, _ = self._matrix(items, ctx, cache)
            X = X[self._row_index(items, rows)]
            for k, label in enumerate(LABELS):
                y = Y[:, k]
                if y.min() == y.max():
                    self.models[(ctx, label)] = _Constant(float(y[0]))
                else:
                    self.models[(ctx, label)] = logistic_regression(self.C, self.penalty, self.seed).fit(X, y)
        if omission_gold:
            scores, ys = [], []
            for i, ref, j, g in omission_targets(items, omission_gold):
                scores.append(self._omission_score(items[i], ref, j, cache))
                ys.append(g)
            self.thresholds["omitted"] = best_f1_threshold(scores, ys)
        return self

    @staticmethod
    def _row_index(items, rows):
        """Map (item, claim) pairs to row numbers of the stacked matrix (items without claims are skipped)."""
        offsets, n = {}, 0
        for i, it in enumerate(items):
            offsets[i] = n
            n += len(it.child_claims)
        return [offsets[i] + j for i, j in rows]

    def _omission_score(self, it: Item, ref: str, j: int, cache: dict) -> float:
        rv = cache[it.reference_claims(ref)[j].text][1]
        if not it.child_claims:
            return 1.0
        C = sparse.vstack([cache[c.text][1] for c in it.child_claims])
        return float(max(0.0, 1.0 - (C @ rv.T).toarray().max()))

    def predict(self, items, context):
        if self.vec is None:
            raise RuntimeError("train the model first (fit or load)")
        cache = self._vectors(items)
        X, matches = self._matrix(items, context, cache)
        probs = {label: self.models[(context, label)].predict_proba(X)[:, 1] for label in LABELS} if X is not None else {}
        records, row = [], 0
        m_iter = iter(matches)
        for it in items:
            claims = []
            m = next(m_iter) if it.child_claims else {}
            for j, c in enumerate(it.child_claims):
                entry = {"claim_id": c.claim_id, "child_claim": c.text, "parent": {}, "root": {}}
                for label in LABELS:
                    ref, kind = LABEL_KEY[label]
                    entry[ref][kind] = round(float(probs[label][row]), 4)
                for ref in ("parent", "root"):
                    entry[f"{ref}_match"] = m.get(ref, [None] * (j + 1))[j]
                claims.append(entry)
                row += 1
            omissions = [{"reference_type": ref, "reference_claim_id": rc.claim_id, "reference_claim": rc.text,
                          "omitted": round(self._omission_score(it, ref, j, cache), 4)}
                         for ref in refs_in(context) for j, rc in enumerate(it.reference_claims(ref))]
            thresholds = {label: 0.5 for label in LABELS}
            thresholds["omitted"] = self.thresholds.get("omitted", 0.5)
            records.append(make_record(it, self.name, self.version, context, claims, omissions, thresholds))
        return records
