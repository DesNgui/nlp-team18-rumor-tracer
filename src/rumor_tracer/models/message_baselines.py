"""Whole-message classifiers trained directly on the sheet's six message flags.

These are distinct from the group's synthetic sentence-level classifier baselines.
"""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from rt_baselines.tfidf_lr import _Constant, logistic_regression


def references(context):
    if context not in ("parent", "root", "both"):
        raise ValueError(context)
    return ("parent", "root") if context == "both" else (context,)


def input_pair(row, context):
    ref = "\n".join(f"{name.upper()}: {row[name + '_text']}" for name in references(context))
    return row["child_text"], ref


class MessageLogReg:
    def __init__(self, kind="tfidf", seed=18):
        self.kind, self.seed = kind, seed
        self.vectorizer = None
        self.encoder = None
        self.models = []

    def features(self, rows, context):
        blocks = []
        child = [r["child_text"] for r in rows]
        if self.kind == "tfidf":
            C = self.vectorizer.transform(child)
        else:
            C = self.encoder.encode(child)
        for ref in references(context):
            texts = [r[ref + "_text"] for r in rows]
            lengths = np.array([[len(c.split()) / max(1, len(r.split())) - 1] for c, r in zip(child, texts)])
            if self.kind == "tfidf":
                R = self.vectorizer.transform(texts)
                cosine = np.asarray(C.multiply(R).sum(axis=1))
                blocks.append(sparse.hstack([C.multiply(R), abs(C - R), sparse.csr_matrix(np.hstack([cosine, lengths]))]).tocsr())
            else:
                R = self.encoder.encode(texts)
                blocks.append(np.hstack([C, R, abs(C - R), C * R, (C * R).sum(axis=1, keepdims=True), lengths]))
        return sparse.hstack(blocks).tocsr() if self.kind == "tfidf" else np.hstack(blocks)

    def fit(self, rows, y, context):
        self.context = context
        if self.kind == "tfidf":
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True,
                                             token_pattern=r"(?u)\b\w[\w.,%]*\b")
            # Fit vocabulary/IDF on train text only, restricted to the input condition.
            self.vectorizer.fit([r["child_text"] for r in rows] +
                                [r[ref + "_text"] for r in rows for ref in references(context)])
        else:
            from rt_baselines.sbert import Encoder
            self.encoder = Encoder(device="cpu", batch_size=16)
        X = self.features(rows, context)
        self.models = []
        for k in range(y.shape[1]):
            truth = y[:, k].astype(int)
            model = _Constant(float(truth[0])) if len(set(truth)) == 1 else logistic_regression(1.0, "l2", self.seed).fit(X, truth)
            self.models.append(model)
        return self

    def predict(self, rows):
        X = self.features(rows, self.context)
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])


def frozen_scores(model, rows, context):
    from rt_baselines.chainlog import message_scores
    from rt_baselines.schema import item_from_dict
    from rumor_tracer.eval.fixed_split import LABELS
    records = model.predict([item_from_dict(r) for r in rows], context)
    reduced = message_scores(records)
    return np.array([[reduced[(model.name, context, r["chain_id"], r["hop"])]["scores"][label]
                      if reduced[(model.name, context, r["chain_id"], r["hop"])]["scores"][label] is not None
                      else np.nan for label in LABELS] for r in rows], dtype=float)
