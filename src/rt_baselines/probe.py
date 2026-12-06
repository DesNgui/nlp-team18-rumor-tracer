"""Claim-only probe: a standing check that the training data does not give labels away.

A TF-IDF + LR model is trained on the child claim ALONE (no parent, no root). If it scores well, the labels can be
guessed from the wording of the edits (Gururangan et al. 2018; Falsesum, NAACL 2022), and scores on that data
overstate what the real models learn. Compare it with the chance level: always flagging a label at its base rate
gives an F1 equal to that base rate, so chance macro-F1 = mean positive rate over the four labels.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .evaluate import evaluate
from .schema import LABEL_KEY, LABELS, Item, make_record
from .tfidf_lr import TOKEN_PATTERN, _Constant, logistic_regression


def _rows(items: list[Item], gold: dict):
    texts, ys, keep = [], [], []
    for it in items:
        for c in it.child_claims:
            g = gold.get((it.chain_id, it.hop, c.claim_id))
            if g is not None:
                texts.append(c.text)
                ys.append([g[l] for l in LABELS])
                keep.append((it, c))
    return texts, np.array(ys, dtype=int).reshape(-1, len(LABELS)), keep


def claim_only_probe(train_items: list[Item], train_gold: dict, eval_items: list[Item], eval_gold: dict,
                     n_boot: int = 2000, seed: int = 18) -> dict:
    """Metrics dict (as from evaluate) for the claim-only model, plus "chance_macro_f1"."""
    Xtr, Ytr, _ = _rows(train_items, train_gold)
    Xev, Yev, keep = _rows(eval_items, eval_gold)
    if not len(Xtr) or not len(Xev):
        raise ValueError("no gold-labelled claims to probe")
    vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=TOKEN_PATTERN, sublinear_tf=True).fit(Xtr)
    A, B = vec.transform(Xtr), vec.transform(Xev)
    probs = {}
    for k, l in enumerate(LABELS):
        y = Ytr[:, k]
        clf = _Constant(float(y[0])) if y.min() == y.max() else logistic_regression(3.0, "l1", seed).fit(A, y)
        probs[l] = clf.predict_proba(B)[:, 1]
    per_item: dict = {}
    for n, (it, c) in enumerate(keep):
        entry = {"claim_id": c.claim_id, "child_claim": c.text, "parent": {}, "root": {}}
        for l in LABELS:
            ref, kind = LABEL_KEY[l]
            entry[ref][kind] = float(probs[l][n])
        per_item.setdefault((it.chain_id, it.hop), (it, []))[1].append(entry)
    records = [make_record(it, "claim_only_probe", "v1", "claim_only", cl) for it, cl in per_item.values()]
    result = evaluate(records, eval_gold, n_boot=n_boot, seed=seed)[0]
    result["chance_macro_f1"] = round(float(Yev.mean(axis=0).mean()), 4)
    return result
