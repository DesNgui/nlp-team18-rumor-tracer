"""Baseline 4: zero-shot NLI (DeBERTa-v3). AlignScore is in alignscore.py.

nli_zeroshot: premise = the reference message, hypothesis = the child claim.
    contradiction        = P(contradiction)
    unsupported_addition = P(neutral)           (the reference neither supports nor rules out the claim)
    omitted (per reference claim) = 1 - P(entailment) with premise = the child message.
The label order differs between NLI checkpoints, so it is read from the model config at run time.

Default model: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (about 740 MB; GPU recommended for the full dataset).
For a quick laptop test: cross-encoder/nli-deberta-v3-xsmall.
"""
from __future__ import annotations

import numpy as np

from .base import Baseline, best_f1_threshold, claim_targets, omission_targets, reference_for_label, refs_in
from .schema import LABEL_KEY, LABELS, Item, make_record

DEFAULT_NLI = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


class ZeroShotNLI(Baseline):
    name = "nli_zeroshot"
    version = "v1"
    needs_training = False

    def __init__(self, model_name: str = DEFAULT_NLI, device: str | None = None, batch_size: int = 16,
                 max_length: int = 512, revision: str | None = None):
        super().__init__()
        self.model_name, self.device, self.batch_size, self.max_length = model_name, device, batch_size, max_length
        self._tok = self._model = None
        self._order: list[int] | None = None     # indices of [entailment, neutral, contradiction]
        self._cache: dict = {}
        self.revision = revision

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_tok=None, _model=None, _order=None, _cache={})
        return state

    def describe(self) -> dict:
        return {"model": self.name, "version": self.version, "checkpoint": self.model_name,
                "max_length": self.max_length}

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        revision = getattr(self, 'revision', None)
        self._tok = AutoTokenizer.from_pretrained(self.model_name, revision=revision)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name, revision=revision).eval()
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            # Some checkpoints (e.g. MoritzLaurer/*) are stored in float16 and transformers 5 keeps that dtype.
            # float16 maths on a CPU is about 10x slower, so convert to float32 (same predictions).
            self._model = self._model.float()
        self._model.to(self.device)
        names = {i: str(n).lower() for i, n in self._model.config.id2label.items()}
        order = []
        for want in ("entail", "neutral", "contra"):
            hits = [i for i, n in names.items() if n.startswith(want)]
            if len(hits) != 1:
                raise ValueError(f"{self.model_name}: cannot find a '{want}' label in id2label={names}")
            order.append(hits[0])
        self._order = order

    def probs(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        """n x 3 array of [P(entailment), P(neutral), P(contradiction)]."""
        import torch
        self._load()
        pairs = list(zip(premises, hypotheses))
        todo = [p for p in dict.fromkeys(pairs) if p not in self._cache]
        for s in range(0, len(todo), self.batch_size):
            batch = todo[s:s + self.batch_size]
            enc = self._tok([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                            max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                p = torch.softmax(self._model(**enc).logits.float(), dim=-1).cpu().numpy()[:, self._order]
            self._cache.update(zip(batch, p))
        return np.stack([self._cache[p] for p in pairs]) if pairs else np.zeros((0, 3))

    def _claims(self, it: Item, context: str) -> list[dict]:
        per_ref = {}
        for ref in {reference_for_label(l, context) for l in LABELS}:
            per_ref[ref] = self.probs([it.reference_text(ref)] * len(it.child_claims), [c.text for c in it.child_claims])
        claims = []
        for j, c in enumerate(it.child_claims):
            entry = {"claim_id": c.claim_id, "child_claim": c.text, "parent": {}, "root": {}}
            for label in LABELS:
                ref, kind = LABEL_KEY[label]
                p = per_ref[reference_for_label(label, context)][j]
                entry[ref][kind] = round(float(p[2] if kind == "contradiction" else p[1]), 4)
            claims.append(entry)
        return claims

    def _omissions(self, it: Item, context: str) -> list[dict]:
        out = []
        for ref in refs_in(context):
            refs = it.reference_claims(ref)
            p = self.probs([it.child_text] * len(refs), [r.text for r in refs])
            out += [{"reference_type": ref, "reference_claim_id": rc.claim_id, "reference_claim": rc.text,
                     "omitted": round(float(1 - pr[0]), 4)} for rc, pr in zip(refs, p)]
        return out

    def fit(self, items, claim_gold, omission_gold=None):
        """No training. With gold labels, tunes one decision threshold per label (use dev data, not test)."""
        rows, Y = claim_targets(items, claim_gold)
        if rows:
            per_item = {i: self._claims(items[i], "both") for i in {i for i, _ in rows}}
            for k, label in enumerate(LABELS):
                ref, kind = LABEL_KEY[label]
                self.thresholds[label] = best_f1_threshold([per_item[i][j][ref][kind] for i, j in rows], Y[:, k])
        if omission_gold:
            scores, ys = [], []
            for i, ref, j, g in omission_targets(items, omission_gold):
                it = items[i]
                scores.append(float(1 - self.probs([it.child_text], [it.reference_claims(ref)[j].text])[0][0]))
                ys.append(g)
            self.thresholds["omitted"] = best_f1_threshold(scores, ys)
        return self

    def predict(self, items, context):
        out = []
        for it in items:
            th = {label: self.thresholds.get(label, 0.5) for label in LABELS}
            th["omitted"] = self.thresholds.get("omitted", 0.5)
            out.append(make_record(it, self.name, self.version, context, self._claims(it, context),
                                   self._omissions(it, context), th))
        return out
