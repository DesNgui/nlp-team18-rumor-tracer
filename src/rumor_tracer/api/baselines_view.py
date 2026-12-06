"""Baseline scores for the web app.

Two sources:
- a scored run: `rumor_tracer score --run <name>` writes runs/<name>/preds.jsonl. The newest run (or the one named
  by the RT_BASELINE_RUN environment variable) is read once and reloaded when the file changes.
- live scoring for text a visitor submits, with the learned CPU baselines saved in runs/models/ by
  `rumor_tracer train` or `score` (TF-IDF + LR, SBERT cosine, SBERT + LR).

Message scores use rt_baselines.chainlog.message_scores, the same reduction the evaluation uses: a message's score
is its highest sentence score (or the highest "dropped" score over the reference's sentences for omission).
The decision thresholds shown are each model's own, tuned on its synthetic training data, never on the team flags.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from rumor_tracer.paths import RUNS

MODELS_DIR = RUNS / "models"
LIVE_MODELS = ("tfidf_lr", "sbert_cosine", "sbert_lr")
NAMES = {
    "tfidf_lr": "TF-IDF + LR",
    "sbert_cosine": "SBERT cosine",
    "sbert_lr": "SBERT + LR",
    "nli_zeroshot": "DeBERTa NLI",
    "alignscore": "AlignScore",
}
CONTEXTS = ("both", "parent", "root")


def display_name(model: str) -> str:
    if model in NAMES:
        return NAMES[model]
    if model.startswith("nli_"):
        return "NLI " + model[4:].replace("DeBERTa-v3-", "DeBERTa-v3 ").replace("-mnli-fever-anli", "")
    return model.replace("_", " ")


def _reduce(records: list[dict]) -> dict:
    """{(chain_id, hop): {model: {context: {"scores": {...}, "thresholds": {...}}}}}"""
    from rt_baselines.chainlog import message_scores
    out: dict = {}
    for (model, context, chain_id, hop), v in message_scores(records).items():
        out.setdefault((chain_id, hop), {}).setdefault(model, {})[context] = {
            "scores": {k: (None if s is None else round(float(s), 4)) for k, s in v["scores"].items()},
            "thresholds": {k: round(float(t), 4) for k, t in v["thresholds"].items()},
        }
    return out


class RunStore:
    """The newest scored run (or RT_BASELINE_RUN), reloaded when its preds.jsonl changes."""

    def __init__(self, runs: Path = RUNS):
        self.runs = runs
        self._stamp = None
        self.run: str | None = None
        self.by_hop: dict = {}
        self.models: list[str] = []
        self.metrics: dict | None = None

    def _pick(self) -> Path | None:
        named = os.environ.get("RT_BASELINE_RUN")
        if named:
            p = self.runs / named / "preds.jsonl"
            return p if p.exists() else None
        found = sorted(self.runs.glob("*/preds.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        return found[0] if found else None

    def load(self) -> "RunStore":
        p = self._pick()
        metrics = p.parent / "metrics.json" if p else None
        stamp = (str(p), p.stat().st_mtime if p else 0,
                 metrics.stat().st_mtime if metrics and metrics.exists() else 0)
        if stamp == self._stamp:
            return self
        self._stamp = stamp
        self.run, self.by_hop, self.models, self.metrics = None, {}, [], None
        if not p:
            return self
        with open(p, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        self.run = p.parent.name
        self.by_hop = _reduce(records)
        self.models = sorted({r["model"] for r in records}, key=lambda m: (list(NAMES).index(m) if m in NAMES else 99, m))
        if metrics and metrics.exists():
            try:
                self.metrics = json.loads(metrics.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.metrics = None
        return self

    def for_hop(self, chain_id: str, hop: int) -> dict | None:
        return self.by_hop.get((chain_id, int(hop)))

    def summary(self) -> dict | None:
        """Run name, models, and mean AUROC per model and context when `rumor_tracer eval` has run."""
        if not self.run:
            return None
        auroc = []
        for m in (self.metrics or {}).get("metrics", []) if isinstance(self.metrics, dict) else []:
            if "mean_auroc" in m and m.get("context") in CONTEXTS:
                auroc.append({"model": m["model"], "name": display_name(m["model"]), "context": m["context"],
                              "mean_auroc": m.get("mean_auroc"), "ci95": m.get("mean_auroc_ci95"),
                              "macro_f1": m.get("macro_f1")})
        return {"run": self.run, "models": [{"model": m, "name": display_name(m)} for m in self.models],
                "auroc": auroc}


# ---------------------------------------------------------------- live scoring

_lock = threading.Lock()
_live: list | None = None


def live_models() -> list:
    """The saved CPU baselines (loaded once). Empty when none have been trained yet."""
    global _live
    with _lock:
        if _live is None:
            from rt_baselines.base import Baseline
            _live = []
            for name in LIVE_MODELS:
                p = MODELS_DIR / f"{name}.pkl"
                if p.exists():
                    _live.append(Baseline.load(str(p)))  # files written by `rumor_tracer train` on this machine
        return _live


def live_available() -> list[str]:
    return [n for n in LIVE_MODELS if (MODELS_DIR / f"{n}.pkl").exists()]


def score_chain(root: str, hops: list[str]) -> dict:
    """Score a submitted chain: {hop: {model: {context: {scores, thresholds}}}}."""
    from rt_baselines.schema import item_from_dict
    models = live_models()
    if not models:
        return {}
    items, parent = [], root
    for i, text in enumerate(hops, 1):
        items.append(item_from_dict({"seed_id": "submitted", "chain_id": "submitted", "hop": i, "root_text": root,
                                     "parent_text": parent, "child_text": text, "chain_type": "ai_ai"}))
        parent = text
    records = []
    for m in models:
        records += m.predict_all(items, CONTEXTS)
    return {hop: v for (_, hop), v in _reduce(records).items()}
