"""Model names -> classes. Imports are lazy so the TF-IDF baseline runs without torch installed."""
from __future__ import annotations

MODELS = {
    "tfidf_lr": ("rt_baselines.tfidf_lr", "TfidfLR"),
    "sbert_cosine": ("rt_baselines.sbert", "SbertCosine"),
    "sbert_lr": ("rt_baselines.sbert", "SbertLR"),
    "nli_zeroshot": ("rt_baselines.nli", "ZeroShotNLI"),
    "alignscore": ("rt_baselines.alignscore", "AlignScoreBaseline"),
}


def get_class(name: str):
    if name not in MODELS:
        raise SystemExit(f"unknown model {name!r}. Choose from: {', '.join(MODELS)}")
    import importlib
    module, cls = MODELS[name]
    return getattr(importlib.import_module(module), cls)


def build(name: str, **kwargs):
    return get_class(name)(**{k: v for k, v in kwargs.items() if v is not None})
