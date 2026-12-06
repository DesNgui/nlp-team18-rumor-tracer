"""Scorer registry for POST /api/score.

A scorer takes the three texts of one hop and returns scores against the parent and the root,
in the team's prediction shape:

    {"parent": {"contradiction": p, "unsupported_addition": p, "omission": p},
     "root":   {"contradiction": p, "unsupported_addition": p, "omission": p}}

Values are in [0, 1] (or None if the scorer doesn't produce that label).

To add a baseline (Zhi Kai) or ClaimDriftNet (Ko Ko), write a function with the signature
below and register it:

    from rumor_tracer.api.scorers import register

    @register("sbert", description="Sentence-BERT cosine, thresholded")
    def sbert(root: str, parent: str, child: str) -> dict: ...

Heavy models should load lazily inside the function (or a cached helper) so the API starts fast.
"""
from __future__ import annotations

from typing import Callable

from rumor_tracer.api.textdiff import number_check

Scorer = Callable[[str, str, str], dict]
SCORERS: dict[str, dict] = {}


def register(name: str, description: str = "", kind: str = "model"):
    def deco(fn: Scorer) -> Scorer:
        SCORERS[name] = {"fn": fn, "description": description, "kind": kind}
        return fn
    return deco


def _numbers_vs(reference: str, child: str) -> dict:
    c = number_check(reference, child)
    if not c["reference_numbers"]:
        return {"contradiction": None, "unsupported_addition": 1.0 if c["new"] else 0.0, "omission": None}
    return {
        # a number was dropped AND a different one appeared: most often a changed figure
        "contradiction": 1.0 if (c["dropped"] and c["new"]) else 0.0,
        "unsupported_addition": 1.0 if c["new"] else 0.0,
        "omission": round(len(c["dropped"]) / len(c["reference_numbers"]), 3),
    }


@register("number_heuristic", kind="heuristic",
          description="Compares the numbers in each text. Not a trained model: a quick reference point only.")
def number_heuristic(root: str, parent: str, child: str) -> dict:
    return {"parent": _numbers_vs(parent, child), "root": _numbers_vs(root, child)}


def list_scorers() -> list[dict]:
    return [{"name": k, "description": v["description"], "kind": v["kind"]} for k, v in SCORERS.items()]


def run(name: str, root: str, parent: str, child: str) -> dict:
    if name not in SCORERS:
        raise KeyError(name)
    return SCORERS[name]["fn"](root, parent, child)
