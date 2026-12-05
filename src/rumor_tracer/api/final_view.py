"""Ko Ko's fixed-split work, read for the web app (all from committed files, no models run here).

- data/review/annotation_corrections.json   the 13 corrected flags on 7 messages, with reasons and quoted evidence
- data/splits/family_splits.json            the frozen train / dev / test assignment of the 50 passages
- data/claims/aligned_{split}.jsonl         Qwen claims of every retelling, each with its 3 closest claims in the
                                            previous message and in the original (SBERT similarity) and 4 mismatch checks
- data/claims/messages.jsonl, required_claims.jsonl
                                            the original's claims and which of them are key ("required") claims
- report/results/review-workload/{dev,test}_scores.jsonl
                                            ClaimDriftNet V7 (seven-family average) warning ranks, dev and test only
- report/results/...                        the numbers for the Results tab

Closeness is never a verdict: the alignment files say so ("matching_is_support": false), and so does every label here.
V7's yes/no cutoffs were not committed, so the app shows its warning ranks and its review queue, built exactly as
scripts/evaluate_review_workload.py builds it.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from rumor_tracer.paths import ROOT

DATA = ROOT / "data"
RESULTS = ROOT / "report" / "results"
FLAGS4 = ("parent_contradiction", "parent_addition", "root_contradiction", "root_addition")
SPLITS = ("train", "dev", "test")
FEATURES = ("numbers", "dates", "negation", "hedging")   # order of align.claims.factual_features
REVIEW_BUDGET = 0.2                                       # the report's primary queue: 20% of a split


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else None


def _md_table(text: str, header_has: str) -> list[list[str]]:
    """Rows of the first Markdown table whose header contains `header_has` (header and rule excluded)."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("|") and header_has in line:
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip().strip("*") for c in row.strip("|").split("|")])
            return rows
    return []


def _num(s: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", s or "")
    return float(m.group(0)) if m and "—" not in s else None


class FinalStore:
    """Loaded once, reloaded when any source file changes."""

    def __init__(self, root: Path = ROOT):
        self.root = root
        self._stamp = None
        self._lock = threading.Lock()

    def _files(self) -> list[Path]:
        d = self.root / "data"
        r = self.root / "report" / "results"
        return [d / "review/annotation_corrections.json", d / "splits/family_splits.json",
                *[d / f"claims/aligned_{s}.jsonl" for s in SPLITS], d / "claims/messages.jsonl",
                d / "claims/required_claims.jsonl", r / "review-workload/dev_scores.jsonl",
                r / "review-workload/test_scores.jsonl"]

    def load(self) -> "FinalStore":
        stamp = tuple(f.stat().st_mtime if f.exists() else 0 for f in self._files())
        if stamp == self._stamp:
            return self
        with self._lock:
            if stamp == self._stamp:
                return self
            d = self.root / "data"
            corr = _json(d / "review/annotation_corrections.json") or {}
            corrections: dict[str, list] = {}
            for c in corr.get("corrections", []):
                corrections.setdefault(c["row_id"], []).append(c)
            fam = _json(d / "splits/family_splits.json") or {}
            split_of = {seed: s for s, seeds in fam.items() if s in SPLITS for seed in seeds}

            claims = {r["row_id"]: r for s in SPLITS for r in _jsonl(d / f"claims/aligned_{s}.jsonl")}
            required = {}
            for r in _jsonl(d / "claims/required_claims.jsonl"):
                for seed in r.get("seed_ids", []):
                    required[seed] = (set(r["required_claim_ids"]), r.get("selection_reasons", {}))
            root_claims = {}
            for m in _jsonl(d / "claims/messages.jsonl"):
                for alias in m.get("aliases", []):
                    if alias.endswith(":root"):
                        seed = alias.split(":")[0]
                        keys, reasons = required.get(seed, (set(), {}))
                        root_claims[seed] = [{"claim_id": c["claim_id"], "text": c["text"], "key": c["claim_id"] in keys,
                                              "why": reasons.get(c["claim_id"], [])} for c in m["claims"]]

            v7 = {}
            for split in ("dev", "test"):
                rows = _jsonl(self.root / f"report/results/review-workload/{split}_scores.jsonl")
                if not rows:
                    continue
                slots = round(len(rows) * REVIEW_BUDGET)
                # the report's queue: highest of the four warning ranks first, ties by message ID
                order = sorted(rows, key=lambda r: (-max(r["V7"]), r["row_id"]))
                pos = {r["row_id"]: i + 1 for i, r in enumerate(order)}
                for r in rows:
                    v7[r["row_id"]] = {"split": split, "ranks": dict(zip(FLAGS4, r["V7"])), "max": max(r["V7"]),
                                       "queue_position": pos[r["row_id"]], "queue_size": len(rows),
                                       "queue_slots": slots, "in_queue": pos[r["row_id"]] <= slots}
            self.corrections, self.split_of, self.claims = corrections, split_of, claims
            self.root_claims, self.v7, self._stamp = root_claims, v7, stamp
        return self

    # ------------------------------------------------------------ per hop / per passage

    def priority(self, row_id: str) -> float | None:
        """V7 review priority in [0, 1]: 1 = first in its split's queue, 0 = last. None outside dev/test.
        Spreads hops evenly, unlike the raw maximum rank, which sits near 1 for most messages."""
        v = self.v7.get(row_id)
        if not v:
            return None
        return round(1 - (v["queue_position"] - 1) / max(1, v["queue_size"] - 1), 4)

    def hop(self, row_id: str, seed_id: str) -> dict:
        """Split, corrections, claims (with closest matches) and V7 for one retelling."""
        a = self.claims.get(row_id)
        claims = None
        if a:
            claims = [{
                "claim_id": c["claim_id"], "text": c["text"], "evidence": c.get("evidence"),
                **{f"{ref}_matches": [{"claim_id": m["claim_id"], "text": m["text"],
                                       "similarity": round(float(m["similarity"]), 3)} for m in c.get(f"{ref}_candidates", [])]
                   for ref in ("parent", "root")},
                **{f"{ref}_mismatch": [FEATURES[i] for i, v in enumerate(c.get(f"{ref}_features", [])) if v]
                   for ref in ("parent", "root")},
            } for c in a["claims"]]
        return {"split": self.split_of.get(seed_id), "corrections": self.corrections.get(row_id, []),
                "claims": claims, "v7": self.v7.get(row_id)}

    def key_claims(self, seed_id: str, hops: list[dict]) -> dict:
        """Key claims of the original (rows) followed through each hop (columns) by closest match.

        A cell is the highest similarity of any of the hop's claims whose 3 closest original claims include this key
        claim, or null when none does. It shows where a key claim's content fades; it is not a preserved verdict."""
        rows = [c for c in self.root_claims.get(seed_id, []) if c["key"]]
        cols = []
        for h in hops:
            a = self.claims.get(h["row_id"])
            best: dict[str, float] = {}
            for c in (a or {}).get("claims", []):
                for m in c.get("root_candidates", []):
                    best[m["claim_id"]] = max(best.get(m["claim_id"], 0.0), float(m["similarity"]))
            cols.append({"row_id": h["row_id"], "hop": h["hop"], "chain_label": h["chain_label"],
                         "cells": [round(best[r["claim_id"]], 3) if r["claim_id"] in best else None for r in rows]
                         if a else None})
        return {"rows": [{"claim_id": r["claim_id"], "text": r["text"], "why": r["why"]} for r in rows], "cols": cols}

    # ------------------------------------------------------------ results tab

    def results(self, test_labels: dict[str, bool]) -> dict:
        r = self.root / "report" / "results"
        out: dict = {"available": (r / "claimdriftnet-v7/test.json").exists()}
        if not out["available"]:
            return out

        # 1. test F1 by version: V1-V6 and baselines from the progress table, V7 variants from test.json
        versions = []
        prog = (r / "claimdriftnet_progress.md")
        if prog.exists():
            for row in _md_table(prog.read_text(encoding="utf-8-sig"), "Test F1"):
                if len(row) >= 3:
                    versions.append({"name": row[0], "dev_f1": _num(row[1]), "test_f1": _num(row[2]),
                                     "kind": "baseline" if row[0].lower().startswith("baseline") else "claimdriftnet"})
        t7 = _json(r / "claimdriftnet-v7/test.json") or {}
        d7 = _json(r / "claimdriftnet-v7/development.json") or {}
        for key, name in (("expanded_rank", "V7 seven-family average"), ("median_rank", "V7 seven-family median"),
                          ("stacked", "V7 learned combiner")):
            if key in t7:
                versions.append({"name": name, "dev_f1": d7.get(key, {}).get("macro_f1"),
                                 "test_f1": t7[key]["macro_f1"], "kind": "claimdriftnet", "primary": key == "expanded_rank"})
        report_md = self.root / "report" / "ClaimDriftNet.md"
        if report_md.exists():
            m = re.search(r"Best individual archived DeBERTa baseline([^|]*)\|\s*([\d.]+)", report_md.read_text(encoding="utf-8-sig"))
            if m:
                versions.append({"name": "Best single baseline: fine-tuned DeBERTa" + m.group(1).rstrip(),
                                 "dev_f1": None, "test_f1": float(m.group(2)), "kind": "baseline"})
        out["versions"] = versions
        out["v7_flags"] = t7.get("expanded_rank", {}).get("flags")
        out["v7_without_hop4"] = t7.get("expanded_rank", {}).get("without_hop4")

        # 2. review workload: drifted messages found against messages reviewed (test, max of the four ranks)
        rows = _jsonl(r / "review-workload/test_scores.jsonl")
        if rows and test_labels:
            positives = sum(test_labels.get(x["row_id"], False) for x in rows)
            curve = {"n": len(rows), "positives": positives}
            for v in ("V6", "V7"):
                order = sorted(rows, key=lambda x: (-max(x[v]), x["row_id"]))
                caught, pts = 0, [0]
                for x in order:
                    caught += bool(test_labels.get(x["row_id"], False))
                    pts.append(caught)
                curve[v] = pts
            out["workload"] = curve
        out["workload_budgets"] = (_json(r / "review-workload/results.json") or {}).get("test")

        # 3. does the second reference help? paired differences (both minus one), later hops
        paired = []
        p7 = _json(r / "claimdriftnet-v7/paired.json") or {}
        if "attention_vs_attention_separate" in p7:
            x = p7["attention_vs_attention_separate"]
            paired.append({"label": "V7 attention: both references vs judged reference only", "group": "ClaimDriftNet",
                           "difference": x["difference"], "ci95": x["difference_ci95"], "messages": x["messages"]})
        for x in _json(r / "fixed-split-v1/context_comparisons.json") or []:
            which = "previous" if x["single_context"] == "parent" else "original"
            paired.append({"label": f"{x['model']}: {which}-message flags, both vs {which} only", "group": "Baselines",
                           "model": x["model"], "single_context": x["single_context"],
                           "difference": x["difference"], "ci95": x["difference_ci95"], "messages": x["messages"]})
        out["paired"] = paired
        ex = _json(r / "claimdriftnet-v7/exploratory_comparison.json")
        if ex:
            out["v7_vs_v6"] = {"difference": ex["difference"], "ci95": ex["difference_ci95"]}

        # 4. dataset facts
        manifest = _json(self.root / "data/splits/split_manifest.json") or {}
        out["split"] = {s: len(v) for s, v in (_json(self.root / "data/splits/family_splits.json") or {}).items()}
        out["split_manifest"] = {k: manifest[k] for k in ("counts",) if k in manifest}
        out["corrections"] = {"messages": len(self.corrections),
                              "flags": sum(len(v) for v in self.corrections.values())}
        return out


store = FinalStore()
