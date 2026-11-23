"""Rumor Tracer API.

Reads data/sheet/ (made by `rumor_tracer import-sheet`) and serves it to the web app.
If webapp/dist exists (after `npm run build`), the built frontend is served at /.

    python -m rumor_tracer serve            # http://127.0.0.1:8000, docs at /docs
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rumor_tracer import paths
from rumor_tracer.api import scorers
from rumor_tracer.api.facts import chain_matrix, compare as fact_compare
from rumor_tracer.api.textdiff import number_check, similarity, word_diff
from rumor_tracer.sheet import FLAG_COLS, SHEET_DIR

WEB_DIST = paths.ROOT / "webapp" / "dist"
CHAIN_NAMES = {"A": "Chain A · human → AI", "B": "Chain B · AI only"}


# ---------------------------------------------------------------- data store

class Store:
    """Loads data/sheet/ and reloads it when the files change on disk."""

    def __init__(self, folder: Path = SHEET_DIR):
        self.folder = folder
        self._stamp = None
        self.sources: dict[str, dict] = {}
        self.hops: list[dict] = []
        self.report: dict = {}

    def _files(self):
        return [self.folder / "sources.csv", self.folder / "hops.jsonl", self.folder / "import_report.json"]

    def load(self):
        files = self._files()
        stamp = tuple(f.stat().st_mtime if f.exists() else 0 for f in files)
        if stamp == self._stamp:
            return self
        src, hops, rep = files
        self.sources = {}
        if src.exists():
            with open(src, encoding="utf-8") as f:
                self.sources = {r["seed_id"]: r for r in csv.DictReader(f)}
        self.hops = []
        if hops.exists():
            with open(hops, encoding="utf-8") as f:
                self.hops = [json.loads(line) for line in f if line.strip()]
        for h in self.hops:
            h["root_similarity"] = similarity(h["root_text"], h["child_text"])
            h["parent_similarity"] = similarity(h["parent_text"], h["child_text"])
            h["root_numbers"] = number_check(h["root_text"], h["child_text"])
            h["parent_numbers"] = number_check(h["parent_text"], h["child_text"])
        self.report = json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else {}
        self._stamp = stamp
        return self

    # helpers
    def chains_for(self, seed_id: str) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = defaultdict(list)
        for h in self.hops:
            if h["seed_id"] == seed_id:
                out[h["chain_label"]].append(h)
        for v in out.values():
            v.sort(key=lambda h: h["hop"])
        return dict(out)

    def hop(self, row_id: str) -> dict:
        for h in self.hops:
            if h["row_id"] == row_id:
                return h
        raise KeyError(row_id)


store = Store()


def _summary(h: dict) -> dict:
    """Light hop record for lists and graph nodes."""
    return {
        "row_id": h["row_id"], "chain_id": h["chain_id"], "chain_label": h["chain_label"], "hop": h["hop"],
        "author": h["author"], "model": h["model"], "model_version": h["model_version"],
        "child_text": h["child_text"], "child_words": h["child_words"], "words_vs_parent": h["words_vs_parent"],
        "root_similarity": h["root_similarity"], "parent_similarity": h["parent_similarity"],
        "number_retention": h["root_numbers"]["retention"],
        "new_numbers": h["root_numbers"]["new"],
        "labels": h["labels"], "parent_change": h["parent_change"], "root_change": h["root_change"],
        "status": h["status"],
    }


def _source(seed_id: str) -> dict:
    s = store.sources.get(seed_id)
    if not s:
        raise HTTPException(404, f"unknown seed {seed_id}")
    return {k: s.get(k, "") for k in ("seed_id", "assigned_to", "source_group", "source_url", "publisher",
                                      "title", "published_date", "root_text", "root_words")}


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 3) if xs else None


# ---------------------------------------------------------------- app

app = FastAPI(title="Rumor Tracer API", version="0.1.0",
              description="Telephone-game chains from the team sheet, for the evolution graph and claim inspector.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/api/meta")
def meta():
    store.load()
    models = sorted({(h["model"], h["model_version"]) for h in store.hops if h["author"] == "ai"})
    return {
        "report": store.report,
        "models": [{"model": m, "model_version": v} for m, v in models],
        "members": sorted({s["assigned_to"] for s in store.sources.values() if s.get("assigned_to")}),
        "source_groups": sorted({s["source_group"] for s in store.sources.values() if s.get("source_group")}),
        "flags": FLAG_COLS,
        "chain_names": CHAIN_NAMES,
        "scorers": scorers.list_scorers(),
    }


@app.get("/api/seeds")
def seeds(with_hops_only: bool = True):
    store.load()
    out = []
    for sid, s in sorted(store.sources.items()):
        chains = store.chains_for(sid)
        if with_hops_only and not chains:
            continue
        summary = {}
        for label, hs in chains.items():
            last = hs[-1]
            summary[label] = {
                "chain_id": last["chain_id"], "hops": len(hs),
                "final_root_similarity": last["root_similarity"],
                "final_number_retention": last["root_numbers"]["retention"],
                "root_changes_flagged": sum(h["root_change"] == 1 for h in hs),
                "hops_labelled": sum(h["root_change"] is not None for h in hs),
            }
        out.append({**_source(sid), "chains": summary})
    return out


@app.get("/api/seeds/{seed_id}")
def seed_detail(seed_id: str):
    store.load()
    src = _source(seed_id)
    chains = store.chains_for(seed_id)
    return {"source": src,
            "chains": {label: [_summary(h) for h in hs] for label, hs in sorted(chains.items())}}


@app.get("/api/seeds/{seed_id}/facts")
def seed_facts(seed_id: str):
    """Fact matrix: every fact in the original, followed through each hop of both chains."""
    store.load()
    src = _source(seed_id)
    chains = store.chains_for(seed_id)
    out = {"rows": [], "chains": {}}
    for label, hs in sorted(chains.items()):
        m = chain_matrix(src["root_text"], hs)
        out["rows"] = m["rows"]
        out["chains"][label] = m["cols"]
    if not chains:
        out["rows"] = chain_matrix(src["root_text"], [])["rows"]
    return out


@app.get("/api/chains/{chain_id}/graph")
def chain_graph(chain_id: str):
    """Nodes (root + hops) and edges (one transmission each), ready for a graph view."""
    store.load()
    hs = sorted((h for h in store.hops if h["chain_id"] == chain_id), key=lambda h: h["hop"])
    if not hs:
        raise HTTPException(404, f"unknown chain {chain_id}")
    src = _source(hs[0]["seed_id"])
    nodes = [{"id": f"{chain_id}_root", "hop": 0, "kind": "root", "text": src["root_text"],
              "words": len(src["root_text"].split())}]
    nodes += [{"id": h["row_id"], "kind": h["author"], **_summary(h)} for h in hs]
    edges = [{"id": f"e_{a['id']}_{b['id']}", "source": a["id"], "target": b["id"],
              "label": b.get("model", ""), "parent_change": b.get("parent_change")}
             for a, b in zip(nodes, nodes[1:])]
    return {"chain_id": chain_id, "seed_id": hs[0]["seed_id"], "chain_label": hs[0]["chain_label"],
            "nodes": nodes, "edges": edges}


@app.get("/api/hops/{row_id}")
def hop_detail(row_id: str):
    """Everything the inspector shows for one hop."""
    store.load()
    try:
        h = store.hop(row_id)
    except KeyError:
        raise HTTPException(404, f"unknown hop {row_id}")
    return {
        **_summary(h),
        "seed_id": h["seed_id"], "chain_type": h["chain_type"], "prompt_id": h["prompt_id"],
        "prompt_template": h["prompt_template"], "notes": h["notes"],
        "root_text": h["root_text"], "parent_text": h["parent_text"],
        "diff_vs_parent": word_diff(h["parent_text"], h["child_text"]),
        "diff_vs_root": word_diff(h["root_text"], h["child_text"]),
        "numbers_vs_parent": h["parent_numbers"],
        "numbers_vs_root": h["root_numbers"],
        "facts_vs_parent": fact_compare(h["parent_text"], h["child_text"]),
        "facts_vs_root": fact_compare(h["root_text"], h["child_text"]),
        "claims": None,  # filled once Esther's claim splits land in data/claims/
    }


@app.get("/api/stats")
def stats():
    """Averages by chain (A/B) and hop, and by model, for the charts page."""
    store.load()
    by_hop: dict[tuple, list] = defaultdict(list)
    by_model: dict[str, list] = defaultdict(list)
    for h in store.hops:
        by_hop[(h["chain_label"], h["hop"])].append(h)
        if h["author"] == "ai":
            by_model[h["model"]].append(h)

    def agg(hs):
        labelled = [h for h in hs if all(h["labels"][f] is not None for f in FLAG_COLS)]
        return {
            "n": len(hs),
            "words": _avg([h["child_words"] for h in hs]),
            "words_vs_parent": _avg([h["words_vs_parent"] for h in hs]),
            "root_similarity": _avg([h["root_similarity"] for h in hs]),
            "parent_similarity": _avg([h["parent_similarity"] for h in hs]),
            "number_retention": _avg([h["root_numbers"]["retention"] for h in hs]),
            "new_numbers_rate": _avg([1.0 if h["root_numbers"]["new"] else 0.0 for h in hs]),
            "n_labelled": len(labelled),
            "flag_rates": {f: _avg([h["labels"][f] for h in labelled]) for f in FLAG_COLS} if labelled else None,
        }

    return {
        "by_hop": [{"chain_label": c, "hop": hop, **agg(hs)} for (c, hop), hs in sorted(by_hop.items())],
        "by_model": [{"model": m, **agg(hs)} for m, hs in sorted(by_model.items())],
    }


@app.get("/api/export/standard.jsonl", response_class=PlainTextResponse)
def export_standard():
    """All hops in the team's standardized input schema (one JSON object per line)."""
    store.load()
    keys = ("seed_id", "chain_id", "hop", "root_text", "parent_text", "child_text", "chain_type")
    return "\n".join(json.dumps({k: h[k] for k in keys}, ensure_ascii=False) for h in store.hops) + "\n"


class ScoreIn(BaseModel):
    root_text: str
    parent_text: str
    child_text: str
    scorer: str = "number_heuristic"


@app.post("/api/score")
def score(body: ScoreIn):
    try:
        result = scorers.run(body.scorer, body.root_text, body.parent_text, body.child_text)
    except KeyError:
        raise HTTPException(404, f"unknown scorer {body.scorer}; see /api/meta")
    return {"scorer": body.scorer, **result}


@app.get("/api/hops/{row_id}/score")
def score_hop(row_id: str, scorer: str = "number_heuristic"):
    store.load()
    try:
        h = store.hop(row_id)
    except KeyError:
        raise HTTPException(404, f"unknown hop {row_id}")
    return score(ScoreIn(root_text=h["root_text"], parent_text=h["parent_text"],
                         child_text=h["child_text"], scorer=scorer))


# ---------------------------------------------------------------- frontend

if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = WEB_DIST / path
        return FileResponse(f if path and f.is_file() else WEB_DIST / "index.html")
