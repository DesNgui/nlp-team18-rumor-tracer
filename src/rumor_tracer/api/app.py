"""Rumor Tracer API.

Reads data/sheet/ (made by `rumor_tracer import-sheet`) and serves it to the web app.
If webapp/dist exists (after `npm run build`), the built frontend is served at /.

    python -m rumor_tracer serve            # http://127.0.0.1:8000, docs at /docs
"""
from __future__ import annotations

import csv
import json
import threading
from collections import defaultdict
from pathlib import Path
from statistics import mean

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rumor_tracer import paths
from rumor_tracer.api import baselines_view, final_view, scorers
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
        self._lock = threading.Lock()
        self.sources: dict[str, dict] = {}
        self.hops: list[dict] = []
        self.report: dict = {}

    def _files(self):
        return [self.folder / "sources.csv", self.folder / "hops.jsonl", self.folder / "import_report.json"]

    def load(self):
        """Reload when the files change. Thread-safe: FastAPI runs requests in a thread pool and the page asks for
        several endpoints at once, so two loads must never interleave (one could read hops before root_similarity
        was added: KeyError on a fresh server). The new data is built in locals and swapped in at the end."""
        files = self._files()
        stamp = tuple(f.stat().st_mtime if f.exists() else 0 for f in files)
        if stamp == self._stamp:
            return self
        with self._lock:
            if stamp == self._stamp:          # another request finished the reload while we waited
                return self
            src, hops_file, rep = files
            sources = {}
            if src.exists():
                with open(src, encoding="utf-8") as f:
                    sources = {r["seed_id"]: r for r in csv.DictReader(f)}
            hops = []
            if hops_file.exists():
                with open(hops_file, encoding="utf-8") as f:
                    hops = [json.loads(line) for line in f if line.strip()]
            for h in hops:
                h["root_similarity"] = similarity(h["root_text"], h["child_text"])
                h["parent_similarity"] = similarity(h["parent_text"], h["child_text"])
                h["root_numbers"] = number_check(h["root_text"], h["child_text"])
                h["parent_numbers"] = number_check(h["parent_text"], h["child_text"])
            report = json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else {}
            self.sources, self.hops, self.report = sources, hops, report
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
runs = baselines_view.RunStore()

KINDS = ("contradiction", "addition", "omission")
STATUS_ORDER = ("new", "inherited", "corrected", "faithful")


def _status(p, r):
    """Change status from one parent flag and one root flag (report, Section 3).
    new: changed at this hop and still off the original; inherited: carried from an earlier hop;
    corrected: this hop restored the original; faithful: no change against either reference."""
    if p not in (0, 1) or r not in (0, 1):
        return None
    if p and r:
        return "new"
    if p:
        return "corrected"
    if r:
        return "inherited"
    return "faithful"


def change_status(labels: dict) -> dict:
    """{"overall": status, "by_kind": {kind: status}}. Overall takes the first of new > inherited > corrected."""
    by_kind = {k: _status(labels.get(f"parent_{k}"), labels.get(f"root_{k}")) for k in KINDS}
    known = [s for s in by_kind.values() if s]
    overall = next((s for s in STATUS_ORDER if s in known), None) if len(known) == len(KINDS) else None
    return {"overall": overall, "by_kind": by_kind}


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
        "status": h["status"], "change": change_status(h["labels"]),
        # Ko Ko's fixed-split work: V7 review priority (dev/test only) and whether a flag was corrected
        "v7_max": final_view.store.priority(h["row_id"]),
        "corrected": h["row_id"] in final_view.store.corrections,
    }


def _source(seed_id: str) -> dict:
    s = store.sources.get(seed_id)
    if not s:
        raise HTTPException(404, f"unknown seed {seed_id}")
    out = {k: s.get(k, "") for k in ("seed_id", "assigned_to", "source_group", "source_url", "publisher",
                                     "title", "published_date", "root_text", "root_words")}
    out["split"] = final_view.store.split_of.get(seed_id)
    return out


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 3) if xs else None


# ---------------------------------------------------------------- app

app = FastAPI(title="Rumor Tracer API", version="0.1.0",
              description="Telephone-game chains from the team sheet, for the evolution graph and claim inspector.")
@app.on_event("startup")
def _warm_models():
    """Load the CPU baselines in the background, so the first submitted chain doesn't wait for them."""
    import threading

    def warm():
        try:  # scoring a tiny chain also loads the sentence encoder the SBERT models need
            baselines_view.score_chain("The council approved 12 parks in 2026.", ["The council approved 12 parks."])
        except Exception:  # noqa: BLE001  warming is best effort; /api/analyze reports real failures
            pass

    threading.Thread(target=warm, daemon=True).start()


app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def _load_final(request, call_next):
    """Ko Ko's committed results are read once and reloaded when they change (cheap stat check per request)."""
    if request.url.path.startswith("/api/"):
        final_view.store.load()
    return await call_next(request)


@app.get("/api/meta")
def meta():
    store.load()
    fv = final_view.store
    models = sorted({(h["model"], h["model_version"]) for h in store.hops if h["author"] == "ai"})
    return {
        "report": store.report,
        "models": [{"model": m, "model_version": v} for m, v in models],
        "members": sorted({s["assigned_to"] for s in store.sources.values() if s.get("assigned_to")}),
        "source_groups": sorted({s["source_group"] for s in store.sources.values() if s.get("source_group")}),
        "flags": FLAG_COLS,
        "chain_names": CHAIN_NAMES,
        "scorers": scorers.list_scorers(),
        "baselines": runs.load().summary(),
        "live_models": [{"model": m, "name": baselines_view.display_name(m)}
                        for m in baselines_view.live_available()],
        "final": {
            "split": {s: sum(v == s for v in fv.split_of.values()) for s in final_view.SPLITS},
            "corrections": {"messages": len(fv.corrections), "flags": sum(len(v) for v in fv.corrections.values())},
            "claims": len(fv.claims), "v7_messages": len(fv.v7),
        },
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
        "baselines": runs.load().for_hop(h["chain_id"], h["hop"]),
        # split, corrections, Qwen claims with closest matches, and V7 warning ranks (claims is null without data)
        **final_view.store.hop(h["row_id"], h["seed_id"]),
    }


@app.get("/api/seeds/{seed_id}/keyclaims")
def seed_key_claims(seed_id: str):
    """Key claims of the original, followed through every hop by closest match (not a preserved verdict)."""
    store.load()
    _source(seed_id)
    hops = [h for label, hs in sorted(store.chains_for(seed_id).items()) for h in hs]
    return final_view.store.key_claims(seed_id, hops)


@app.get("/api/results")
def results():
    """Ko Ko's fixed-split results: test F1 by version, review workload, both-vs-one reference, dataset facts."""
    store.load()
    test = {r for r, v in final_view.store.v7.items() if v["split"] == "test"}
    labels = {h["row_id"]: any(h["labels"].get(k) == 1 for k in final_view.FLAGS4)
              for h in store.hops if h["row_id"] in test}
    return final_view.store.results(labels)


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
            "change_counts": {s: sum(change_status(h["labels"])["overall"] == s for h in hs) for s in STATUS_ORDER},
        }

    return {
        "by_hop": [{"chain_label": c, "hop": hop, **agg(hs)} for (c, hop), hs in sorted(by_hop.items())],
        "by_model": [{"model": m, **agg(hs)} for m, hs in sorted(by_model.items())],
        "baselines": runs.load().summary(),
    }


class SubmitIn(BaseModel):
    root_text: str
    hops: list[str]
    labels: list[str] | None = None   # who or what wrote each hop, optional


MAX_CHARS, MAX_HOPS = 4000, 10


@app.post("/api/analyze")
def analyze(body: SubmitIn):
    """Analyse a chain a visitor submits: the same hop records, fact matrix and CPU baseline scores as the team
    chains, computed on the fly. Nothing is stored."""
    root = " ".join(body.root_text.split())
    hops = [" ".join(t.split()) for t in body.hops]
    if not root:
        raise HTTPException(422, "Write the original message first.")
    if not hops or not all(hops):
        raise HTTPException(422, "Every retelling needs some text. Remove empty ones.")
    if len(hops) > MAX_HOPS:
        raise HTTPException(422, f"Use at most {MAX_HOPS} retellings.")
    if any(len(t) > MAX_CHARS for t in [root, *hops]):
        raise HTTPException(422, f"Keep each message under {MAX_CHARS} characters.")
    labels = [(x or "").strip() for x in (body.labels or [])] + [""] * len(hops)

    try:
        scores = baselines_view.score_chain(root, hops)
        scored_ok = True
    except Exception:  # noqa: BLE001  the fact tracker still works without the models
        scores, scored_ok = {}, False

    records, details, parent = [], {}, root
    for i, text in enumerate(hops, 1):
        rid = f"U_h{i}"
        pw, cw = len(parent.split()), len(text.split())
        rec = {
            "row_id": rid, "chain_id": "U", "chain_label": "U", "hop": i,
            "author": "submitted", "model": labels[i - 1], "model_version": labels[i - 1],
            "child_text": text, "child_words": cw, "words_vs_parent": round((cw - pw) / pw, 3) if pw else None,
            "root_similarity": similarity(root, text), "parent_similarity": similarity(parent, text),
            "number_retention": number_check(root, text)["retention"], "new_numbers": number_check(root, text)["new"],
            "labels": {f: None for f in FLAG_COLS}, "parent_change": None, "root_change": None, "status": "",
            "change": {"overall": None, "by_kind": {k: None for k in KINDS}},
        }
        records.append(rec)
        details[rid] = {
            **rec, "seed_id": "submitted", "chain_type": "submitted", "prompt_id": "", "prompt_template": "",
            "notes": "", "root_text": root, "parent_text": parent,
            "diff_vs_parent": word_diff(parent, text), "diff_vs_root": word_diff(root, text),
            "numbers_vs_parent": number_check(parent, text), "numbers_vs_root": number_check(root, text),
            "facts_vs_parent": fact_compare(parent, text), "facts_vs_root": fact_compare(root, text),
            "baselines": scores.get(i), "claims": None,
        }
        parent = text

    m = chain_matrix(root, [{"row_id": r["row_id"], "hop": r["hop"], "child_text": r["child_text"]} for r in records])
    return {
        "source": {"seed_id": "submitted", "assigned_to": "", "source_group": "", "source_url": "", "publisher": "",
                   "title": "Your chain", "published_date": "", "root_text": root, "root_words": str(len(root.split()))},
        "chains": {"U": records},
        "hops": details,
        "facts": {"rows": m["rows"], "chains": {"U": m["cols"]}},
        "baseline_models": [{"model": x, "name": baselines_view.display_name(x)}
                            for x in baselines_view.live_available()] if scored_ok else [],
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
