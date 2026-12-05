"""Import the team's Google Sheet (RumorTracer chain log) into data/sheet/.

The sheet is where the team collects chains by hand. This module turns a downloaded
copy of it into two files the web app and later stages read:

    data/sheet/sources.csv      one row per seed (root passage + source metadata)
    data/sheet/hops.jsonl       one record per filled-in hop, in the team's standard input schema
    data/sheet/import_report.json   counts and data-quality warnings from the last import

Accepted inputs:
    * an .xlsx download of the sheet (File > Download > Microsoft Excel), or
    * a plain-text dump where each tab starts with a line "## Sheet name: <tab>" followed by CSV.

Usage:  python -m rumor_tracer import-sheet path/to/chain_log.xlsx
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from rumor_tracer import paths

SHEET_DIR = paths.DATA / "sheet"
SOURCES_OUT = SHEET_DIR / "sources.csv"
HOPS_OUT = SHEET_DIR / "hops.jsonl"
REPORT_OUT = SHEET_DIR / "import_report.json"

SOURCE_COLS = ["seed_id", "assigned_to", "source_group", "source_url", "publisher", "title",
               "published_date", "root_text", "root_words"]
FLAG_COLS = ["parent_contradiction", "parent_addition", "parent_omission",
             "root_contradiction", "root_addition", "root_omission"]
CHAIN_TYPES = {"human_ai": "A", "ai_only": "B"}
HOPS_PER_CHAIN = 5
ROOT_WORDS = (80, 120)


# ---------------------------------------------------------------- reading

def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (dt.datetime, dt.date)):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def _read_xlsx(path: Path) -> dict[str, list[list[str]]]:
    import openpyxl  # only needed for .xlsx

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    return {ws.title: [[_cell(v) for v in row] for row in ws.iter_rows(values_only=True)]
            for ws in wb.worksheets}


def _read_dump(path: Path) -> dict[str, list[list[str]]]:
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"^## Sheet name: (.+)$", text, flags=re.M)
    if len(parts) < 3:
        raise ValueError(f"{path} is neither .xlsx nor a '## Sheet name:' dump")
    return {parts[i].strip(): [[c.strip() for c in r] for r in csv.reader(io.StringIO(parts[i + 1].strip("\n")))]
            for i in range(1, len(parts), 2)}


def read_workbook(path: str | Path) -> dict[str, list[list[str]]]:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        return _read_xlsx(path)
    return _read_dump(path)


def _records(rows: list[list[str]], key: str) -> list[dict[str, str]]:
    header = rows[0]
    out = []
    for r in rows[1:]:
        rec = {h: (r[i] if i < len(r) else "") for i, h in enumerate(header) if h}
        if rec.get(key):
            out.append(rec)
    return out


# ---------------------------------------------------------------- converting

def _flag(v: str) -> int | None:
    v = v.strip()
    return int(v) if v in {"0", "1"} else None


def _words(text: str) -> int:
    return len(text.split())


def _prompt_template(prompt: str, parent: str) -> str:
    """The instruction sent to the chatbot, with the parent message replaced by a placeholder."""
    if not prompt or prompt.startswith("("):
        return ""
    return prompt.replace(parent, "{parent_text}") if parent else prompt


def convert(book: dict[str, list[list[str]]]) -> tuple[list[dict], list[dict], dict]:
    for tab in ("Sources", "Chain Log"):
        if tab not in book:
            raise ValueError(f"tab '{tab}' not found; tabs present: {sorted(book)}")

    sources = _records(book["Sources"], "seed_id")
    rows = _records(book["Chain Log"], "row_id")
    warnings: list[dict] = []

    def warn(kind, where, msg):
        warnings.append({"kind": kind, "where": where, "message": msg})

    src_by_seed = {s["seed_id"]: s for s in sources}
    for s in sources:
        s["root_words"] = str(_words(s.get("root_text", ""))) if s.get("root_text") else ""
        if s.get("root_text"):
            n = int(s["root_words"])
            if not ROOT_WORDS[0] <= n <= ROOT_WORDS[1]:
                warn("root_length", s["seed_id"], f"root_text has {n} words (expected 80-120)")
        if s.get("published_date") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s["published_date"]):
            warn("date_format", s["seed_id"], f"published_date '{s['published_date']}' is not YYYY-MM-DD")

    hops: list[dict] = []
    for r in rows:
        child = r.get("child_text", "").strip()
        if not child:
            continue
        hop = int(r["hop"])
        parent = r.get("parent_text", "").strip()
        root = r.get("root_text", "").strip()
        flags = {f: _flag(r.get(f, "")) for f in FLAG_COLS}
        for f in FLAG_COLS:
            if r.get(f, "").strip() not in {"", "0", "1"}:
                warn("bad_flag", r["row_id"], f"{f} = '{r[f]}' (use 0, 1 or blank)")
        parent_words = _words(parent)
        child_words = _words(child)
        hops.append({
            "row_id": r["row_id"],
            "seed_id": r["seed_id"],
            "chain_id": r["chain_id"],
            "chain_type": r["chain_type"],
            "chain_label": CHAIN_TYPES.get(r["chain_type"], "?"),
            "hop": hop,
            "author": r.get("author", ""),
            "model": r.get("model", ""),
            "model_version": r.get("model_version", ""),
            "prompt_id": r.get("prompt_id", ""),
            "prompt_template": _prompt_template(r.get("prompt_to_copy", ""), parent),
            "root_text": root,
            "parent_text": parent,
            "child_text": child,
            "child_words": child_words,
            "words_vs_parent": round(child_words / parent_words - 1, 3) if parent_words else None,
            "labels": flags,
            "parent_change": _change(flags, "parent"),
            "root_change": _change(flags, "root"),
            "status": r.get("status", ""),
            "notes": r.get("notes", ""),
            "assigned_to": src_by_seed.get(r["seed_id"], {}).get("assigned_to", ""),
        })

    # chain-level checks: hop order, parent = previous child, hop 1 parent = root
    by_chain: dict[str, list[dict]] = defaultdict(list)
    for h in hops:
        by_chain[h["chain_id"]].append(h)
    for cid, hs in by_chain.items():
        hs.sort(key=lambda h: h["hop"])
        got = [h["hop"] for h in hs]
        if got != list(range(1, len(hs) + 1)):
            warn("gap", cid, f"hops present {got}: a hop in the middle is empty")
        elif len(hs) < HOPS_PER_CHAIN:
            warn("incomplete", cid, f"only {len(hs)} of {HOPS_PER_CHAIN} hops filled")
        prev = None
        for h in hs:
            expected = h["root_text"] if h["hop"] == 1 else (prev["child_text"] if prev else None)
            if expected is not None and _norm(h["parent_text"]) != _norm(expected):
                warn("parent_mismatch", h["row_id"], "parent_text differs from the previous hop's child_text")
            if h["child_text"] == h["parent_text"]:
                warn("copied", h["row_id"], "child_text is identical to parent_text")
            prev = h

    hops.sort(key=lambda h: (h["seed_id"], h["chain_type"] != "human_ai", h["hop"]))
    seeds_with_hops = {h["seed_id"] for h in hops}
    labelled = sum(all(v is not None for v in h["labels"].values()) for h in hops)
    report = {
        "imported_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sources": len(sources),
        "sources_with_text": sum(bool(s.get("root_text")) for s in sources),
        "seeds_with_hops": len(seeds_with_hops),
        "hops": len(hops),
        "complete_chains": sum(len(v) == HOPS_PER_CHAIN for v in by_chain.values()),
        "hops_fully_labelled": labelled,
        "hops_by_member": dict(Counter(h["assigned_to"] for h in hops)),
        "warnings": warnings,
    }
    return sources, hops, report


def _change(flags: dict, ref: str) -> int | None:
    vals = [flags[f"{ref}_{k}"] for k in ("contradiction", "addition", "omission")]
    if any(v == 1 for v in vals):
        return 1
    if all(v == 0 for v in vals):
        return 0
    return None


def _norm(s: str) -> str:
    return " ".join(s.split())


# ---------------------------------------------------------------- writing

def write(sources: list[dict], hops: list[dict], report: dict, out_dir: Path = SHEET_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / SOURCES_OUT.name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SOURCE_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sources)
    with open(out_dir / HOPS_OUT.name, "w", encoding="utf-8") as f:
        for h in hops:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    (out_dir / REPORT_OUT.name).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def import_sheet(path: str | Path, out_dir: Path = SHEET_DIR, *, replace_reviewed: bool = False) -> dict:
    if (Path(out_dir).resolve() == SHEET_DIR.resolve()
            and (paths.DATA / "review/correction_manifest.json").exists() and not replace_reviewed):
        raise SystemExit("Working sheet contains targeted annotation corrections. Import into a separate folder, or explicitly use --replace-reviewed and rebuild the split after reconciling corrections.")
    sources, hops, report = convert(read_workbook(path))
    write(sources, hops, report, out_dir)
    return report
