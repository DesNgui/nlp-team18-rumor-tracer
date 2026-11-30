"""Turn a chain spreadsheet (one row per message) into standardized inputs (one row per child message).

Spreadsheet columns (CSV or the first sheet of an .xlsx; header names are case-insensitive):
    seed_id, chain_id, chain_type, hop, text
hop 0 is the root passage. If a chain has no hop-0 row, the root is taken from the seeds file by seed_id.
chain_type accepts: human_ai / A / "Human→AI", and ai_ai / B / "AI→AI".
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict

from .schema import item_from_dict

_TYPES = {"human_ai": "human_ai", "a": "human_ai", "chain a": "human_ai", "human→ai": "human_ai",
          "human->ai": "human_ai", "human-ai": "human_ai", "ai_ai": "ai_ai", "ai_only": "ai_ai", "b": "ai_ai",
          "chain b": "ai_ai",
          "ai→ai": "ai_ai", "ai->ai": "ai_ai", "ai-ai": "ai_ai", "synthetic": "synthetic"}
NEEDED = ("seed_id", "chain_id", "chain_type", "hop", "text")


def read_table(path: str) -> list[dict]:
    if path.lower().endswith((".xlsx", ".xlsm")):
        from openpyxl import load_workbook
        ws = load_workbook(path, read_only=True, data_only=True).worksheets[0]
        rows = list(ws.iter_rows(values_only=True))
        header = [str(h or "").strip().lower() for h in rows[0]]
        data = [dict(zip(header, r)) for r in rows[1:]]
    else:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            data = [{(k or "").strip().lower(): v for k, v in r.items()} for r in reader]
    return [r for r in data if any(v not in (None, "") for v in r.values())]


def build_inputs(rows: list[dict], seeds: dict[str, str] | None = None, where: str = "") -> list[dict]:
    if rows:
        missing = [k for k in NEEDED if k not in rows[0]]
        if missing:
            raise ValueError(f"{where}: missing column(s) {missing}. Needed: {list(NEEDED)}")
    chains: dict = defaultdict(dict)
    meta: dict = {}
    for n, r in enumerate(rows, 2):
        cid = str(r["chain_id"]).strip()
        ctype = _TYPES.get(str(r["chain_type"]).strip().lower())
        if ctype is None:
            raise ValueError(f"{where} row {n}: chain_type {r['chain_type']!r} not understood (use human_ai or ai_ai)")
        m = (str(r["seed_id"]).strip(), ctype)
        if meta.setdefault(cid, m) != m:
            raise ValueError(f"{where} row {n}: chain {cid} has a different seed_id or chain_type than its other rows")
        hop = int(float(r["hop"]))
        text = str(r.get("text") or "").strip()
        if hop in chains[cid]:
            raise ValueError(f"{where} row {n}: chain {cid} has hop {hop} twice")
        if text:
            chains[cid][hop] = text
    out = []
    for cid in sorted(chains):
        seed_id, ctype = meta[cid]
        texts = dict(chains[cid])
        if 0 not in texts:
            if not seeds or seed_id not in seeds:
                raise ValueError(f"{where}: chain {cid} has no hop 0 (root) and seed {seed_id} is not in the seeds file")
            texts[0] = seeds[seed_id]
        for hop in sorted(h for h in texts if h > 0):
            if hop - 1 not in texts:
                raise ValueError(f"{where}: chain {cid} hop {hop} has no hop {hop - 1} (its parent)")
            d = {"seed_id": seed_id, "chain_id": cid, "hop": hop, "root_text": texts[0], "parent_text": texts[hop - 1],
                 "child_text": texts[hop], "chain_type": ctype}
            item_from_dict(d, f"{where} chain {cid} hop {hop}")   # validates
            out.append(d)
    return out


def inputs_from_file(path: str, seeds: dict[str, str] | None = None) -> list[dict]:
    return build_inputs(read_table(path), seeds, os.path.basename(path))
