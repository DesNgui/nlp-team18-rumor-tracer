"""The team's standardized formats (from 'NLP PROJECT.pdf', p.5-6), and readers/writers for them.

Input (one line per child message):
    {"seed_id", "chain_id", "hop", "root_text", "parent_text", "child_text", "chain_type"}
    Optional: "child_claims", "parent_claims", "root_claims" as lists of strings or {"claim_id", "text"}.
    Without them, each message is split into sentences and every sentence is treated as one claim.

Prediction (one line per chain hop, model and context):
    {"chain_id", "hop", "model", "model_version", "context", "claims": [{"claim_id", "child_claim",
     "parent": {"contradiction", "unsupported_addition"}, "root": {...}, "source_span"}], ...}

Gold labels (one line per child claim, Esther's annotation format):
    {"chain_id", "hop", "claim_id", "labels": {"parent_contradiction", "parent_addition",
     "root_contradiction", "root_addition"}, "review_status"}
    Optional omission rows: {"row_type": "reference_claim", "chain_id", "hop", "reference_type",
     "reference_claim_id", "labels": {"omitted"}}
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

from .text import find_span, split_sentences

LABELS = ("parent_contradiction", "parent_addition", "root_contradiction", "root_addition")
REFS = ("parent", "root")
KINDS = ("contradiction", "unsupported_addition")       # keys inside the "parent"/"root" blocks
LABEL_KEY = {f"{ref}_{'contradiction' if kind == 'contradiction' else 'addition'}": (ref, kind)
             for ref in REFS for kind in KINDS}           # "parent_addition" -> ("parent", "unsupported_addition")
CONTEXTS = ("parent", "root", "both")
CHAIN_TYPES = ("human_ai", "ai_ai", "synthetic")
CHAIN_TYPE_ALIASES = {"ai_only": "ai_ai"}                 # the team sheet and web-app export call Chain B "ai_only"
INPUT_REQUIRED = ("seed_id", "chain_id", "hop", "root_text", "parent_text", "child_text", "chain_type")


@dataclass
class Claim:
    claim_id: str
    text: str


@dataclass
class Item:
    """One standardized input: a child message with its parent and root, split into claims."""
    seed_id: str
    chain_id: str
    hop: int
    root_text: str
    parent_text: str
    child_text: str
    chain_type: str
    child_claims: list[Claim] = field(default_factory=list)
    parent_claims: list[Claim] = field(default_factory=list)
    root_claims: list[Claim] = field(default_factory=list)

    def reference_text(self, ref: str) -> str:
        return self.parent_text if ref == "parent" else self.root_text

    def reference_claims(self, ref: str) -> list[Claim]:
        return self.parent_claims if ref == "parent" else self.root_claims

    def to_input_dict(self) -> dict:
        d = {k: getattr(self, k) for k in INPUT_REQUIRED}
        for name in ("child_claims", "parent_claims", "root_claims"):
            d[name] = [{"claim_id": c.claim_id, "text": c.text} for c in getattr(self, name)]
        return d


def message_id(chain_id: str, hop: int, seed_id: str) -> str:
    return f"{seed_id}-root" if hop == 0 else f"{chain_id}-h{hop}"


def _claims(raw, text: str, prefix: str) -> list[Claim]:
    if raw:
        out = []
        for i, c in enumerate(raw, 1):
            if isinstance(c, str):
                out.append(Claim(f"{prefix}-c{i:02d}", c))
            else:
                out.append(Claim(str(c.get("claim_id") or f"{prefix}-c{i:02d}"), str(c["text"])))
        return out
    return [Claim(f"{prefix}-c{i:02d}", s) for i, s in enumerate(split_sentences(text), 1)]


def item_from_dict(d: dict, where: str = "") -> Item:
    missing = [k for k in INPUT_REQUIRED if k not in d]
    if missing:
        raise ValueError(f"{where}: missing field(s) {missing}. Required: {list(INPUT_REQUIRED)}")
    hop = int(d["hop"])
    if hop < 1:
        raise ValueError(f"{where}: hop must be 1-5 (hop 0 is the root itself)")
    d = {**d, "chain_type": CHAIN_TYPE_ALIASES.get(d["chain_type"], d["chain_type"])}
    if d["chain_type"] not in CHAIN_TYPES:
        raise ValueError(f"{where}: chain_type {d['chain_type']!r} is not one of {CHAIN_TYPES}")
    seed_id, chain_id = str(d["seed_id"]), str(d["chain_id"])
    root_prefix = message_id(chain_id, 0, seed_id)
    parent_prefix = root_prefix if hop == 1 else message_id(chain_id, hop - 1, seed_id)
    return Item(
        seed_id=seed_id, chain_id=chain_id, hop=hop,
        root_text=str(d["root_text"]), parent_text=str(d["parent_text"]), child_text=str(d["child_text"]),
        chain_type=str(d["chain_type"]),
        child_claims=_claims(d.get("child_claims"), d["child_text"], message_id(chain_id, hop, seed_id)),
        parent_claims=_claims(d.get("parent_claims"), d["parent_text"], parent_prefix),
        root_claims=_claims(d.get("root_claims"), d["root_text"], root_prefix),
    )


def expand_paths(paths) -> list[str]:
    """Accept files, directories (all *.jsonl / *.json inside) and glob patterns (Windows shells don't expand them)."""
    if isinstance(paths, str):
        paths = [paths]
    out: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "*.jsonl")) + glob.glob(os.path.join(p, "*.json")))
        elif any(ch in p for ch in "*?["):
            out += sorted(glob.glob(p))
        else:
            out.append(p)
    if not out:
        raise FileNotFoundError(f"no files match {paths}")
    return out


def read_records(paths) -> list[dict]:
    """Read JSON Lines, a JSON list, or a single JSON object, from one or more files."""
    rows: list[dict] = []
    for p in expand_paths(paths):
        with open(p, encoding="utf-8-sig") as f:
            text = f.read()
        stripped = text.strip()
        if not stripped:
            continue
        if stripped[0] == "[":
            rows += json.loads(stripped)
        elif stripped[0] == "{" and "\n{" not in stripped:
            rows.append(json.loads(stripped))
        else:
            for n, line in enumerate(text.splitlines(), 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        raise ValueError(f"{p} line {n}: not valid JSON ({e.msg})") from None
    return rows


def write_jsonl(path: str, rows) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_items(paths) -> list[Item]:
    items = [item_from_dict(d, f"input row {i}") for i, d in enumerate(read_records(paths), 1)]
    keys = [(it.chain_id, it.hop) for it in items]
    dupes = {k for k in keys if keys.count(k) > 1}
    if dupes:
        raise ValueError(f"duplicate (chain_id, hop) rows: {sorted(dupes)[:5]}")
    return items


def make_record(item: Item, model: str, version: str, context: str, claims: list[dict],
                omissions: list[dict] | None = None, thresholds: dict | None = None) -> dict:
    """Build one standardized prediction record. Each claim dict needs claim_id, child_claim, parent, root."""
    for c in claims:
        span = find_span(item.child_text, c["child_claim"])
        c.setdefault("source_span", item.child_text[span[0]:span[1]] if span else c["child_claim"])
    rec = {"seed_id": item.seed_id, "chain_id": item.chain_id, "chain_type": item.chain_type, "hop": item.hop,
           "model": model, "model_version": version, "context": context, "claims": claims}
    if omissions is not None:
        rec["omissions"] = omissions
    if thresholds:
        rec["decision_thresholds"] = thresholds
    return rec


def load_gold(paths) -> tuple[dict, dict]:
    """Returns (claim_gold, omission_gold).

    claim_gold:    {(chain_id, hop, claim_id): {label: 0/1}}
    omission_gold: {(chain_id, hop, reference_type, reference_claim_id): 0/1}
    Rows whose review_status is "flagged" or "excluded" are skipped.
    """
    return gold_from_rows(read_records(paths))


def gold_from_rows(rows) -> tuple[dict, dict]:
    """Same as load_gold, for gold rows already in memory (e.g. straight from synthetic.make_dataset)."""
    claim_gold: dict = {}
    omission_gold: dict = {}
    for i, r in enumerate(rows, 1):
        if str(r.get("review_status", "")).lower() in ("flagged", "excluded"):
            continue
        labels = r.get("labels") or {}
        if r.get("row_type", "child_claim") == "reference_claim":
            key = (str(r["chain_id"]), int(r["hop"]), r["reference_type"], str(r["reference_claim_id"]))
            omission_gold[key] = int(labels["omitted"])
            continue
        missing = [k for k in LABELS if k not in labels]
        if missing:
            raise ValueError(f"gold row {i}: labels missing {missing}")
        claim_gold[(str(r["chain_id"]), int(r["hop"]), str(r["claim_id"]))] = {k: int(labels[k]) for k in LABELS}
    return claim_gold, omission_gold
