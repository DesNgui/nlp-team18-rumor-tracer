"""Fact tracker: find the checkable facts in a message and follow them into a retelling.

A fact is a number, a date or period, or a name. For each fact in the reference text we
decide whether the target text kept it, changed it (and to what), or dropped it, and we
list facts that only the target has (new). Rewording around a fact is ignored, which is
the point: a reader sees what changed, not every word that moved.

These are heuristics for display (regexes plus fuzzy matching), not labels. Human flags
and model scores stay the source of truth.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache

KINDS = ("number", "time", "name")

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]
_QORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
_WORDNUM = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "hundred": 100, "dozen": 12,
    "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
    "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
}
_SCALE = {"million": "m", "m": "m", "billion": "bn", "bn": "bn", "thousand": "k", "k": "k"}

_RE_TIME = [
    # 2Q 2026, Q2 2026, Q2
    (re.compile(r"\b([1-4])Q(?:\s+(\d{4}))?\b"), "q"),
    (re.compile(r"\bQ([1-4])(?:\s+(\d{4}))?\b"), "q"),
    # second quarter of 2026, the first quarter of the year
    (re.compile(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter(?:\s+(?:of|in))?(?:\s+(?:the\s+year|(\d{4})))?",
                re.I), "qw"),
    # 1 January 2025, January 1, 2025, January 2025, January
    (re.compile(r"\b(?:(\d{1,2})\s+)?(" + "|".join(m.title() for m in _MONTHS) + r")(?:\s+(\d{1,2})\b)?(?:,?\s+(\d{4}))?"),
     "month"),
    # bare years, 2025-26
    (re.compile(r"\b((?:19|20)\d{2})(?:[-/](\d{2,4}))?\b"), "year"),
]
_RE_NUMBER = re.compile(
    r"(?<![\w.])([$€£]|S\$|US\$)?(\d[\d,]*(?:\.\d+)?)(\s?(?:%|per\s?cent|percent))?"
    r"(?:\s?(million|billion|thousand|bn|m|k)\b)?", re.I)
_RE_WORDNUM = re.compile(r"\b(" + "|".join(sorted(_WORDNUM, key=len, reverse=True)) + r")\b", re.I)
_CAP = r"[A-Z][A-Za-z'’&\-]*"
_RE_NAME = re.compile(rf"{_CAP}(?:\s+(?:(?:of|&|for|the)\s+)?{_CAP})*")
_STARTERS = set("""a an the this that these those it its in on at as by for from with without after before
however meanwhile among although while when where which who what there here they their he she we our
overall total since despite also but and or so yet then still both each every many most some such
resident residents non-resident growth employment workers local together alongside driven""".split())
_CTX_STOP = set("""the a an of in on at to for and or but with by from as is was were be been are that this
it its their they there which who than then also into over under about after before during while""".split())


def _norm_name(s: str) -> str:
    s = s.lower().replace("&", "and").replace("’", "'")
    s = re.sub(r"'s\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=4096)
def extract(text: str) -> tuple[dict, ...]:
    """Facts in reading order: {kind, text, key, start, end}."""
    facts: list[dict] = []
    taken: list[tuple[int, int]] = []

    def free(a, b):
        return all(b <= x or a >= y for x, y in taken)

    def add(kind, a, b, key):
        if a < b and free(a, b):
            facts.append({"kind": kind, "text": text[a:b], "key": key, "start": a, "end": b})
            taken.append((a, b))

    for rx, how in _RE_TIME:
        for m in rx.finditer(text):
            if how == "q":
                key = f"Q{m.group(1)}" + (f" {m.group(2)}" if m.group(2) else "")
            elif how == "qw":
                key = f"Q{_QORD[m.group(1).lower()]}" + (f" {m.group(2)}" if m.group(2) else "")
            elif how == "month":
                month = _MONTHS.index(m.group(2).lower()) + 1
                day = m.group(1) or m.group(3)
                key = (f"{m.group(4)}-" if m.group(4) else "") + f"{month:02d}" + (f"-{int(day):02d}" if day else "")
            else:
                key = m.group(1) + (f"-{m.group(2)[-2:]}" if m.group(2) else "")
            add("time", m.start(), m.end(), key)

    for m in _RE_NUMBER.finditer(text):
        core = m.group(2).replace(",", "").rstrip(".")
        if not core or not free(m.start(), m.end()):
            continue
        pct = "%" if m.group(3) else ""
        scale = _SCALE.get((m.group(4) or "").lower(), "")
        end = m.end() if (pct or scale) else m.start(2) + len(m.group(2).rstrip(".,"))
        add("number", m.start(), end, core + pct + scale)
    for m in _RE_WORDNUM.finditer(text):
        add("number", m.start(), m.end(), str(_WORDNUM[m.group(1).lower()]))

    joins = {"of", "and", "&", "for", "the", "on"}
    for m in _RE_NAME.finditer(text):
        toks = list(re.finditer(r"\S+", m.group(0)))
        k, e = 0, len(toks)
        # drop words capitalised only because they start a sentence, and loose joiners
        while k < e and (toks[k].group(0).lower().strip("'’") in _STARTERS or toks[k].group(0).lower() in joins):
            k += 1
        while e > k and toks[e - 1].group(0).lower() in joins:
            e -= 1
        if k == e:
            continue
        a, b = m.start() + toks[k].start(), m.start() + toks[e - 1].end()
        s = text[a:b]
        if s.lower() in _MONTHS or re.fullmatch(r"Q[1-4]|[1-4]Q", s):
            continue
        # one ordinary word that opens a sentence is capitalised by position, not a name,
        # unless it is an acronym, a possessive, or written capitalised mid-sentence too
        if e - k == 1 and re.search(r"(^|[.!?:;]\s*|\n\s*)$", text[:a]) and not (
                s.isupper() or re.search(r"['’]s$", s)
                or re.search(rf"[a-z,]\s+{re.escape(s)}\b", text)):
            continue
        add("name", a, b, _norm_name(s))

    facts.sort(key=lambda f: f["start"])
    return tuple(facts)


def unique(facts) -> list[dict]:
    """One entry per fact (kind and key), first mention wins."""
    seen, out = set(), []
    for f in facts:
        k = (f["kind"], _bare(f["key"]))
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


def _context(text: str, a: int, b: int, n: int = 5) -> set[str]:
    left = [w for w in re.findall(r"[a-z]+", text[:a].lower()) if w not in _CTX_STOP][-n:]
    right = [w for w in re.findall(r"[a-z]+", text[b:].lower()) if w not in _CTX_STOP][:n]
    return {w.rstrip("s") for w in left + right}


def _jaccard(x: set, y: set) -> float:
    return len(x & y) / len(x | y) if x and y else 0.0


def _bare(key: str) -> str:
    return key.rstrip("%")


def _find_name(key: str, target: str) -> tuple[str, int, int, float] | None:
    """Best fuzzy match of a name in the target: (status, start, end, score)."""
    # search the original text so positions stay true ("&" and "and" both match)
    pat = r"\s+".join(r"(?:and|&)" if w == "and" else re.escape(w) for w in key.split())
    hit = re.search(rf"(?<![\w]){pat}(?:['’]s)?(?![\w])", target, re.I)
    if hit:
        return ("kept", hit.start(), hit.end(), 1.0)
    words = list(re.finditer(r"[\w'’\-]+", target))
    n = len(key.split())
    best = None
    for size in {max(1, n - 1), n, n + 1}:
        for j in range(0, len(words) - size + 1):
            a, b = words[j].start(), words[j + size - 1].end()
            cand = _norm_name(target[a:b])
            r = SequenceMatcher(a=key, b=cand, autojunk=False).ratio()
            if best is None or r > best[3]:
                best = (None, a, b, r)
    if best and best[3] >= 0.9:
        return ("kept", best[1], best[2], best[3])
    if best and best[3] >= 0.7:
        return ("changed", best[1], best[2], best[3])
    return None


@lru_cache(maxsize=4096)
def compare(reference: str, target: str) -> dict:
    """Follow each reference fact into the target.

    facts: one per reference fact, in reference order, with status kept / changed / dropped
           and, unless dropped, where it sits in the target (start, end) and how it reads there.
    new:   facts only the target has, with their target positions.
    """
    ref, tgt = unique(extract(reference)), extract(target)
    used: set[int] = set()  # target fact indexes accounted for
    out: list[dict] = []

    tgt_by_key: dict[tuple, list[int]] = {}
    for i, f in enumerate(tgt):
        tgt_by_key.setdefault((f["kind"], _bare(f["key"])), []).append(i)
    # a fact said twice in the target still counts once: mentions after the first are not "new"
    repeat = {i for idx in tgt_by_key.values() for i in idx[1:]}

    def tspan(a, b):
        return {"text": target[a:b], "start": a, "end": b}

    def claim_overlaps(a, b):
        for i, f in enumerate(tgt):
            if not (f["end"] <= a or f["start"] >= b):
                used.add(i)

    # 1. exact matches (numbers and times by key, names by key or fuzzy)
    for f in ref:
        rec = {"kind": f["kind"], "ref": {"text": f["text"], "key": f["key"]}, "status": "dropped", "tgt": None}
        if f["kind"] == "name":
            hit = _find_name(f["key"], target)
            if hit:
                rec["status"], rec["tgt"] = hit[0], tspan(hit[1], hit[2])
                claim_overlaps(hit[1], hit[2])
        else:
            free_i = [i for i in tgt_by_key.get((f["kind"], _bare(f["key"])), []) if i not in used]
            if free_i:
                used.add(free_i[0])
                rec["status"], rec["tgt"] = "kept", tspan(tgt[free_i[0]]["start"], tgt[free_i[0]]["end"])
        out.append(rec)

    # 2. a dropped number or time whose spot now holds a different one of the same kind: changed
    pairs = []
    for ri, rec in enumerate(out):
        if rec["status"] != "dropped" or rec["kind"] == "name":
            continue
        f = ref[ri]
        cr = _context(reference, f["start"], f["end"])
        for ti, g in enumerate(tgt):
            if ti in used or g["kind"] != f["kind"]:
                continue
            s = _jaccard(cr, _context(target, g["start"], g["end"]))
            if s >= 0.2:
                pairs.append((s, ri, ti))
    done_r = set()
    for s, ri, ti in sorted(pairs, reverse=True):
        if ri in done_r or ti in used:
            continue
        done_r.add(ri)
        used.add(ti)
        out[ri]["status"], out[ri]["tgt"] = "changed", tspan(tgt[ti]["start"], tgt[ti]["end"])

    # 3. what only the target has
    ref_low = reference.lower().replace("&", "and")
    new = []
    for i, g in enumerate(tgt):
        if i in used or i in repeat:
            continue
        if g["kind"] == "name" and g["key"] in ref_low:
            continue
        if any(not (g["end"] <= r["tgt"]["start"] or g["start"] >= r["tgt"]["end"]) for r in out if r["tgt"]):
            continue
        new.append({"kind": g["kind"], "tgt": tspan(g["start"], g["end"])})

    counts = {s: sum(r["status"] == s for r in out) for s in ("kept", "changed", "dropped")}
    counts["new"] = len(new)
    return {"facts": out, "new": new, "counts": counts}


def chain_matrix(root: str, hops: list[dict]) -> dict:
    """Every root fact followed through every hop of a chain (each hop compared with the root)."""
    rows = [{"kind": f["kind"], "text": f["text"], "key": f["key"]} for f in unique(extract(root))]
    cols = []
    for h in hops:
        c = compare(root, h["child_text"])
        cols.append({
            "row_id": h["row_id"], "hop": h["hop"],
            "cells": [{"status": r["status"], "text": r["tgt"]["text"] if r["tgt"] else None} for r in c["facts"]],
            "new": [n["tgt"]["text"] for n in c["new"]],
        })
    return {"rows": rows, "cols": cols}
