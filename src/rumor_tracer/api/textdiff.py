"""Text comparison helpers used by the web app: word diffs and a number-retention check.

These are display aids and cheap heuristics, not labels. Human flags and model scores
stay the source of truth for what counts as a contradiction, addition or omission.
"""
from __future__ import annotations

import difflib
import re

_TOKEN = re.compile(r"\S+|\s+")
# 11,400  3.5  4.9%  $266.1  €9.45  2Q  2026-27  (bare years count too)
_NUMBER = re.compile(r"(?<![\w.])[$€£]?\d[\d,]*(?:\.\d+)?(?:\s?(?:%|per\s?cent|percent))?")
_WORDNUM = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "twenty": "20",
    "hundred": "100", "thousand": "1000",
}


def word_diff(reference: str, target: str) -> list[dict]:
    """Word-level diff of target against reference, as [{op, text}] segments in reading order.

    op is "equal", "insert" (only in target) or "delete" (only in reference).
    """
    ref = _TOKEN.findall(reference)
    tgt = _TOKEN.findall(target)
    sm = difflib.SequenceMatcher(a=[t.lower() for t in ref], b=[t.lower() for t in tgt], autojunk=False)
    out: list[dict] = []

    def push(op, toks):
        text = "".join(toks)
        if not text:
            return
        if out and out[-1]["op"] == op:
            out[-1]["text"] += text
        else:
            out.append({"op": op, "text": text})

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            push("equal", tgt[j1:j2])
        else:
            if tag in ("replace", "delete"):
                push("delete", ref[i1:i2])
            if tag in ("replace", "insert"):
                push("insert", tgt[j1:j2])
    return out


def similarity(a: str, b: str) -> float:
    """Word-sequence similarity in [0, 1] (difflib ratio over lower-cased words)."""
    sm = difflib.SequenceMatcher(a=a.lower().split(), b=b.lower().split(), autojunk=False)
    return round(sm.ratio(), 3)


def numbers(text: str) -> list[str]:
    """Normalised numeric facts in a text: '4.9 per cent' -> '4.9%', '11,400' -> '11400'."""
    found = []
    for m in _NUMBER.finditer(text):
        s = m.group(0).lower()
        pct = bool(re.search(r"%|per\s?cent|percent", s))
        core = re.sub(r"[^\d.]", "", s).rstrip(".")
        if not core:
            continue
        found.append(core + ("%" if pct else ""))
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in _WORDNUM:
            found.append(_WORDNUM[w])
    return found


def number_check(reference: str, target: str) -> dict:
    """Which numbers from the reference survive in the target, and which are new."""
    ref = set(numbers(reference))
    tgt = set(numbers(target))
    bare = lambda s: s.rstrip("%")  # noqa: E731  '4.9%' kept as '4.9' counts as kept
    tgt_bare = {bare(x) for x in tgt}
    ref_bare = {bare(x) for x in ref}
    kept = sorted(x for x in ref if bare(x) in tgt_bare)
    dropped = sorted(x for x in ref if bare(x) not in tgt_bare)
    new = sorted(x for x in tgt if bare(x) not in ref_bare)
    return {
        "reference_numbers": sorted(ref),
        "kept": kept,
        "dropped": dropped,
        "new": new,
        "retention": round(len(kept) / len(ref), 3) if ref else None,
    }
