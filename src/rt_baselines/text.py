"""Text helpers: sentence splitting (the fallback claim unit), tokens, lexical novelty and spans."""
from __future__ import annotations

import re

# Abbreviations whose full stop does not end a sentence.
_ABBREV = ("Mr", "Mrs", "Ms", "Dr", "Prof", "St", "Sr", "Jr", "No", "Nos", "vs", "etc", "e.g", "i.e", "approx",
           "Rt", "Hon", "Co", "Ltd", "Inc", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct",
           "Nov", "Dec", "Gov", "Govt", "Dept", "Fig", "Cllr", "Sgt", "Lt", "Col", "Gen", "Capt", "Ave", "Rd")
_DOT = "․"  # stands in for a protected full stop while splitting
_ABBREV_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in _ABBREV) + r")\.")
_INITIAL_RE = re.compile(r"(?<![\w.])([A-Z])\.(?=\s?[A-Z][a-z]|[A-Z]\.)")  # "J. Smith", "U.K."
_BOUNDARY_RE = re.compile(r"([.!?][\"'”’)\]]*)\s+(?=[\"'“‘(\[]?[A-Z0-9£$€])")
_BULLET_RE = re.compile(r"^\s*(?:[-*•–]|\d+[.)])\s+")

STOPWORDS = frozenset("""
a an the and or but if then than of to in on at by for from with without as into onto over under about after before
between during through up down out off is are was were be been being am do does did doing have has had having will
would shall should can could may might must this that these those it its it's they them their theirs he him his she
her hers we us our ours you your yours i me my mine who whom whose which what when where why how all any both each
few more most other some such no nor not only own same so too very s t just also there here said says say
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9£$€%]+(?:[.,'][a-z0-9]+)*")


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def split_sentences(text: str) -> list[str]:
    """Split a message into sentences. Line breaks (e.g. bullet lists) always start a new unit."""
    out: list[str] = []
    for line in (text or "").splitlines():
        line = _BULLET_RE.sub("", line).strip()
        if not line:
            continue
        protected = _INITIAL_RE.sub(lambda m: m.group(1) + _DOT, _ABBREV_RE.sub(lambda m: m.group(1) + _DOT, line))
        start = 0
        for m in _BOUNDARY_RE.finditer(protected):
            piece = protected[start:m.end(1)].strip()
            if piece:
                out.append(piece)
            start = m.end()
        tail = protected[start:].strip()
        if tail:
            out.append(tail)
    return [normalize_ws(s.replace(_DOT, ".")) for s in out if s.strip(" .")]


def tokens(text: str) -> list[str]:
    """Lower-cased word and number tokens. Keeps '8.9bn', '1,000', '60%' and currency signs together."""
    return _TOKEN_RE.findall((text or "").lower().replace("’", "'"))


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


def novelty(a: str, b: str) -> float:
    """Share of the content tokens of `a` that never appear in `b` (0 = nothing new, 1 = all new)."""
    ta = content_tokens(a)
    if not ta:
        return 0.0
    tb = set(content_tokens(b))
    return sum(t not in tb for t in ta) / len(ta)


def find_span(text: str, sub: str) -> tuple[int, int] | None:
    """Character span of `sub` inside `text`, tolerant of case and whitespace differences."""
    if not text or not sub:
        return None
    i = text.find(sub)
    if i >= 0:
        return i, i + len(sub)
    words = [re.escape(w) for w in sub.split()]
    if not words:
        return None
    m = re.search(r"\s+".join(words), text, flags=re.IGNORECASE)
    return (m.start(), m.end()) if m else None
