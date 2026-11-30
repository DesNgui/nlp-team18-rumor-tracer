"""Synthetic telephone chains with exact labels, made by editing GOV.UK seed passages on purpose.

Why: TF-IDF + LR and SBERT + LR need labelled examples before any human gold labels exist.

How: each sentence of the seed is one claim. At every hop, each claim is:
- copied, or lightly reworded;
- contradicted (number, month, name, negation or antonym change);
- extended with an unsupported clause; or
- dropped.
Sometimes a whole new unsupported sentence is added, and sometimes a contradicted claim is put back to the root's
version ("revert").

Every claim tracks what happened to it, so its four labels (parent/root x contradiction/addition) and the omission
labels are known exactly. Reverts are what make the root reference matter: the claim contradicts its parent but agrees
with the root.

Added text comes from REAL GOV.UK sentences of donor stories (the 25 reserve seeds, used nowhere else), not from
templates. Templates let a model spot additions from the claim alone (a claim-only probe scored 0.96 F1 on root
additions; see RESEARCH.md §3). Use different donor stories for training and evaluation (`part="train"` / `"eval"`).

These chains are for training and for testing the pipeline only. They are not the dataset.
"""
from __future__ import annotations

import os
import random
import re
from collections import Counter
from dataclasses import dataclass, replace

from .schema import LABELS, Claim, Item, message_id, read_records
from .text import STOPWORDS, split_sentences

DEFAULT_DONORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "donors_govuk.jsonl")

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
_MONTH_RE = re.compile(r"\b(" + "|".join(MONTHS) + r")\b")
_NUM_RE = re.compile(  # "1,200", "8.9" in "£8.9bn", "60" in "60%"; not "COVID-19", "1st" or dates like 16/11/2026
    r"(?<![\w.,/\-£$€])([£$€])?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\d/])(?!st\b|nd\b|rd\b|th\b)"
    r"(\s?(?:%|per cent|percent))?")
_AUX_RE = re.compile(r"\b(is|are|was|were|will|has|have|had|can|could|should|would|must|does|do|did)\b(?!\s+not\b)")
_NEG_RE = re.compile(r"\s+not\b|\bno longer\s+|\bnever\s+")
_ENTITY_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+(?:of|for|the|on|in)\s+[A-Z][a-z]+|\s+[A-Z][a-z]+){0,3}\b")
_ENTITY_STOP = {"The", "This", "That", "These", "Those", "It", "They", "We", "He", "She", "A", "An", "In", "On",
                "At", "For", "From", "With", "As", "By", "But", "And", "Our", "Their", "His", "Her", "Its",
                "There", "Here", "Today", "Under", "Over", "After", "Before", "During", "New", "More", "Most", "All",
                "Government", "Minister", "Secretary", "UK"} | set(MONTHS)

PARAPHRASES = [
    (r"\bannounced\b", "revealed"), (r"\brevealed\b", "announced"), (r"\bsaid\b", "stated"), (r"\bsays\b", "states"),
    (r"\bmore than\b", "over"), (r"\bover\b(?= \d)", "more than"),
    (r"\baround\b(?= [£$€]?\d)", "about"), (r"\babout\b(?= [£$€]?\d)", "around"),     # only before numbers
    (r"\bhelp\b", "support"), (r"\bhelping\b", "supporting"), (r"\blaunched\b", "rolled out"), (r"\bbegan\b", "started"),
    (r"\bimprove\b", "boost"), (r"\bimportant\b", "key"), (r"\breceive\b", "get"), (r"\bprovide\b", "offer"),
    (r"\bprovides\b", "offers"), (r"\bensure\b", "make sure"), (r"\bapproximately\b", "roughly"),
    (r"\bpeople\b", "individuals"), (r"\bmajor\b", "significant"), (r"\bcurrently\b", "at present"),
]
# Opposite words, so contradictions are not always the word "not" (a known give-away; Gururangan et al. 2018).
ANTONYMS = [("increase", "decrease"), ("increased", "decreased"), ("increases", "decreases"),
            ("increasing", "decreasing"), ("rise", "fall"), ("rises", "falls"), ("rose", "fell"),
            ("higher", "lower"), ("above", "below"), ("before", "after"),
            ("expand", "reduce"), ("expanded", "reduced"), ("expanding", "reducing"), ("largest", "smallest"),
            ("approved", "rejected"), ("opened", "closed"), ("strengthen", "weaken"), ("boost", "cut"),
            ("first", "last"), ("gain", "loss"), ("success", "failure"), ("allowed", "banned")]
_ANTONYM_MAP = {**{a: b for a, b in ANTONYMS}, **{b: a for a, b in ANTONYMS}}
_ANTONYM_RE = re.compile(r"\b(" + "|".join(sorted(_ANTONYM_MAP, key=len, reverse=True)) + r")\b", re.IGNORECASE)

# Fallback only (no donor sentences given). Templates leak: see the module docstring.
ADD_CLAUSES = [", with {n} new jobs expected", ", at an estimated cost of £{n} million",
               " and will be extended to {ent} next year", ", officials said, adding that the figure could double by {future}",
               ", the first move of its kind since {past}", ", a step welcomed by {ent}", " following a review that began in {past}"]
ADD_SENTENCES = ["The programme will also be rolled out in {ent} by {future}.",
                 "Officials expect the figure to rise to {n} within two years.",
                 "The plan was first proposed by {ent} in {past}.", "Around {n} people are expected to benefit.",
                 "A further review is planned for {future}.", "The move follows a similar scheme in {ent}."]

DEFAULT_PROBS = {"drop": 0.08, "contradict": 0.12, "add": 0.08, "paraphrase": 0.25, "revert": 0.35, "new": 0.25}


@dataclass(frozen=True)
class Unit:
    base: str                    # root-derived text (or a whole added sentence)
    extra: str = ""              # unsupported clause(s) appended to base
    root_idx: int | None = None  # which root sentence it descends from; None = added sentence
    contra_root: bool = False    # conflicts with the root
    add_root: bool = False       # carries information the root does not support

    @property
    def text(self) -> str:
        if not self.extra:
            return self.base
        if self.base and self.base[-1] in ".!?":
            return self.base[:-1] + self.extra + self.base[-1]
        return self.base + self.extra


# ---------------------------------------------------------------- donor sentences (real added text)
def load_donors(path: str = DEFAULT_DONORS, part: str = "train") -> list[str]:
    """Sentences (8-30 words) from donor stories. part: "train", "eval" or "all"."""
    if part not in ("train", "eval", "all"):
        raise ValueError("part must be train, eval or all")
    rows = [r for r in read_records(path) if part == "all" or r.get("part") == part]
    if not rows:
        raise ValueError(f"no donor stories with part={part!r} in {path}")
    return [s for r in rows for s in split_sentences(r["text"]) if 8 <= len(s.split()) <= 30 and s[-1] in ".!?"]


def donor_clause(sentence: str) -> str:
    """A real sentence turned into an appended clause: 'X happened.' -> ', and x happened'."""
    body = sentence.rstrip(".!? ")
    first = body.split()[0]
    if first.lower() in STOPWORDS or first in ("Around", "Over", "More", "Some", "Many"):
        body = body[0].lower() + body[1:]      # keep proper nouns and acronyms capitalised
    return ", and " + body


# ---------------------------------------------------------------- edits
def _fmt(value: float, like: str) -> str:
    decimals = len(like.split(".")[1]) if "." in like else 0
    return f"{value:,.{decimals}f}" if "," in like else f"{value:.{decimals}f}"


def _new_number(raw: str, is_year: bool, is_pct: bool, rng: random.Random) -> str:
    v = float(raw.replace(",", ""))
    if is_year:
        return str(int(v) + rng.choice((-3, -2, -1, 1, 2, 3)))
    if is_pct:
        nv = min(99.0, max(1.0, v + rng.choice((-1, 1)) * rng.randint(5, 25)))
        nv = nv if nv != v else (v + 7 if v < 90 else v - 7)
        return _fmt(nv, raw)
    nv = v * (rng.uniform(0.4, 0.8) if rng.random() < 0.5 else rng.uniform(1.25, 2.5))
    if "." not in raw:
        nv = round(nv)
    if nv == v or nv <= 0:
        nv = v + max(1, round(v * 0.3))
    return _fmt(nv, raw)


def edit_number(text: str, rng: random.Random) -> str | None:
    matches = list(_NUM_RE.finditer(text))
    if not matches:
        return None
    m = rng.choice(matches)
    raw = m.group(2)
    plain = raw.replace(",", "")
    is_year = not m.group(1) and not m.group(3) and plain.isdigit() and 1900 <= int(plain) <= 2100
    new = _new_number(raw, is_year, bool(m.group(3)), rng)
    return text[:m.start(2)] + new + text[m.end(2):]


def edit_month(text: str, rng: random.Random) -> str | None:
    matches = list(_MONTH_RE.finditer(text))
    if not matches:
        return None
    m = rng.choice(matches)
    new = rng.choice([x for x in MONTHS if x != m.group(1)])
    return text[:m.start()] + new + text[m.end():]


def edit_negation(text: str, rng: random.Random) -> str | None:
    if _NEG_RE.search(text):
        return _NEG_RE.sub("", text, count=1)      # "will not go" -> "will go", "is no longer open" -> "is open"
    matches = list(_AUX_RE.finditer(text))
    if not matches:
        return None
    m = rng.choice(matches)
    return text[:m.end()] + " not" + text[m.end():]


def edit_antonym(text: str, rng: random.Random) -> str | None:
    """Swap one word for its opposite ("increased" -> "decreased"), keeping a leading capital."""
    matches = list(_ANTONYM_RE.finditer(text))
    if not matches:
        return None
    m = rng.choice(matches)
    word = m.group(0)
    new = _ANTONYM_MAP[word.lower()]
    if word[0].isupper():
        new = new[0].upper() + new[1:]
    return text[:m.start()] + new + text[m.end():]


def entities(text: str) -> list[str]:
    """Capitalised names ("Lord Sarwar", "Department for Education", "Taiwan"), skipping sentence-initial words."""
    out = []
    for sent in split_sentences(text):
        for m in _ENTITY_RE.finditer(sent):
            words = m.group(0).split()
            if m.start() == 0:
                words = words[1:] if len(words) > 1 and words[0] in _ENTITY_STOP else words
                if len(words) == 1:
                    continue  # a lone capitalised first word is usually just the first word
            while words and words[0] in _ENTITY_STOP:
                words = words[1:]  # "The Department for Education" -> "Department for Education"
            while words and words[-1] in ("of", "for", "the", "on", "in"):
                words = words[:-1]
            ent = " ".join(words)
            if len(ent) >= 3 and ent not in _ENTITY_STOP and not any(w in MONTHS or w == "Between" for w in words):
                out.append(ent)
    return out


def edit_entity(text: str, pool: list[str], rng: random.Random) -> str | None:
    found = entities(text)
    if not found or len(pool) < 2:
        return None
    old = rng.choice(found)
    choices = [e for e in pool if e != old and e not in text]
    if not choices:
        return None
    return text.replace(old, rng.choice(choices), 1)


def paraphrase(text: str, rng: random.Random) -> str:
    options = [(p, r) for p, r in PARAPHRASES if re.search(p, text)]
    rng.shuffle(options)
    for p, r in options[:2]:
        text = re.sub(p, r, text, count=1)
    return text


def _fill(template: str, pool: list[str], rng: random.Random) -> str:
    return template.format(n=rng.randint(2, 950), ent=rng.choice(pool) if pool else "Leeds",
                           future=rng.randint(2027, 2031), past=rng.randint(2010, 2024))


def contradict(text: str, pool: list[str], rng: random.Random) -> str | None:
    edits = [lambda t: edit_number(t, rng), lambda t: edit_month(t, rng), lambda t: edit_negation(t, rng),
             lambda t: edit_antonym(t, rng), lambda t: edit_entity(t, pool, rng)]
    weights = [0.40, 0.12, 0.13, 0.15, 0.20]
    order = sorted(range(len(edits)), key=lambda i: rng.random() ** (1 / weights[i]), reverse=True)
    for i in order:
        new = edits[i](text)
        if new and new != text:
            return new
    return None


def _added_clause(pool, rng, donors):
    return donor_clause(rng.choice(donors)) if donors else _fill(rng.choice(ADD_CLAUSES), pool, rng)


def _added_sentence(pool, rng, donors):
    return rng.choice(donors) if donors else _fill(rng.choice(ADD_SENTENCES), pool, rng)


# ---------------------------------------------------------------- chains
def hop_step(parent: list[Unit], root: list[Unit], pool: list[str], rng: random.Random, probs: dict,
             donors: list[str] | None = None):
    """One transmission. Returns (child_units, child_labels, parent_omitted flags)."""
    child: list[Unit] = []
    labels: list[dict] = []
    parent_omitted = [False] * len(parent)
    for j, u in enumerate(parent):
        r = rng.random()
        p_drop, p_con, p_add, p_par = probs["drop"], probs["contradict"], probs["add"], probs["paraphrase"]
        if r < p_drop and len(parent) > 1:
            parent_omitted[j] = True
            continue
        lab = {"parent_contradiction": 0, "parent_addition": 0}
        if r < p_drop + p_con:
            if u.contra_root and u.root_idx is not None and not u.add_root and rng.random() < probs["revert"]:
                new = replace(root[u.root_idx])                       # back to the root's version
                lab["parent_contradiction"] = 1
            else:
                edited = contradict(u.base, pool, rng)
                if edited is None:
                    new = u
                else:
                    new = replace(u, base=edited, contra_root=u.root_idx is not None)
                    lab["parent_contradiction"] = 1
        elif r < p_drop + p_con + p_add:
            new = replace(u, extra=u.extra + _added_clause(pool, rng, donors), add_root=True)
            lab["parent_addition"] = 1
        elif r < p_drop + p_con + p_add + p_par:
            new = replace(u, base=paraphrase(u.base, rng))
        else:
            new = u
        child.append(new)
        labels.append(lab)
    if rng.random() < probs["new"]:
        pos = rng.randint(0, len(child))
        child.insert(pos, Unit(base=_added_sentence(pool, rng, donors), add_root=True))
        labels.insert(pos, {"parent_contradiction": 0, "parent_addition": 1})
    for u, lab in zip(child, labels):
        lab["root_contradiction"] = int(u.contra_root)
        lab["root_addition"] = int(u.add_root)
    return child, labels, parent_omitted


def make_chain(seed: dict, chain_id: str, pool: list[str], rng: random.Random, hops: int = 5,
               probs: dict | None = None, donors: list[str] | None = None) -> tuple[list[Item], list[dict]]:
    """One synthetic chain of `hops` hops. Returns standardized inputs and gold rows."""
    probs = {**DEFAULT_PROBS, **(probs or {})}
    seed_id = seed["seed_id"]
    root = [Unit(base=s, root_idx=i) for i, s in enumerate(split_sentences(seed["text"]))]
    root_mid = message_id(chain_id, 0, seed_id)
    root_claims = [Claim(f"{root_mid}-c{i:02d}", u.text) for i, u in enumerate(root, 1)]
    root_text = " ".join(u.text for u in root)
    parent, parent_claims, parent_text = root, root_claims, root_text
    items, gold = [], []
    for hop in range(1, hops + 1):
        child, labels, parent_omitted = hop_step(parent, root, pool, rng, probs, donors)
        mid = message_id(chain_id, hop, seed_id)
        child_claims = [Claim(f"{mid}-c{k:02d}", u.text) for k, u in enumerate(child, 1)]
        child_text = " ".join(u.text for u in child)
        items.append(Item(seed_id=seed_id, chain_id=chain_id, hop=hop, root_text=root_text, parent_text=parent_text,
                          child_text=child_text, chain_type="synthetic", child_claims=child_claims,
                          parent_claims=parent_claims, root_claims=root_claims))
        for c, lab in zip(child_claims, labels):
            gold.append({"row_type": "child_claim", "seed_id": seed_id, "chain_id": chain_id, "hop": hop,
                         "claim_id": c.claim_id, "child_claim": c.text, "labels": {k: lab[k] for k in LABELS},
                         "review_status": "synthetic"})
        for pc, omitted in zip(parent_claims, parent_omitted):
            gold.append({"row_type": "reference_claim", "seed_id": seed_id, "chain_id": chain_id, "hop": hop,
                         "reference_type": "parent", "reference_claim_id": pc.claim_id, "reference_claim": pc.text,
                         "labels": {"omitted": int(omitted)}, "review_status": "synthetic"})
        kept_roots = {u.root_idx for u in child}
        for i, rc in enumerate(root_claims):
            gold.append({"row_type": "reference_claim", "seed_id": seed_id, "chain_id": chain_id, "hop": hop,
                         "reference_type": "root", "reference_claim_id": rc.claim_id, "reference_claim": rc.text,
                         "labels": {"omitted": int(i not in kept_roots)}, "review_status": "synthetic"})
        parent, parent_claims, parent_text = child, child_claims, child_text
    return items, gold


def entity_pool(seeds: list[dict]) -> list[str]:
    """Names to swap in.
    - Multi-word names are always kept.
    - A one-word name must appear at least twice and never in lower case ("Scheme" and one-off words are dropped)."""
    lower_vocab = {w for s in seeds for w in re.findall(r"\b[a-z][a-z]+\b", s["text"])}
    counts = Counter(e for s in seeds for e in entities(s["text"]))
    return sorted(e for e, n in counts.items() if " " in e or (n >= 2 and e.lower() not in lower_vocab))


def make_dataset(seeds: list[dict], chains_per_seed: int = 4, hops: int = 5, seed: int = 18,
                 probs: dict | None = None, pool_seeds: list[dict] | None = None, donors: list[str] | None = None):
    """Synthetic chains for every seed. Names come from `pool_seeds` (default: the same seeds); added text comes
    from `donors` (real sentences, see load_donors). Without donors, templates are used (they leak)."""
    rng = random.Random(seed)
    pool = entity_pool(pool_seeds or seeds)
    items, gold = [], []
    for s in sorted(seeds, key=lambda x: x["seed_id"]):
        for k in range(1, chains_per_seed + 1):
            it, g = make_chain(s, f"SYN-{s['seed_id']}-{k}", pool, rng, hops=hops, probs=probs, donors=donors)
            items += it
            gold += g
    return items, gold
