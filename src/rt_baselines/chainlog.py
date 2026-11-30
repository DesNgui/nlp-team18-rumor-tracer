"""Read the team's chain log ("NLP RumourTracer Chain Log.xlsx") and score it at message level.

What it reads (typed cells only, never formula results, which are blank after a script saves the file):
  Sources:   seed_id, assigned_to, source_url, root_text
  Chain Log: seed_id, chain_id, chain_type (human_ai / ai_only), hop, author, child_text, the 6 flags, status, notes
  Setup:     the model used at each hop
The parent of hop k is the child_text of hop k-1 in the same chain; the parent of hop 1 is the root.

Message-level scores (what the sheet's flags are about) come from the claim-level predictions:
  contradiction / addition = the highest score over the message's claims (one bad claim flags the message);
  omission                 = the highest "dropped" score over the reference's claims.
A message counts as flagged when that score reaches a decision threshold.

Thresholds. The models' own thresholds come from synthetic training chains and do not transfer well to real
retellings, so when the sheet has flags the thresholds are tuned on them, honestly: the flagged passages are split
into k groups (Chain A and Chain B of a passage stay together), and each group is judged with the threshold that
maximises F1 on the other groups. No message's own flag ever sets the threshold that judges it.

Evaluation. AUROC (threshold-free) and macro-F1, each with a 95% interval from resampling passages. The
both-vs-single comparison (Exp 2) uses the same resampled passages for both contexts (paired cluster bootstrap).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .base import best_f1_threshold
from .schema import LABEL_KEY, LABELS, Item, item_from_dict
from .text import normalize_ws

MSG_LABELS = ("parent_contradiction", "parent_addition", "parent_omission",
              "root_contradiction", "root_addition", "root_omission")
CHAIN_TYPE_MAP = {"human_ai": "human_ai", "ai_only": "ai_ai", "ai_ai": "ai_ai"}
NEEDED_LOG = ("seed_id", "chain_id", "chain_type", "hop", "author", "child_text")
NEEDED_SRC = ("seed_id", "root_text")


@dataclass
class ChainRow:
    excel_row: int
    seed_id: str
    chain_id: str
    chain_type: str          # as written in the sheet
    hop: int
    author: str
    child_text: str
    flags: dict = field(default_factory=dict)   # label -> 0/1 (only filled flags)
    status: str = ""
    notes: str = ""
    model: str = ""


def _table(ws) -> tuple[list[str], list[tuple]]:
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h or "").strip() for h in rows[0]]
    return header, rows[1:]


def _flag(v):
    if v in (None, ""):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f in (0.0, 1.0) else None


def read_chain_log(path: str):
    """Returns (rows, sources). rows: ChainRow list; sources: {seed_id: {"assigned_to", "url", "root_text", ...}}."""
    from openpyxl import load_workbook
    try:
        wb = load_workbook(path, read_only=True, data_only=False)
    except PermissionError:
        raise SystemExit(f"Cannot open {path}: it is probably open in Excel. Save and close it (or copy it) and retry.")
    for name in ("Chain Log", "Sources"):
        if name not in wb.sheetnames:
            raise SystemExit(f"{path}: no sheet named {name!r} (found {wb.sheetnames})")
    hdr, data = _table(wb["Sources"])
    missing = [h for h in NEEDED_SRC if h not in hdr]
    if missing:
        raise SystemExit(f"Sources sheet: missing column(s) {missing}")
    ix = {h: i for i, h in enumerate(hdr)}
    sources = {}
    for r in data:
        if not r or r[ix["seed_id"]] in (None, ""):
            continue
        sid = str(r[ix["seed_id"]]).strip()
        get = lambda h: r[ix[h]] if h in ix and ix[h] < len(r) else None
        sources[sid] = {"assigned_to": str(get("assigned_to") or "").strip(), "url": str(get("source_url") or "").strip(),
                        "publisher": str(get("publisher") or "").strip(), "title": str(get("title") or "").strip(),
                        "root_text": normalize_ws(str(get("root_text") or ""))}
    models = {}
    if "Setup" in wb.sheetnames:
        for r in wb["Setup"].iter_rows(min_row=2, max_row=6, values_only=True):
            if r and isinstance(r[0], (int, float)):
                models[int(r[0])] = f"{r[1]} ({r[2]})" if len(r) > 2 and r[2] else str(r[1])
    hdr, data = _table(wb["Chain Log"])
    missing = [h for h in NEEDED_LOG if h not in hdr]
    if missing:
        raise SystemExit(f"Chain Log sheet: missing column(s) {missing}")
    ix = {h: i for i, h in enumerate(hdr)}
    rows = []
    for n, r in enumerate(data, 2):
        if not r or r[ix["chain_id"]] in (None, ""):
            continue
        get = lambda h: r[ix[h]] if h in ix and ix[h] < len(r) else None
        author = str(get("author") or "").strip()
        hop = int(float(get("hop")))
        rows.append(ChainRow(
            excel_row=n, seed_id=str(get("seed_id")).strip(), chain_id=str(get("chain_id")).strip(),
            chain_type=str(get("chain_type")).strip(), hop=hop, author=author,
            child_text=normalize_ws(str(get("child_text") or "")),
            flags={l: f for l in MSG_LABELS if (f := _flag(get(l))) is not None},
            status=str(get("status") or "").strip(), notes=str(get("notes") or "").strip(),
            model="human" if author == "human" else models.get(hop, "")))
    wb.close()
    return rows, sources


def select_rows(rows: list[ChainRow], sources: dict, member: str | None = None, seeds: str | None = None,
                first: int = 0) -> list[ChainRow]:
    """member: name in Sources.assigned_to (e.g. "Zhi Kai"); seeds: "seed_021-seed_030" or "seed_021,seed_022";
    first: keep only the first N chains of each chain type (0 = all)."""
    keep = rows
    if member:
        want = {s for s, v in sources.items() if v["assigned_to"].lower() == member.lower()}
        if not want:
            names = sorted({v["assigned_to"] for v in sources.values() if v["assigned_to"]})
            raise SystemExit(f"No seeds assigned to {member!r}. Names in the Sources sheet: {names}")
        keep = [r for r in keep if r.seed_id in want]
    if seeds:
        if "-" in seeds and "," not in seeds:
            lo, hi = (s.strip() for s in seeds.split("-", 1))
            keep = [r for r in keep if lo <= r.seed_id <= hi]
        else:
            want = {s.strip() for s in seeds.split(",")}
            keep = [r for r in keep if r.seed_id in want]
    if first > 0:
        chosen = set()
        for ctype in sorted({r.chain_type for r in keep}):
            chosen |= set(sorted({r.chain_id for r in keep if r.chain_type == ctype})[:first])
        keep = [r for r in keep if r.chain_id in chosen]
    return keep


def build_items(rows: list[ChainRow], sources: dict) -> tuple[list[Item], list[tuple[str, str]]]:
    """Standardized inputs for every filled hop whose parent and root exist. Also returns (row_id, reason) skips."""
    by_chain = defaultdict(dict)
    for r in rows:
        by_chain[r.chain_id][r.hop] = r
    items, skipped = [], []
    for cid in sorted(by_chain):
        hops = by_chain[cid]
        for hop in sorted(hops):
            r = hops[hop]
            rid = f"{cid}_h{hop}"
            if not r.child_text:
                continue
            root = sources.get(r.seed_id, {}).get("root_text", "")
            if not root:
                skipped.append((rid, f"{r.seed_id} has no root_text in Sources"))
                continue
            if hop == 1:
                parent = root
            else:
                prev = hops.get(hop - 1)
                if prev is None or not prev.child_text:
                    skipped.append((rid, f"hop {hop - 1} of {cid} is empty, so this hop has no parent"))
                    continue
                parent = prev.child_text
            ctype = CHAIN_TYPE_MAP.get(r.chain_type.lower())
            if ctype is None:
                skipped.append((rid, f"chain_type {r.chain_type!r} not understood"))
                continue
            items.append(item_from_dict({"seed_id": r.seed_id, "chain_id": cid, "hop": hop, "root_text": root,
                                         "parent_text": parent, "child_text": r.child_text, "chain_type": ctype}))
    return items, skipped


def message_gold(rows: list[ChainRow]) -> dict:
    """{(chain_id, hop): {label: 0/1}} for every row with at least one flag filled."""
    return {(r.chain_id, r.hop): dict(r.flags) for r in rows if r.flags}


def message_scores(records: list[dict]) -> dict:
    """{(model, context, chain_id, hop): {"scores": {label: float|None}, "thresholds": {label: float}}}."""
    out = {}
    for rec in records:
        th = rec.get("decision_thresholds") or {}
        scores, thresholds = {}, {}
        for label in LABELS:
            ref, kind = LABEL_KEY[label]
            vals = [c[ref][kind] for c in rec["claims"] if (c.get(ref) or {}).get(kind) is not None]
            scores[label] = max(vals) if vals else None
            thresholds[label] = th.get(label, 0.5)
        for ref in ("parent", "root"):
            vals = [o["omitted"] for o in rec.get("omissions", []) if o["reference_type"] == ref]
            scores[f"{ref}_omission"] = max(vals) if vals else None
            thresholds[f"{ref}_omission"] = th.get("omitted", 0.5)
        out[(rec["model"], rec["context"], rec["chain_id"], int(rec["hop"]))] = {
            "scores": scores, "thresholds": thresholds, "seed_id": rec.get("seed_id")}
    return out


def _f1(tp, fp, fn):
    tp, fp, fn = (np.asarray(x, float) for x in (tp, fp, fn))
    d = 2 * tp + fp + fn
    return np.divide(2 * tp, d, out=np.zeros_like(d), where=d > 0)


def _auroc(pairs) -> float | None:
    """Threshold-free ranking quality (0.5 = chance, 1 = perfect). None unless both classes are present.
    Ties count half (Mann-Whitney U)."""
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def _weighted_auroc(scores, y, W) -> np.ndarray:
    """AUROC for every row of weights W (resamples x messages); a weight is how often the message's passage was drawn.
    Ties count half, as in _auroc. NaN where a resample has only one class."""
    scores, y, W = np.asarray(scores, float), np.asarray(y, int), np.asarray(W, float)
    u, inv = np.unique(scores, return_inverse=True)
    onehot = np.zeros((len(scores), len(u)))
    onehot[np.arange(len(scores)), inv] = 1.0
    wp = (W * (y == 1)) @ onehot                       # weight of positives at each distinct score
    wn = (W * (y == 0)) @ onehot
    below = np.cumsum(wn, axis=1) - wn                 # negative weight strictly below each score
    num = (wp * (below + 0.5 * wn)).sum(axis=1)
    den = wp.sum(axis=1) * wn.sum(axis=1)
    return np.divide(num, den, out=np.full(len(W), np.nan), where=den > 0)


def _folds(passages, k: int, seed: int) -> dict:
    """Passage -> fold. Shuffled once with a fixed seed; both chains of a passage always share a fold."""
    order = sorted(passages)
    np.random.default_rng(seed).shuffle(order)
    return {p: i % k for i, p in enumerate(order)}


def _best_threshold(s, y) -> float:
    """Threshold that maximises F1; +inf (flag nothing) if there are no positives, -inf if all are positive."""
    y = np.asarray(y, int)
    if y.sum() == 0:
        return float("inf")
    if y.sum() == len(y):
        return float("-inf")
    return best_f1_threshold(s, y)


def _passage(key, v) -> str:
    return v.get("seed_id") or key[2]


def tune_thresholds(msg: dict, gold: dict, k: int = 5, seed: int = 18) -> tuple[dict, dict]:
    """Decision thresholds tuned on the sheet's flags, cross-validated by passage.

    For each (model, context, flag), the flagged passages are split into k groups. A flagged message is judged with
    the threshold that maximises F1 on the other k-1 groups (out-of-fold), so its own flag never sets its threshold.
    Messages without that flag are judged with the threshold tuned on all flagged messages ("final"). A flag with
    team flags from fewer than 2 passages, or with no positives, keeps the model's synthetic-data threshold.

    Returns (decisions {(model, ctx, chain_id, hop): {label: 0/1}},
             thresholds {(model, ctx, label): {"final", "folds", "synthetic", "source", "n_messages"}})."""
    passages = sorted({_passage(key, v) for key, v in msg.items() if (key[2], key[3]) in gold})
    fold = _folds(passages, k, seed)
    groups = defaultdict(list)
    for key, v in msg.items():
        groups[(key[0], key[1])].append((key, v))
    decisions = {key: {} for key in msg}
    thresholds = {}
    for (model, ctx), entries in groups.items():
        for label in MSG_LABELS:
            synth = entries[0][1]["thresholds"][label]
            lab = [(key, _passage(key, v), v["scores"][label], gold[(key[2], key[3])][label]) for key, v in entries
                   if label in gold.get((key[2], key[3]), {}) and v["scores"][label] is not None]
            oof, folds_t = {}, []
            if all(v["scores"][label] is None for _, v in entries):
                final, source = synth, "not tuned: the model cannot score this flag in this context"
            elif len({p for _, p, _, _ in lab}) < 2 or not any(y for *_, y in lab):
                final, source = synth, "synthetic training data (too few team flags to tune on)"
            else:
                s = np.array([x[2] for x in lab], float)
                y = np.array([x[3] for x in lab], int)
                f = np.array([fold[x[1]] for x in lab])
                final = _best_threshold(s, y)
                for g in sorted(set(f)):
                    t = _best_threshold(s[f != g], y[f != g])
                    folds_t.append(t)
                    for i in np.where(f == g)[0]:
                        oof[lab[i][0]] = int(s[i] >= t)
                source = f"team flags, {len(set(f))}-fold by passage"
            thresholds[(model, ctx, label)] = {"final": final, "folds": folds_t, "synthetic": synth,
                                               "source": source, "n_messages": len(lab)}
            for key, v in entries:
                sc = v["scores"][label]
                decisions[key][label] = 0 if sc is None else oof.get(key, int(sc >= final))
    return decisions, thresholds


def _group_stats(msg: dict, gold: dict, decisions: dict | None, passages: list, C: np.ndarray | None,
                 n_auc: int) -> dict:
    """Per (model, context): counts per passage, point metrics and bootstrap arrays on the shared resamples C."""
    pidx = {p: i for i, p in enumerate(passages)}
    groups = defaultdict(list)
    for key, v in msg.items():
        groups[(key[0], key[1])].append((key, v))
    out = {}
    L = len(MSG_LABELS)
    for (model, ctx), entries in groups.items():
        counts = np.zeros((len(passages), L, 3))
        seen = np.zeros(L, dtype=bool)
        scorable = np.array([any(v["scores"][l] is not None for _, v in entries) for l in MSG_LABELS])
        ranked = defaultdict(list)                     # label -> [(score, gold, passage index)]
        n = 0
        for key, v in entries:
            g = gold.get((key[2], key[3]))
            if not g:
                continue
            n += 1
            for k, label in enumerate(MSG_LABELS):
                if label not in g:
                    continue
                seen[k] = True
                s = v["scores"][label]
                if decisions is not None:
                    p = decisions[key][label]
                else:
                    p = int(s is not None and s >= v["thresholds"][label])
                y = g[label]
                counts[pidx[_passage(key, v)], k] += (p * y, p * (1 - y), (1 - p) * y)
                if s is not None:
                    ranked[label].append((s, y, pidx[_passage(key, v)]))
        tot = counts.sum(axis=0)
        st = {"model": model, "context": ctx, "n": n, "n_passages": int((counts.sum(axis=(1, 2)) > 0).sum()),
              "seen": seen, "scorable": scorable, "tot": tot, "f1": _f1(tot[:, 0], tot[:, 1], tot[:, 2]),
              "auroc": np.array([np.nan if (a := _auroc([(s, y) for s, y, _ in ranked[l]])) is None else a
                                 for l in MSG_LABELS]),
              "f1_boot": None, "auc_boot": None}
        if C is not None and n:
            s3 = (C @ counts.reshape(len(passages), -1)).reshape(len(C), L, 3)
            st["f1_boot"] = _f1(s3[..., 0], s3[..., 1], s3[..., 2])
            auc = np.full((min(n_auc, len(C)), L), np.nan)
            for k, label in enumerate(MSG_LABELS):
                r = ranked[label]
                if r and not np.isnan(st["auroc"][k]):
                    auc[:, k] = _weighted_auroc([x[0] for x in r], [x[1] for x in r], C[:len(auc)][:, [x[2] for x in r]])
            st["auc_boot"] = auc
        out[(model, ctx)] = st
    return out


def _resamples(passages: list, n_boot: int, seed: int) -> np.ndarray | None:
    """(n_boot x passages) draw counts: each row resamples the passages with replacement. Shared by every model and
    context, which makes the context comparison paired."""
    if len(passages) < 2 or not n_boot:
        return None
    idx = np.random.default_rng(seed).integers(0, len(passages), size=(n_boot, len(passages)))
    C = np.zeros((n_boot, len(passages)))
    np.add.at(C, (np.repeat(np.arange(n_boot), len(passages)), idx.ravel()), 1)
    return C


def _ci(x) -> list | None:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)] if len(x) else None


def _mean_cols(a: np.ndarray, cols) -> np.ndarray:
    """Row-wise mean over the chosen columns, ignoring NaN (a resample where a flag has one class only)."""
    sub = a[:, cols]
    ok = ~np.isnan(sub)
    return np.divide(np.where(ok, sub, 0).sum(axis=1), ok.sum(axis=1), out=np.full(len(a), np.nan),
                     where=ok.sum(axis=1) > 0)


def evaluate_messages(msg: dict, gold: dict, n_boot: int = 10000, seed: int = 18, decisions: dict | None = None,
                      n_auc: int = 2000, _stats: dict | None = None) -> list[dict]:
    """Per (model, context): F1 per flag and macro-F1 over the flags that have gold, AUROC per flag and mean AUROC,
    each with a 95% interval from resampling passages (AUROC uses the first n_auc resamples).
    decisions: {key: {label: 0/1}} from tune_thresholds; None = the models' own (synthetic-data) thresholds."""
    if _stats is None:
        passages = sorted({_passage(k, v) for k, v in msg.items() if (k[2], k[3]) in gold})
        _stats = _group_stats(msg, gold, decisions, passages, _resamples(passages, n_boot, seed), n_auc)
    results = []
    for (model, ctx), st in sorted(_stats.items()):
        res = {"model": model, "context": ctx, "n_messages": st["n"], "n_seeds": st["n_passages"]}
        if not st["n"]:
            res["note"] = "no flagged messages to compare with"
            results.append(res)
            continue
        used = np.where(st["seen"])[0]
        aucd = [k for k in used if not np.isnan(st["auroc"][k])]
        for k in used:
            tp, fp, fn = st["tot"][k]
            res[MSG_LABELS[k]] = {"f1": round(float(st["f1"][k]), 4), "support": int(tp + fn), "predicted": int(tp + fp),
                                  "auroc": None if np.isnan(st["auroc"][k]) else round(float(st["auroc"][k]), 4)}
        res["macro_f1"] = round(float(st["f1"][used].mean()), 4)
        res["mean_auroc"] = round(float(st["auroc"][aucd].mean()), 4) if aucd else None
        res["macro_f1_ci95"] = _ci(st["f1_boot"][:, used].mean(axis=1)) if st["f1_boot"] is not None else None
        res["mean_auroc_ci95"] = _ci(_mean_cols(st["auc_boot"], aucd)) if st["auc_boot"] is not None and aucd else None
        results.append(res)
    return results


def compare_contexts_messages(stats: dict) -> list[dict]:
    """Exp 2 at message level: does judging against both references beat one? For every model and single context,
    the difference both - single in macro-F1 and in mean AUROC, with a paired 95% interval (both contexts are
    evaluated on the same resampled passages).
      "all flags":    every flag that has team flags; a flag the single context cannot score counts as F1 = 0;
      "shared flags": only flags both contexts can score (the fairer, harder test)."""
    out = []
    for (model, ctx), sb in sorted(stats.items()):
        if ctx != "both" or not sb["n"]:
            continue
        for single in ("parent", "root"):
            ss = stats.get((model, single))
            if not ss or not ss["n"]:
                continue
            for which in ("all flags", "shared flags"):
                cols = np.where(sb["seen"] & ((sb["scorable"] & ss["scorable"]) if which == "shared flags" else True))[0]
                if not len(cols):
                    continue
                r = {"model": model, "single": single, "flags": which, "labels": [MSG_LABELS[k] for k in cols],
                     "n_messages": sb["n"], "n_passages": sb["n_passages"],
                     "f1_both": round(float(sb["f1"][cols].mean()), 4), "f1_single": round(float(ss["f1"][cols].mean()), 4)}
                r["f1_diff"] = round(r["f1_both"] - r["f1_single"], 4)
                if sb["f1_boot"] is not None:
                    d = sb["f1_boot"][:, cols].mean(axis=1) - ss["f1_boot"][:, cols].mean(axis=1)
                    r["f1_diff_ci95"] = _ci(d)
                    r["share_not_better"] = round(float((d <= 0).mean()), 4)
                acols = [k for k in cols if not np.isnan(sb["auroc"][k]) and not np.isnan(ss["auroc"][k])]
                if acols:
                    r["auroc_both"] = round(float(sb["auroc"][acols].mean()), 4)
                    r["auroc_single"] = round(float(ss["auroc"][acols].mean()), 4)
                    r["auroc_diff"] = round(r["auroc_both"] - r["auroc_single"], 4)
                    if sb["auc_boot"] is not None:
                        r["auroc_diff_ci95"] = _ci(_mean_cols(sb["auc_boot"], acols) - _mean_cols(ss["auc_boot"], acols))
                verdict = lambda ci: ("both better" if ci and ci[0] > 0 else "both worse" if ci and ci[1] < 0
                                      else "no clear difference" if ci else "")
                r["verdict"] = verdict(r.get("f1_diff_ci95"))
                r["verdict_auroc"] = verdict(r.get("auroc_diff_ci95"))
                out.append(r)
    return out


def length_reference_auroc(items: list[Item], gold: dict) -> dict:
    """AUROC of the word-count change alone, per flag: omission = how much shorter than the reference,
    addition = how much longer. Contradiction is left out (length says nothing about it)."""
    by = {(it.chain_id, it.hop): it for it in items}
    out = {}
    for label in MSG_LABELS:
        ref, kind = label.split("_", 1)
        if kind == "contradiction":
            continue
        pairs = []
        for key, g in gold.items():
            it = by.get(key)
            if it is None or label not in g:
                continue
            change = len(it.child_text.split()) / max(1, len(it.reference_text(ref).split())) - 1
            pairs.append((-change if kind == "omission" else change, g[label]))
        a = _auroc(pairs)
        if a is not None:
            out[label] = a
    return out


def _thr_cell(t):
    return None if t is None or not np.isfinite(t) else round(float(t), 4)


def write_scores_workbook(path: str, rows: list[ChainRow], items: list[Item], records: list[dict], gold: dict,
                          skipped: list, model_info: list[dict], n_boot: int = 10000, note: str = "",
                          folds: int = 5, seed: int = 18, n_auc: int = 2000) -> dict:
    """The score workbook Koko asked for, at the level of the sheet's flags. With flags in the sheet, thresholds are
    tuned on them (cross-validated by passage) and the both-vs-single test is added."""
    from datetime import date
    from openpyxl import Workbook
    from .excel import CHAIN_NAME, _sheet
    msg = message_scores(records)
    by_key = {(r.chain_id, r.hop): r for r in rows}
    ctx_order = {"parent": 0, "root": 1, "both": 2}
    order = lambda mc: (mc[0], ctx_order.get(mc[1], 9))
    wb = Workbook()
    wb.remove(wb.active)
    scored = {(k[2], k[3]) for k in msg}
    gold = {k: g for k, g in gold.items() if k in scored}          # flagged rows that could not be scored drop out
    passages = sorted({_passage(k, v) for k, v in msg.items() if (k[2], k[3]) in gold})
    C = _resamples(passages, n_boot, seed) if gold else None
    if gold:
        decisions, thresholds = tune_thresholds(msg, gold, folds, seed)
        stats = _group_stats(msg, gold, decisions, passages, C, n_auc)
        metrics = {(m["model"], m["context"]): m for m in evaluate_messages(msg, gold, _stats=stats)}
        synth = {(m["model"], m["context"]): m for m in evaluate_messages(
            msg, gold, _stats=_group_stats(msg, gold, None, passages, C, 0))}
        comparisons = compare_contexts_messages(stats)
    else:
        thresholds, metrics, synth, comparisons = {}, {}, {}, []
        floors = {}
        decisions = {key: {l: int(v["scores"][l] is not None and v["scores"][l] >= v["thresholds"][l])
                           for l in MSG_LABELS} for key, v in msg.items()}
    groups = defaultdict(list)
    for key, v in msg.items():
        groups[(key[0], key[1])].append(key)
    # summary
    head = ["model", "context", "messages scored"]
    if gold:
        head += ["messages with team flags", "passages", "mean AUROC", "AUROC CI 2.5%", "AUROC CI 97.5%",
                 "macro-F1", "F1 CI 2.5%", "F1 CI 97.5%"]
        head += [f"AUROC {l}" for l in MSG_LABELS] + [f"F1 {l}" for l in MSG_LABELS]
    head += [f"% flagged {l}" for l in MSG_LABELS]
    srows = []
    for (model, ctx), keys in sorted(groups.items(), key=lambda kv: order(kv[0])):
        row = [model, ctx, len(keys)]
        if gold:
            m = metrics.get((model, ctx), {})
            row += [m.get("n_messages"), m.get("n_seeds"), m.get("mean_auroc")] + (m.get("mean_auroc_ci95") or [None, None])
            row += [m.get("macro_f1")] + (m.get("macro_f1_ci95") or [None, None])
            row += [m.get(l, {}).get("auroc") for l in MSG_LABELS] + [m.get(l, {}).get("f1") for l in MSG_LABELS]
        for l in MSG_LABELS:
            d = [decisions[k][l] for k in keys if msg[k]["scores"][l] is not None]
            row.append(round(100 * sum(d) / len(d), 1) if d else None)
        srows.append(row)
    if gold:
        # floor to beat: flag every message. F1 = 2p / (1 + p) for a flag that is 1 on a share p of messages.
        f1_all = {}
        for l in MSG_LABELS:
            ys = [g[l] for g in gold.values() if l in g]
            if ys:
                f1_all[l] = round(2 * np.mean(ys) / (1 + np.mean(ys)), 4)
        srows.append(["reference: flag every message", "-", len(scored), len(gold), len(passages), 0.5, None, None,
                      round(float(np.mean(list(f1_all.values()))), 4) if f1_all else None, None, None]
                     + [0.5 if l in f1_all else None for l in MSG_LABELS] + [f1_all.get(l) for l in MSG_LABELS]
                     + [100.0] * len(MSG_LABELS))
        # a second floor, for AUROC: word count alone (shorter -> omission, longer -> addition). A model should
        # beat it; contradiction has no length signal.
        auc_len = length_reference_auroc(items, gold)
        floors = {"flag_every_message": {"macro_f1": round(float(np.mean(list(f1_all.values()))), 4) if f1_all else None,
                                         "f1": f1_all, "mean_auroc": 0.5},
                  "length_only": {"mean_auroc": round(float(np.mean(list(auc_len.values()))), 4) if auc_len else None,
                                  "auroc": auc_len, "flags": sorted(auc_len)}}
        srows.append(["reference: length change only", "-", len(scored), len(gold), len(passages),
                      round(float(np.mean(list(auc_len.values()))), 4) if auc_len else None, None, None, None, None, None]
                     + [auc_len.get(l) for l in MSG_LABELS] + [None] * (2 * len(MSG_LABELS)))
    _sheet(wb, "summary", head, srows, widths={"model": 28})
    if gold:
        # both vs single (Exp 2)
        head = ["model", "both vs", "flags compared", "messages", "passages", "macro-F1 both", "macro-F1 single",
                "F1 difference", "F1 diff CI 2.5%", "F1 diff CI 97.5%", "share of resamples both not better",
                "mean AUROC both", "mean AUROC single", "AUROC difference", "AUROC diff CI 2.5%", "AUROC diff CI 97.5%",
                "verdict (F1)", "verdict (AUROC)", "which flags"]
        crow = [[c["model"], c["single"], c["flags"], c["n_messages"], c["n_passages"], c["f1_both"], c["f1_single"],
                 c["f1_diff"]] + (c.get("f1_diff_ci95") or [None, None]) + [c.get("share_not_better"),
                 c.get("auroc_both"), c.get("auroc_single"), c.get("auroc_diff")] + (c.get("auroc_diff_ci95") or [None, None])
                + [c["verdict"], c["verdict_auroc"], ", ".join(c["labels"])] for c in comparisons]
        _sheet(wb, "both_vs_single", head, crow, widths={"model": 16, "which flags": 60, "verdict (F1)": 18,
                                                          "verdict (AUROC)": 18})
        # thresholds
        head = ["model", "context", "flag", "threshold used", "tuned on", "messages tuned on", "per-fold thresholds",
                "synthetic-data threshold"]
        trows = [[m, c, l, _thr_cell(t["final"]), t["source"], t["n_messages"],
                  ", ".join("none" if not np.isfinite(x) else f"{x:.3f}" for x in t["folds"]), _thr_cell(t["synthetic"])]
                 for (m, c, l), t in sorted(thresholds.items(), key=lambda kv: (order(kv[0][:2]), MSG_LABELS.index(kv[0][2])))]
        _sheet(wb, "thresholds", head, trows, widths={"model": 16, "flag": 20, "tuned on": 34, "per-fold thresholds": 40})
        # F1 with the models' own thresholds, for comparison
        head = ["model", "context", "macro-F1", "F1 CI 2.5%", "F1 CI 97.5%"] + [f"F1 {l}" for l in MSG_LABELS]
        frows = [[m["model"], m["context"], m.get("macro_f1")] + (m.get("macro_f1_ci95") or [None, None])
                 + [m.get(l, {}).get("f1") for l in MSG_LABELS]
                 for (mm, cc), m in sorted(synth.items(), key=lambda kv: order(kv[0])) if "macro_f1" in m]
        _sheet(wb, "f1_synthetic_thresholds", head, frows, widths={"model": 16})
    # message scores
    head = ["chain", "chain_id", "seed_id", "hop", "written by", "model", "context"] + list(MSG_LABELS)
    head += [f"model says {l}" for l in MSG_LABELS] + [f"team {l}" for l in MSG_LABELS] + ["child_text"]
    mrows = []
    for key, v in sorted(msg.items(), key=lambda kv: (kv[0][2], kv[0][3], kv[0][0], ctx_order.get(kv[0][1], 9))):
        model, ctx, cid, hop = key
        r = by_key.get((cid, hop))
        g = gold.get((cid, hop), {})
        mrows.append([CHAIN_NAME.get(CHAIN_TYPE_MAP.get(r.chain_type.lower(), ""), r.chain_type) if r else "", cid,
                      r.seed_id if r else "", hop, r.model if r else "", model, ctx]
                     + [None if v["scores"][l] is None else round(v["scores"][l], 4) for l in MSG_LABELS]
                     + [None if v["scores"][l] is None else decisions[key][l] for l in MSG_LABELS]
                     + [g.get(l) for l in MSG_LABELS] + [r.child_text if r else ""])
    _sheet(wb, "message_scores", head, mrows, widths={"child_text": 90, "chain_id": 12, "written by": 22},
           wrap_cols=("child_text",), score_cols=MSG_LABELS)
    # claim scores
    head = ["chain_id", "hop", "claim_id", "child_claim", "model", "context"] + list(LABELS) + ["parent_match", "root_match"]
    crows = []
    for rec in sorted(records, key=lambda r: (r["chain_id"], r["hop"], r["model"], ctx_order.get(r["context"], 9))):
        for c in rec["claims"]:
            crows.append([rec["chain_id"], rec["hop"], c["claim_id"], c["child_claim"], rec["model"], rec["context"]]
                         + [(c.get(LABEL_KEY[l][0]) or {}).get(LABEL_KEY[l][1]) for l in LABELS]
                         + [c.get("parent_match"), c.get("root_match")])
    _sheet(wb, "claim_scores", head, crows, widths={"child_claim": 60, "parent_match": 45, "root_match": 45, "claim_id": 20},
           wrap_cols=("child_claim", "parent_match", "root_match"), score_cols=LABELS)
    # chains
    seen, chrows = set(), []
    for it in sorted(items, key=lambda i: (i.chain_id, i.hop)):
        if it.chain_id not in seen:
            chrows.append([CHAIN_NAME.get(it.chain_type, it.chain_type), it.chain_id, it.seed_id, 0, "root", it.root_text])
            seen.add(it.chain_id)
        r = by_key.get((it.chain_id, it.hop))
        chrows.append([CHAIN_NAME.get(it.chain_type, it.chain_type), it.chain_id, it.seed_id, it.hop,
                       r.model if r else "", it.child_text])
    _sheet(wb, "chains", ["chain", "chain_id", "seed_id", "hop", "written by", "text"], chrows,
           widths={"text": 110, "written by": 22}, wrap_cols=("text",))
    # skipped + about
    _sheet(wb, "skipped", ["row", "reason"], skipped, widths={"row": 14, "reason": 80})
    about = [["generated", str(date.today())], ["data", note],
             ["scores", "0-1. Contradiction/addition = highest score over the message's sentences; omission = highest "
                        "'dropped' score over the reference's sentences. Blank = the model cannot score it."],
             ["tfidf_lr", "word overlap with the reference + a classifier trained on labelled examples: probability of each flag"],
             ["sbert_cosine", "1 - meaning similarity to the closest reference sentence; cannot see contradictions"],
             ["sbert_lr", "meaning vectors + a trained classifier: probability of each flag"],
             ["nli_zeroshot", "contradiction = P(contradiction); addition = P(neutral: the reference does not say it)"],
             ["alignscore", "contradiction = P(contradicted); addition = P(not stated); omission = 1 - P(aligned)"],
             ["contexts", "parent = compared with the parent only; root = with the root only; both = with both"],
             ["team flags", "the 6 flags typed in the Chain Log (blank flags are left out). Every metric compares the "
                            "model with them."],
             ["AUROC", "how well the score ranks flagged messages above unflagged ones: 0.5 = chance, 1 = perfect. "
                       "Needs no threshold, so it is the fairest way to compare models."],
             ["thresholds", f"tuned on the team flags with {folds}-fold cross-validation by passage: each group of "
                            "passages is judged with the threshold that maximises F1 on the other groups, so no "
                            "message's own flag sets its threshold. Messages without team flags use the threshold "
                            "tuned on all flagged messages. See the thresholds sheet."
                            if gold else "the model's own threshold from synthetic training data (no team flags yet)"],
             ["macro-F1", "mean F1 over the flags that have team flags; a flag the model cannot score counts as 0"],
             ["CI", f"95% interval from {n_boot} resamples of whole passages (Chain A and B together); AUROC intervals "
                    f"use the first {min(n_auc, n_boot)}. They show the spread from which passages happened to be "
                    "chosen, not from re-tuning the thresholds."],
             ["both_vs_single", "Exp 2: macro-F1 and mean AUROC of 'both' minus 'parent' or 'root', on the same "
                                "resampled passages (paired). 'shared flags' keeps only flags both contexts can score. "
                                "'both better' = the whole 95% interval of the difference is above 0 (verdicts for F1 and for AUROC)."],
             ["f1_synthetic_thresholds", "F1 with the models' own thresholds from synthetic training data, to show "
                                         "how much tuning on real flags matters"],
             ["reference rows", "two floors a model should beat. 'flag every message': its F1 is what marking every "
                                "hop 'yes' gets. 'length change only': AUROC of word count alone (shorter = omission, "
                                "longer = addition), averaged over 4 flags because length says nothing about "
                                "contradiction."],
             ["% flagged / model says", "1 = the score reaches the threshold used (out-of-fold for flagged messages)"]]
    for info in model_info:
        about.append([f"model {info.get('model')}", ", ".join(f"{k}={v}" for k, v in info.items() if k != "model")])
    _sheet(wb, "about", ["field", "value"], about, widths={"field": 22, "value": 120}, wrap_cols=("value",))
    wb.save(path)
    return {"messages": len({(k[2], k[3]) for k in msg}), "metrics": list(metrics.values()),
            "comparisons": comparisons, "thresholds": thresholds, "floors": floors}
