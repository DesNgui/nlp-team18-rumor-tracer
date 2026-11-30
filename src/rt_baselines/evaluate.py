"""Scoring: per-label P/R/F1, macro-F1 over the 4 labels, and bootstrap 95% CIs resampled by source family.

- A score at or above the record's decision threshold (default 0.5) counts as a positive prediction.
  A missing score (None, e.g. SBERT cosine has no contradiction score) counts as a negative.
- F1 is computed on pooled counts; a label with no gold positives and no predicted positives gets F1 = 0.
- Resampling unit = seed_id (a seed and all its chains), because claims from one seed are not independent.
- compare_contexts answers the research question for one model:
      parent labels: macro-F1(both) - macro-F1(parent only)
      root labels:   macro-F1(both) - macro-F1(root only)
  with a paired bootstrap (the same resampled families for both systems).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .schema import LABEL_KEY, LABELS

PARENT_LABELS = tuple(l for l in LABELS if l.startswith("parent"))
ROOT_LABELS = tuple(l for l in LABELS if l.startswith("root"))


def _f1(tp, fp, fn):
    tp, fp, fn = np.asarray(tp, float), np.asarray(fp, float), np.asarray(fn, float)
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(denom), where=denom > 0)


def _decide(score, threshold) -> int:
    return int(score is not None and score >= threshold)


def group_records(records: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in records:
        groups[(r["model"], r.get("model_version", ""), r["context"])].append(r)
    return groups


def family_counts(records: list[dict], claim_gold: dict, labels=LABELS):
    """{seed_id: array (len(labels), 3) of [tp, fp, fn]}, plus the number of matched claims."""
    counts: dict = defaultdict(lambda: np.zeros((len(labels), 3)))
    n = 0
    for r in records:
        th = r.get("decision_thresholds") or {}
        for c in r["claims"]:
            g = claim_gold.get((r["chain_id"], int(r["hop"]), c["claim_id"]))
            if g is None:
                continue
            n += 1
            for k, label in enumerate(labels):
                ref, kind = LABEL_KEY[label]
                p = _decide((c.get(ref) or {}).get(kind), th.get(label, 0.5))
                y = g[label]
                family = r.get("seed_id") or r["chain_id"]
                counts[family][k] += (p * y, p * (1 - y), (1 - p) * y)
    return dict(counts), n


def _bootstrap_macro(counts: dict, families: list, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    arr = np.stack([counts.get(f, 0 * next(iter(counts.values()))) for f in families])  # (F, L, 3)
    idx = rng.integers(0, len(families), size=(n_boot, len(families)))
    s = arr[idx].sum(axis=1)                                                         # (B, L, 3)
    return _f1(s[..., 0], s[..., 1], s[..., 2]).mean(axis=1)


def evaluate_group(records: list[dict], claim_gold: dict, omission_gold: dict | None = None,
                   n_boot: int = 10000, seed: int = 18) -> dict:
    counts, n = family_counts(records, claim_gold)
    r0 = records[0]
    out = {"model": r0["model"], "model_version": r0.get("model_version", ""), "context": r0["context"],
           "n_claims": n, "n_families": len(counts)}
    if not counts:
        out["note"] = "no predictions match the gold labels (check chain_id, hop and claim_id)"
        return out
    tot = sum(counts.values())
    f1s = _f1(tot[:, 0], tot[:, 1], tot[:, 2])
    for k, label in enumerate(LABELS):
        tp, fp, fn = tot[k]
        out[label] = {"f1": round(float(f1s[k]), 4),
                      "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                      "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
                      "support": int(tp + fn), "predicted": int(tp + fp)}
    out["macro_f1"] = round(float(f1s.mean()), 4)
    fams = sorted(counts)
    if len(fams) > 1 and n_boot:
        boot = _bootstrap_macro(counts, fams, n_boot, np.random.default_rng(seed))
        out["macro_f1_ci95"] = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]
    else:
        out["macro_f1_ci95"] = None
    if omission_gold:
        tp = fp = fn = 0
        for r in records:
            th = (r.get("decision_thresholds") or {}).get("omitted", 0.5)
            for o in r.get("omissions", []):
                g = omission_gold.get((r["chain_id"], int(r["hop"]), o["reference_type"], o["reference_claim_id"]))
                if g is None:
                    continue
                p = _decide(o["omitted"], th)
                tp += p and g
                fp += p and not g
                fn += (not p) and g
        if tp + fp + fn:
            out["omitted"] = {"f1": round(float(_f1(tp, fp, fn)), 4), "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                              "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0, "support": int(tp + fn)}
    return out


def evaluate(records: list[dict], claim_gold: dict, omission_gold: dict | None = None,
             n_boot: int = 10000, seed: int = 18) -> list[dict]:
    return [evaluate_group(g, claim_gold, omission_gold, n_boot, seed)
            for _, g in sorted(group_records(records).items())]


def compare_contexts(records: list[dict], claim_gold: dict, n_boot: int = 10000, seed: int = 18) -> list[dict]:
    """Paired bootstrap of both-vs-single differences, per model. This is the hypothesis test."""
    by_model = defaultdict(dict)
    for (model, version, ctx), g in group_records(records).items():
        by_model[(model, version)][ctx] = g
    out = []
    for (model, version), ctxs in sorted(by_model.items()):
        if "both" not in ctxs:
            continue
        row = {"model": model, "model_version": version}
        for single, labels in (("parent", PARENT_LABELS), ("root", ROOT_LABELS)):
            if single not in ctxs:
                continue
            cb, _ = family_counts(ctxs["both"], claim_gold, labels)
            cs, _ = family_counts(ctxs[single], claim_gold, labels)
            fams = sorted(set(cb) | set(cs))
            if not fams:
                continue
            zero = np.zeros((len(labels), 3))
            B = np.stack([cb.get(f, zero) for f in fams])
            S = np.stack([cs.get(f, zero) for f in fams])
            point = float(_f1(*B.sum(0).T).mean() - _f1(*S.sum(0).T).mean())
            res = {"diff": round(point, 4), "ci95": None, "p_one_sided": None}
            if len(fams) > 1 and n_boot:
                idx = np.random.default_rng(seed).integers(0, len(fams), size=(n_boot, len(fams)))
                sb, ss = B[idx].sum(1), S[idx].sum(1)
                d = _f1(sb[..., 0], sb[..., 1], sb[..., 2]).mean(1) - _f1(ss[..., 0], ss[..., 1], ss[..., 2]).mean(1)
                res["ci95"] = [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
                res["p_one_sided"] = round(float((d <= 0).mean()), 4)   # share of resamples where both is not better
            row[f"both_minus_{single}"] = res
        row["hypothesis_supported"] = bool(
            all(row.get(f"both_minus_{s}", {}).get("ci95") and row[f"both_minus_{s}"]["ci95"][0] > 0
                for s in ("parent", "root")))
        out.append(row)
    return out
