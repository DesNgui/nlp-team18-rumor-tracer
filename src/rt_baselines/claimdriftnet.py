"""ClaimDriftNet v1: claim-level drift detection that fuses the parent and the root.

Built from the team's architecture notes (Htet Myat Ko Ko) and configs/models/claimdriftnet.yaml. For hop t with message
S_t, parent S_{t-1} and root S_0 it scores local drift D(S_{t-1}, S_t) and cumulative drift D(S_0, S_t):

  1. Claims        the sentences of S_t (v1). LLM atomic claims (Qwen3-4B-Instruct-2507) are the planned v2.
  2. Verification  per-claim contradiction and unsupported-addition probabilities against the parent and the root
                   from frozen NLI (DeBERTa-v3 base and large) and AlignScore, plus coverage-style omission scores,
                   read from a scored baseline run (the `message_scores` / `claim_scores` sheets).
  3. Facts         numbers, dates, named entities, negation, hedging, bounds, length and new or lost content words,
                   child against each reference (the factual features in the model config).
  4. Fusion        a local head for the parent labels and a cumulative head for the root labels. In the combined view
                   each head sees both references plus how far the parent itself has already drifted from the root,
                   which is what a single reference cannot know.

Two versions of step 4:
  claimdriftnet          (main) zero-shot fusion, no training: the cumulative head counts a root error if it is seen
                         directly or inherited (the parent already had it and this hop kept that part); the local head
                         uses the parent only (a "corrected back" term was tried and removed: a verifier that misses an
                         inherited error looks exactly like a correction). See fusion_scores().
  claimdriftnet_learned  a logistic regression per label on all features, trained and evaluated with 5-fold
                         cross-validation over passages (settings fixed in DEFAULTS before the first run). With 400
                         training hops per fold it overfits and scores below its own inputs; it is kept as a negative
                         result. The zero-shot rule was designed after that failure and not tuned on the results.
Hop number and model identity are deliberately NOT inputs: they would let a model learn the hop-4 shortcut instead of
checking content.

Evaluation reuses chainlog's protocol exactly (cross-validated thresholds, cluster bootstrap over passages, paired
differences), so the numbers compare directly with the baselines.

Usage (in the repo, CPU, about 4 minutes):
  python -m rt_baselines.claimdriftnet --scores results/baselines/baseline_scores_all_passages.xlsx
      --sheet-dir data/sheet --out runs/claimdriftnet          (one command; split here for width)
The message texts come from data/sheet/ (or, with --chain-log, from a Chain Log export). Only the learned variant
reads them; the main zero-shot model uses the verifier scores alone.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

from .chainlog import (MSG_LABELS, _ci, _folds, _group_stats, _mean_cols, _resamples, evaluate_messages,
                       tune_thresholds)
from .text import STOPWORDS

DEFAULTS = {"C": 1.0, "class_weight": "balanced", "folds": 5, "seed": 18, "n_boot": 10000, "n_auc": 2000}
VERIFIERS = {"alignscore": "as", "nli_DeBERTa-v3-base-mnli-fever-anli": "nb",
             "nli_DeBERTa-v3-large-mnli-fever-anli-ling-wanli": "nl", "sbert_cosine": "sb"}
VIEWS = ("parent", "root", "both", "both_nocross")
MODEL = "claimdriftnet"                 # zero-shot two-head fusion (the main model)
MODEL_LEARNED = "claimdriftnet_learned"  # learned fusion heads (overfits on 500 hops; reported as such)

# ---------------------------------------------------------------------------------------------- factual features
_NUMWORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
             "hundred": 100, "thousand": 1000, "million": 1e6, "billion": 1e9, "half": 0.5, "third": 3,
             "quarter": 4, "twice": 2, "double": 2, "doubling": 2, "triple": 3}
_NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)")
_MONTHS = {"january", "february", "march", "april", "may_month", "june", "july", "august", "september", "october",
           "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
_DAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "weekend", "tonight", "today",
         "tomorrow", "yesterday"}
_NEG = {"not", "no", "never", "without", "none", "neither", "nor", "cannot", "n't"}
_HEDGE = {"may", "might", "could", "possibly", "likely", "expected", "plans", "planned", "planning", "proposed",
          "proposes", "proposing", "aims", "aim", "would", "should", "potential", "potentially", "suggests"}
_BOUND = {"around", "about", "approximately", "nearly", "almost", "over", "more", "least", "up", "under", "fewer",
          "less", "roughly", "some", "most", "all", "every", "only"}
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def _numbers(text: str) -> set:
    out = {n.replace(",", "") for n in _NUM_RE.findall(text or "")}
    for w in _WORD_RE.findall((text or "").lower()):
        if w in _NUMWORDS:
            out.add(str(_NUMWORDS[w]))
    return out


def _words(text: str) -> list:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def _entities(text: str) -> set:
    """Capitalised words that do not start a sentence, and acronyms."""
    ents = set()
    for sent in re.split(r"(?<=[.!?])\s+", text or ""):
        toks = _WORD_RE.findall(sent)
        for i, t in enumerate(toks):
            if (t.isupper() and len(t) > 1) or (i > 0 and t[:1].isupper() and t.lower() not in STOPWORDS):
                ents.add(t.lower())
    return ents


def _content(text: str) -> set:
    return {w for w in _words(text) if len(w) > 2 and w not in STOPWORDS}


def factual(child: str, ref: str) -> dict:
    """Child against one reference: what is new in the child, what is lost from the reference."""
    wc, wr = _words(child), _words(ref)
    nc, nr = _numbers(child), _numbers(ref)
    ec, er = _entities(child), _entities(ref)
    cc, cr = _content(child), _content(ref)
    tc = set(wc) & (_MONTHS | _DAYS)
    tr = set(wr) & (_MONTHS | _DAYS)
    count = lambda ws, vocab: sum(w in vocab for w in ws)
    return {
        "num_new": len(nc - nr), "num_lost": len(nr - nc),
        "time_new": len(tc - tr), "time_lost": len(tr - tc),
        "ent_new": len(ec - er), "ent_lost": len(er - ec),
        "neg_delta": abs(count(wc, _NEG) - count(wr, _NEG)),
        "hedge_delta": count(wc, _HEDGE) - count(wr, _HEDGE),
        "bound_diff": len((set(wc) & _BOUND) ^ (set(wr) & _BOUND)),
        "content_new": len(cc - cr) / max(1, len(cc)), "content_lost": len(cr - cc) / max(1, len(cr)),
        "log_len_ratio": math.log((len(wc) + 1) / (len(wr) + 1)),
    }


# ---------------------------------------------------------------------------------------------- inputs
def _texts(chain_log_xlsx: str | None = None, sheet_dir: str | None = None) -> dict:
    """{(chain_id, hop): (root, parent, child)} from a Chain Log export or from data/sheet/hops.jsonl."""
    out = {}
    if sheet_dir:
        with open(os.path.join(sheet_dir, "hops.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    h = json.loads(line)
                    out[(h["chain_id"], int(h["hop"]))] = (h.get("root_text") or "", h.get("parent_text") or "",
                                                           h.get("child_text") or "")
        return out
    import openpyxl
    cl = openpyxl.load_workbook(chain_log_xlsx, read_only=True, data_only=True)
    rows = [list(x) for x in cl["Chain Log"].iter_rows(values_only=True)]
    I = {k: i for i, k in enumerate(rows[0]) if k}
    for r in rows[1:]:
        if r and r[0]:
            out[(r[I["chain_id"]], int(r[I["hop"]]))] = (str(r[I["root_text"]] or ""), str(r[I["parent_text"]] or ""),
                                                         str(r[I["child_text"]] or ""))
    return out


def load_inputs(scores_xlsx: str, chain_log_xlsx: str | None = None, sheet_dir: str | None = None) -> dict:
    """{(chain_id, hop): hop record} with texts, team flags, per-claim verification and omission scores."""
    import openpyxl
    wb = openpyxl.load_workbook(scores_xlsx, read_only=True)
    rows = wb["message_scores"].iter_rows(values_only=True)
    h = next(rows); ix = {k: i for i, k in enumerate(h)}
    hops = {}
    baseline_msg = {}
    for r in rows:
        key = (r[ix["chain_id"]], int(r[ix["hop"]]))
        rec = hops.setdefault(key, {"seed_id": r[ix["seed_id"]], "chain": r[ix["chain"]], "omission": {},
                                    "claims": defaultdict(dict), "gold": {}})
        if not rec["gold"]:
            rec["gold"] = {l: int(r[ix["team " + l]]) for l in MSG_LABELS if r[ix["team " + l]] is not None}
        model, ctx = r[ix["model"]], r[ix["context"]]
        baseline_msg[(model, ctx, key[0], key[1])] = {
            "scores": {l: (None if r[ix[l]] is None else float(r[ix[l]])) for l in MSG_LABELS},
            "thresholds": {l: 0.5 for l in MSG_LABELS}, "seed_id": rec["seed_id"]}
        if ctx == "both" and model in VERIFIERS:
            rec["omission"][VERIFIERS[model]] = (r[ix["parent_omission"]], r[ix["root_omission"]])
    rows = wb["claim_scores"].iter_rows(values_only=True)
    h = next(rows); ix = {k: i for i, k in enumerate(h)}
    for r in rows:
        if r[ix["context"]] != "both" or r[ix["model"]] not in VERIFIERS:
            continue
        key = (r[ix["chain_id"]], int(r[ix["hop"]]))
        cl = hops[key]["claims"][r[ix["claim_id"]]]
        cl["text"] = r[ix["child_claim"]]
        cl[VERIFIERS[r[ix["model"]]]] = tuple(None if r[ix[c]] is None else float(r[ix[c]]) for c in
                                              ("parent_contradiction", "parent_addition", "root_contradiction",
                                               "root_addition"))
    for key, (root, parent, child) in _texts(chain_log_xlsx, sheet_dir).items():
        if key in hops:
            hops[key].update(root=root, parent=parent, child=child)
    missing = [k for k, v in hops.items() if "child" not in v]
    if missing:
        raise SystemExit(f"No message text for {len(missing)} scored hops (e.g. {missing[:3]}): "
                         "use the Chain Log export or data/sheet/ that matches the scores workbook.")
    return {"hops": hops, "baseline_msg": baseline_msg}


# ---------------------------------------------------------------------------------------------- features
def _pool(vals: list) -> tuple:
    v = [x for x in vals if x is not None]
    if not v:
        return 0.0, 0.0, 0.0
    v = np.array(v, float)
    return float(v.max()), float(v.mean()), float((v > 0.5).mean())


def _verify(rec: dict, ref: str) -> dict:
    """Pooled claim-level verification of a hop's child against one reference (ref = 'parent' or 'root')."""
    j = 0 if ref == "parent" else 2
    out = {}
    for tag in VERIFIERS.values():
        con = [c[tag][j] for c in rec["claims"].values() if tag in c]
        add = [c[tag][j + 1] for c in rec["claims"].values() if tag in c]
        if tag != "sb":                              # Sentence-BERT cannot see contradictions
            out[f"{tag}_con_max"], out[f"{tag}_con_mean"], out[f"{tag}_con_share"] = _pool(con)
        out[f"{tag}_add_max"], out[f"{tag}_add_mean"], out[f"{tag}_add_share"] = _pool(add)
        om = rec["omission"].get(tag, (None, None))[0 if ref == "parent" else 1]
        out[f"{tag}_omit"] = 0.0 if om is None else float(om)
    return out


def hop_features(hops: dict, key: tuple, view: str) -> dict:
    rec = hops[key]
    f = {}
    if view in ("parent", "both", "both_nocross"):
        f.update({f"p_{k}": v for k, v in {**_verify(rec, "parent"), **factual(rec["child"], rec["parent"])}.items()})
    if view in ("root", "both", "both_nocross"):
        f.update({f"r_{k}": v for k, v in {**_verify(rec, "root"), **factual(rec["child"], rec["root"])}.items()})
    if view == "both":
        prev = hops.get((key[0], key[1] - 1))
        if prev is None:                             # hop 1: the parent is the root, so it has not drifted
            pr = {k: 0.0 for k in {**_verify(rec, "root"), **factual(rec["child"], rec["root"])}}
        else:
            pr = {**_verify(prev, "root"), **factual(prev["child"], rec["root"])}
        f.update({f"pr_{k}": v for k, v in pr.items()})
        f["parent_is_root"] = float(prev is None)
        for k in ("as_con_max", "nb_con_max", "nl_con_max", "as_omit", "nb_omit", "num_lost", "num_new", "ent_lost"):
            f[f"delta_{k}"] = f[f"r_{k}"] - f[f"pr_{k}"]   # drift new at this hop = child-vs-root minus parent-vs-root
    return f


# ---------------------------------------------------------------------------------------------- training
def cross_val_scores(hops: dict, view: str, cfg: dict = DEFAULTS) -> dict:
    """Out-of-fold P(label) for every hop: {key: {label: prob}}."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    keys = sorted(k for k in hops if hops[k]["gold"])
    names = sorted(hop_features(hops, keys[0], view))
    X = np.array([[hop_features(hops, k, view)[n] for n in names] for k in keys], float)
    passages = sorted({hops[k]["seed_id"] for k in keys})
    fold = _folds(passages, cfg["folds"], cfg["seed"])
    g = np.array([fold[hops[k]["seed_id"]] for k in keys])
    out = {k: {} for k in keys}
    for label in MSG_LABELS:
        y = np.array([hops[k]["gold"][label] for k in keys], int)
        p = np.zeros(len(keys))
        for f in sorted(set(g)):
            tr, te = g != f, g == f
            if len(set(y[tr])) < 2:
                p[te] = y[tr].mean()
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"],
                                                                     max_iter=5000))
            clf.fit(X[tr], y[tr])
            p[te] = clf.predict_proba(X[te])[:, 1]
        for k, v in zip(keys, p):
            out[k][label] = float(v)
    return out, names


# ---------------------------------------------------------------------------------------------- zero-shot fusion
ENSEMBLE = ("as", "nb", "nl")          # AlignScore, NLI-base, NLI-large: the entailment verifiers


def _direct(rec: dict, ref: str) -> dict:
    """Ensemble verification of a hop's child against one reference: mean over the 3 entailment verifiers of the
    highest claim-level contradiction / addition score, and of the omission score."""
    v = _verify(rec, ref)
    return {x: float(np.mean([v[f"{t}_{x}"] for t in ENSEMBLE])) for x in ("con_max", "add_max", "omit")}


def _noisy_or(a: float, b: float) -> float:
    return 1 - (1 - a) * (1 - b)


def fusion_scores(hops: dict) -> dict:
    """{view: {key: {label: score}}} for ClaimDriftNet's zero-shot fusion (no training, nothing tuned on labels).

    parent / root: the verifier ensemble against that one reference, for every label (as the baselines' single
    contexts). both: the two heads of the architecture, each using both references:
      cumulative head (root labels)  a root error is either seen directly (child vs root) or inherited: the parent
                                     already had it (parent vs root, scored at the previous hop) and this hop did
                                     not change that part (child vs parent);
      local head (parent labels)     child vs parent. A first version also counted "corrections back to the root"
                                     (parent wrong about the root, child right again), but a verifier that misses an
                                     inherited error at this hop looks exactly like a correction, and it misses 52 of
                                     the 75 carried-over root contradictions, so that term raised false alarms
                                     (parent-contradiction AUROC 0.673 -> 0.630). It was removed; see the tests."""
    out = {v: {} for v in ("parent", "root", "both")}
    for key, rec in hops.items():
        if not rec["gold"]:
            continue
        cp, cr = _direct(rec, "parent"), _direct(rec, "root")
        prev = hops.get((key[0], key[1] - 1))
        pr = _direct(prev, "root") if prev is not None else {"con_max": 0.0, "add_max": 0.0, "omit": 0.0}
        single = lambda d: {"contradiction": d["con_max"], "addition": d["add_max"], "omission": d["omit"]}
        sp, sr = single(cp), single(cr)
        out["parent"][key] = {f"{ref}_{t}": sp[t] for ref in ("parent", "root") for t in sp}
        out["root"][key] = {f"{ref}_{t}": sr[t] for ref in ("parent", "root") for t in sr}
        out["both"][key] = {
            "parent_contradiction": cp["con_max"],
            "parent_addition": cp["add_max"],
            "parent_omission": cp["omit"],
            "root_contradiction": _noisy_or(cr["con_max"], pr["con_max"] * (1 - cp["con_max"])),    # inherited
            "root_addition": _noisy_or(cr["add_max"], pr["add_max"] * (1 - cp["omit"])),          # inherited unless dropped
            "root_omission": _noisy_or(cr["omit"], pr["omit"]),                                      # a lost root fact stays lost
        }
    return out


# ---------------------------------------------------------------------------------------------- evaluation
def _status(p, r):
    return {(1, 1): "new", (0, 1): "carried", (1, 0): "corrected", (0, 0): "none"}[(p, r)]


def change_status(gold: dict, dec: dict, seed_of: dict, C: np.ndarray, passages: list) -> dict:
    """Macro-F1 over new / carried / corrected / none, pooled over the 3 change types, with a 95% interval."""
    ST = ["new", "carried", "corrected", "none"]
    pidx = {p: i for i, p in enumerate(passages)}
    cnt = np.zeros((len(passages), len(ST), 3))
    for key, g in gold.items():
        for t in ("contradiction", "addition", "omission"):
            gs = _status(g["parent_" + t], g["root_" + t])
            ps = _status(dec[key]["parent_" + t], dec[key]["root_" + t])
            i = pidx[seed_of[key]]
            for j, s in enumerate(ST):
                cnt[i, j] += ((ps == s) * (gs == s), (ps == s) * (gs != s), (ps != s) * (gs == s))
    f1 = lambda tp, fp, fn: np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) > 0)
    tot = cnt.sum(0)
    per = f1(tot[:, 0], tot[:, 1], tot[:, 2])
    s3 = (C @ cnt.reshape(len(passages), -1)).reshape(len(C), len(ST), 3)
    boot = f1(s3[..., 0], s3[..., 1], s3[..., 2]).mean(1)
    return {"macro_f1": round(float(per.mean()), 4), "ci95": _ci(boot), "per_status": dict(zip(ST, np.round(per, 3).tolist())),
            "boot": boot}


def run(scores_xlsx: str, chain_log_xlsx: str | None, out_dir: str, cfg: dict = DEFAULTS,
        sheet_dir: str | None = None) -> dict:
    data = load_inputs(scores_xlsx, chain_log_xlsx, sheet_dir)
    hops = data["hops"]
    gold = {k: v["gold"] for k, v in hops.items() if v["gold"]}
    seed_of = {k: v["seed_id"] for k, v in hops.items()}
    msg = dict(data["baseline_msg"])
    feature_names = {}
    for view, scores in fusion_scores(hops).items():                 # the main model: zero-shot two-head fusion
        for key, sc in scores.items():
            msg[(MODEL, view, key[0], key[1])] = {"scores": sc, "thresholds": {l: 0.5 for l in MSG_LABELS},
                                                  "seed_id": seed_of[key]}
    for view in VIEWS:                                               # the learned variant, reported as a negative result
        probs, names = cross_val_scores(hops, view, cfg)
        feature_names[view] = names
        for key, pr in probs.items():
            msg[(MODEL_LEARNED, view, key[0], key[1])] = {"scores": pr, "thresholds": {l: 0.5 for l in MSG_LABELS},
                                                          "seed_id": seed_of[key]}
    decisions, _ = tune_thresholds(msg, gold, k=cfg["folds"], seed=cfg["seed"])
    passages = sorted({seed_of[k] for k in gold})
    C = _resamples(passages, cfg["n_boot"], cfg["seed"])
    stats = _group_stats(msg, gold, decisions, passages, C, cfg["n_auc"])
    results = evaluate_messages(msg, gold, decisions=decisions, _stats=stats)

    def diff(a, b, cols):
        sa, sb = stats[a], stats[b]
        out = {"f1": round(float(sa["f1"][cols].mean() - sb["f1"][cols].mean()), 4),
               "f1_ci95": _ci(sa["f1_boot"][:, cols].mean(1) - sb["f1_boot"][:, cols].mean(1))}
        ac = [k for k in cols if not np.isnan(sa["auroc"][k]) and not np.isnan(sb["auroc"][k])]
        if ac:
            out["auroc"] = round(float(sa["auroc"][ac].mean() - sb["auroc"][ac].mean()), 4)
            out["auroc_ci95"] = _ci(_mean_cols(sa["auc_boot"], ac) - _mean_cols(sb["auc_boot"], ac))
        return out

    P, R, ALL = [0, 1, 2], [3, 4, 5], list(range(6))
    exp2 = {m: {"root labels: both - root": diff((m, "both"), (m, "root"), R),
                "parent labels: both - parent": diff((m, "both"), (m, "parent"), P)} for m in (MODEL, MODEL_LEARNED)}
    exp2[MODEL_LEARNED]["root labels: both - both without cross features"] = diff((MODEL_LEARNED, "both"),
                                                                                  (MODEL_LEARNED, "both_nocross"), R)
    exp2[MODEL_LEARNED]["parent labels: both - both without cross features"] = diff((MODEL_LEARNED, "both"),
                                                                                    (MODEL_LEARNED, "both_nocross"), P)
    versus = {f"{a} - {b}": diff((a, "both"), (b, "both"), ALL) for a in (MODEL, MODEL_LEARNED) for b in
              ("alignscore", "nli_DeBERTa-v3-base-mnli-fever-anli", "nli_DeBERTa-v3-large-mnli-fever-anli-ling-wanli")}
    status = {name: change_status(gold, {k: decisions[(m, ctx, k[0], k[1])] for k in gold}, seed_of, C, passages)
              for name, (m, ctx) in {"ClaimDriftNet": (MODEL, "both"),
                                     "ClaimDriftNet (learned)": (MODEL_LEARNED, "both"),
                                     "NLI-base": ("nli_DeBERTa-v3-base-mnli-fever-anli", "both"),
                                     "AlignScore": ("alignscore", "both")}.items()}
    status_diff = {f"ClaimDriftNet - {b}": _ci(status["ClaimDriftNet"]["boot"] - status[b]["boot"])
                   for b in ("NLI-base", "AlignScore", "ClaimDriftNet (learned)")}
    for v in status.values():
        v.pop("boot")
    report = {"config": cfg, "n_hops": len(gold), "n_passages": len(passages),
              "learned_features": {v: len(n) for v, n in feature_names.items()},
              "results": [r for r in results if r["model"] in (MODEL, MODEL_LEARNED, "alignscore",
                                                               "nli_DeBERTa-v3-base-mnli-fever-anli",
                                                               "nli_DeBERTa-v3-large-mnli-fever-anli-ling-wanli")],
              "exp2_matched": exp2, "both_minus_baseline": versus, "change_status": status,
              "change_status_diff_ci95": status_diff}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(os.path.join(out_dir, "hop_scores.jsonl"), "w", encoding="utf-8") as fh:
        for (m, ctx, cid, hop), v in sorted(msg.items()):
            if m in (MODEL, MODEL_LEARNED):
                fh.write(json.dumps({"model": m, "chain_id": cid, "hop": hop, "view": ctx, "scores": v["scores"],
                                     "decisions": decisions[(m, ctx, cid, hop)]}) + "\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", required=True, help="baseline results workbook (message_scores + claim_scores)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sheet-dir", help="data/sheet/ (import-sheet output) for the message texts")
    src.add_argument("--chain-log", help="team Chain Log export used for that run")
    ap.add_argument("--out", default="runs/claimdriftnet")
    a = ap.parse_args(argv)
    rep = run(a.scores, a.chain_log, a.out, sheet_dir=a.sheet_dir)
    for r in rep["results"]:
        print(f"{r['model'][:22]:22} {r['context']:13} AUROC {r.get('mean_auroc')} {r.get('mean_auroc_ci95')} "
              f"F1 {r.get('macro_f1')} {r.get('macro_f1_ci95')}")
    print(json.dumps({k: rep[k] for k in ("exp2_matched", "both_minus_baseline", "change_status",
                                          "change_status_diff_ci95")}, indent=1))


if __name__ == "__main__":
    main()
