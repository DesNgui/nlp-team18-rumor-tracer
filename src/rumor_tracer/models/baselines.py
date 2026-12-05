"""Baselines on the team's chains: train, score, evaluate.

Data: `data/sheet/` from `rumor_tracer import-sheet` (sources.csv + hops.jsonl). The models and the statistics live in
the `rt_baselines` package (src/rt_baselines, its own tests in tests/baselines/); this module connects them to the repo.

    train  runs/models/<model>.pkl         learned baselines, trained on synthetic chains from GOV.UK passages that
                                           are NOT in the sheet (the leak guard), so no scored passage is seen in training
    score  runs/<run>/preds.jsonl          sentence-level scores for every hop, in the parent / root / both contexts
           runs/<run>/config.json          what was scored, with which models, from which import
    eval   runs/<run>/scores.xlsx          the score workbook (summary, both_vs_single, thresholds, message scores, ...)
           runs/<run>/metrics.json         the same numbers as JSON
           runs/<run>/tables.md, .tex      report tables: Exp 1 (which model) and Exp 2 (both vs one reference)

Message scores are the highest sentence score, to match the sheet's whole-message flags. With team flags present,
decision thresholds are tuned on them with cross-validation by passage, AUROC and macro-F1 get 95% intervals from
resampling passages, and Exp 2 is a paired comparison on the same resampled passages (rt_baselines.chainlog).
"""
from __future__ import annotations

import csv
import json
import subprocess
import time
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

from rumor_tracer.paths import ROOT, RUNS
from rumor_tracer.sheet import SHEET_DIR

MODELS_DIR = RUNS / "models"
LEARNED = ("tfidf_lr", "sbert_cosine", "sbert_lr")
DEFAULT_MODELS = "tfidf_lr,sbert_cosine,sbert_lr"
CONTEXT_ORDER = ("parent", "root", "both")


# ---------------------------------------------------------------- data

def read_sheet(sheet_dir: Path = SHEET_DIR):
    """The imported sheet as rt_baselines ChainRows + a sources dict, the same shapes `read_chain_log` returns."""
    from rt_baselines.chainlog import MSG_LABELS, ChainRow
    from rt_baselines.text import normalize_ws
    sheet_dir = Path(sheet_dir)
    src, hops = sheet_dir / "sources.csv", sheet_dir / "hops.jsonl"
    if not (src.exists() and hops.exists()):
        raise SystemExit(f"No imported sheet in {sheet_dir}. Run: python -m rumor_tracer import-sheet <export.xlsx>")
    sources = {}
    with open(src, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sources[r["seed_id"]] = {"assigned_to": (r.get("assigned_to") or "").strip(),
                                     "url": (r.get("source_url") or "").strip(),
                                     "publisher": (r.get("publisher") or "").strip(),
                                     "title": (r.get("title") or "").strip(),
                                     "root_text": normalize_ws(r.get("root_text") or "")}
    rows = []
    with open(hops, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            h = json.loads(line)
            flags = {k: int(v) for k, v in (h.get("labels") or {}).items() if k in MSG_LABELS and v in (0, 1)}
            author = (h.get("author") or "").strip()
            rows.append(ChainRow(
                excel_row=n, seed_id=h["seed_id"], chain_id=h["chain_id"], chain_type=h["chain_type"],
                hop=int(h["hop"]), author=author, child_text=normalize_ws(h.get("child_text") or ""), flags=flags,
                status=h.get("status") or "", notes=h.get("notes") or "",
                model="human" if author == "human" else (h.get("model_version") or h.get("model") or "")))
    return rows, sources


def _select(rows, sources, member=None, seed_range=None, first=0):
    from rt_baselines.chainlog import build_items, message_gold, select_rows
    chosen = select_rows(rows, sources, member, seed_range, first)
    items, skipped = build_items(chosen, sources)
    return chosen, items, skipped, message_gold(chosen)


def _models(names: str, nli_models: str | None, alignscore_size: str, weights_dir: Path, retrain: bool,
            chains_per_seed: int, seed: int, sources: dict):
    from rt_baselines.cli import DEFAULT_SEEDS, _chainlog_models
    a = Namespace(models=names, nli_model=nli_models, alignscore_size=alignscore_size, weights_dir=str(weights_dir),
                  retrain=retrain, seeds_file=DEFAULT_SEEDS, chains_per_seed=chains_per_seed, seed=seed)
    return _chainlog_models(a, sources)


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


def _finite(x):
    """JSON has no infinity: a threshold of +inf (flag nothing) or -inf (flag everything) is written as null."""
    return None if x is None or x != x or abs(x) == float("inf") else round(float(x), 4)


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------- commands

def train(models: str = DEFAULT_MODELS, sheet_dir: Path = SHEET_DIR, weights_dir: Path = MODELS_DIR,
          retrain: bool = False, chains_per_seed: int = 4, seed: int = 18) -> list:
    """Train (or load) the learned baselines. Zero-shot models (NLI, AlignScore) need no training."""
    names = [n.strip() for n in models.split(",") if n.strip()]
    unknown = [n for n in names if n not in LEARNED]
    if unknown:
        raise SystemExit(f"Only learned baselines are trained: {', '.join(LEARNED)}. "
                         f"{', '.join(unknown)} run zero-shot (just use `score`).")
    _, sources = read_sheet(sheet_dir)
    return _models(",".join(names), None, "large", Path(weights_dir), retrain, chains_per_seed, seed, sources)


def score(run: str, models: str = DEFAULT_MODELS, nli_models: str | None = None, alignscore_size: str = "large",
          sheet_dir: Path = SHEET_DIR, member: str | None = None, seed_range: str | None = None, first: int = 0,
          weights_dir: Path = MODELS_DIR, retrain: bool = False, chains_per_seed: int = 4, seed: int = 18,
          overwrite: bool = False) -> Path:
    """Score every filled hop of the selection in the 3 contexts -> runs/<run>/preds.jsonl + config.json."""
    from rt_baselines.schema import CONTEXTS, write_jsonl
    out = RUNS / run
    if (out / "preds.jsonl").exists() and not overwrite:
        raise SystemExit(f"{out} already has predictions. Pick a new --run name or pass --overwrite.")
    rows, sources = read_sheet(sheet_dir)
    chosen, items, skipped, gold = _select(rows, sources, member, seed_range, first)
    print(f"{len(rows)} hops imported; selected {len(chosen)}; {len(items)} can be scored; {len(gold)} have team flags")
    for rid, why in skipped:
        print(f"  skipped {rid}: {why}")
    if not items:
        raise SystemExit("Nothing to score: no filled hops in the selection.")
    records, info = [], []
    for m in _models(models, nli_models, alignscore_size, Path(weights_dir), retrain, chains_per_seed, seed, sources):
        t = time.time()
        records += m.predict_all(items, CONTEXTS)
        info.append(m.describe())
        print(f"  {m.name}: scored {len(items)} hops x 3 contexts in {time.time() - t:.0f}s")
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "preds.jsonl", records)
    report = {}
    if (Path(sheet_dir) / "import_report.json").exists():
        report = json.loads((Path(sheet_dir) / "import_report.json").read_text(encoding="utf-8"))
    config = {"run": run, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git_commit": _git_commit(), "sheet_dir": _rel(Path(sheet_dir)),
              "sheet_imported_at": report.get("imported_at"),
              "selection": {"member": member, "seed_range": seed_range, "first": first},
              "models": info, "contexts": list(CONTEXTS), "hops_scored": len(items), "hops_with_flags": len(gold),
              "skipped": skipped}
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"-> {_rel(out)}/preds.jsonl")
    return out


def evaluate(run: str, sheet_dir: Path = SHEET_DIR, bootstrap: int = 10000, folds: int = 5, seed: int = 18) -> dict:
    """Metrics for a scored run against the team's flags -> scores.xlsx, metrics.json, tables.md, tables.tex."""
    from rt_baselines.chainlog import write_scores_workbook
    from rt_baselines.schema import read_records
    out = RUNS / run
    if not (out / "preds.jsonl").exists():
        raise SystemExit(f"No predictions in {out}. Run: python -m rumor_tracer score --run {run}")
    config = json.loads((out / "config.json").read_text(encoding="utf-8")) if (out / "config.json").exists() else {}
    sel = config.get("selection") or {}
    records = read_records(str(out / "preds.jsonl"))
    rows, sources = read_sheet(sheet_dir)
    chosen, items, skipped, gold = _select(rows, sources, sel.get("member"), sel.get("seed_range"), sel.get("first", 0))
    scored = {(r["chain_id"], int(r["hop"])) for r in records}
    items = [it for it in items if (it.chain_id, it.hop) in scored]
    if not gold:
        print("No team flags in the selection yet: writing scores only, no metrics.")
    res = write_scores_workbook(str(out / "scores.xlsx"), chosen, items, records, gold, skipped,
                                config.get("models") or [], bootstrap,
                                note=f"run {run}; sheet imported {config.get('sheet_imported_at')}", folds=folds,
                                seed=seed)
    metrics = {"run": run, "bootstrap": bootstrap, "folds": folds, "seed": seed,
               "hops_with_flags": len(gold), "passages_with_flags": len({r.seed_id for r in chosen if r.flags}),
               "metrics": res["metrics"], "comparisons": res["comparisons"], "floors": res.get("floors", {}),
               "thresholds": [{"model": m, "context": c, "flag": f, "used": _finite(t["final"]),
                               "synthetic": _finite(t["synthetic"]), "tuned_on": t["source"],
                               "messages": t["n_messages"], "per_fold": [_finite(x) for x in t["folds"]]}
                              for (m, c, f), t in res["thresholds"].items()]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    md, tex = tables(metrics)
    (out / "tables.md").write_text(md, encoding="utf-8")
    (out / "tables.tex").write_text(tex, encoding="utf-8")
    print(f"-> {_rel(out)}/scores.xlsx, metrics.json, tables.md, tables.tex")
    return metrics


# ---------------------------------------------------------------- report tables

DISPLAY = {"tfidf_lr": "TF-IDF + LR", "sbert_cosine": "SBERT cosine", "sbert_lr": "SBERT + LR",
           "alignscore": "AlignScore", "nli_zeroshot": "DeBERTa-v3 NLI"}


def display_name(name: str) -> str:
    if name in DISPLAY:
        return DISPLAY[name]
    if name.startswith("nli_"):                     # several NLI checkpoints: nli_<checkpoint name>
        ck = name[4:]
        size = "large" if "large" in ck else "base" if "base" in ck else ck
        return f"DeBERTa-v3 NLI ({size})" if "DeBERTa" in ck else f"NLI ({ck})"
    return name


def _ci(v, ci, signed=False):
    if v is None:
        return "–"
    f = (lambda x: f"{x:+.3f}".replace("-", "−")) if signed else (lambda x: f"{x:.3f}")
    return f"{f(v)} [{f(ci[0])}, {f(ci[1])}]" if ci else f(v)


def _tex(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("−", "$-$")


def _table(rows, head, caption, label, notes=""):
    md = [f"**{caption}**", "", "| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    if notes:
        md += ["", notes]
    tex = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l" + "c" * (len(head) - 1) + "}",
           r"\toprule", " & ".join(_tex(h) for h in head) + r" \\", r"\midrule"]
    tex += [" & ".join(_tex(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{_tex(caption + ('. ' + notes if notes else ''))}}}",
            rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(md), "\n".join(tex)


def tables(metrics: dict) -> tuple[str, str]:
    """Exp 1: every model with both references (+ the two floors); mean AUROC by context; Exp 2: both vs single."""
    ms = [m for m in metrics["metrics"] if "macro_f1" in m]
    both = sorted((m for m in ms if m["context"] == "both"), key=lambda m: -(m.get("mean_auroc") or 0))
    floors = metrics.get("floors") or {}
    n = metrics.get("hops_with_flags")
    rows = [[display_name(m["model"]), _ci(m.get("mean_auroc"), m.get("mean_auroc_ci95")),
             _ci(m["macro_f1"], m.get("macro_f1_ci95"))] for m in both]
    if floors.get("flag_every_message"):
        rows.append(["Flag every message", "0.500", f"{floors['flag_every_message']['macro_f1']:.3f}"])
    if floors.get("length_only", {}).get("mean_auroc") is not None:
        rows.append([f"Length change only ({len(floors['length_only']['flags'])} flags)",
                     f"{floors['length_only']['mean_auroc']:.3f}", "–"])
    t1 = _table(rows, ["Model", "Mean AUROC [95% CI]", "Macro-F1 [95% CI]"],
                f"Exp 1: drift detection against both references ({n} hops with team flags)", "tab:exp1",
                "AUROC needs no threshold; F1 thresholds are tuned on the team flags with cross-validation by passage. "
                "Intervals resample passages."
                + (" SBERT cosine cannot score contradictions, so its mean AUROC covers 4 flags."
                   if any(m["model"] == "sbert_cosine" for m in both) else ""))
    by = {(m["model"], m["context"]): m for m in ms}
    rows = [[display_name(name)] + [f"{by[(name, c)]['mean_auroc']:.3f}" if by.get((name, c), {}).get("mean_auroc")
                                    is not None else "–" for c in CONTEXT_ORDER]
            for name in [m["model"] for m in both]]
    t2 = _table(rows, ["Model", "Parent only", "Original only", "Both"], "Mean AUROC by reference context",
                "tab:contexts")
    comp = {(c["model"], c["single"]): c for c in metrics.get("comparisons", []) if c["flags"] == "shared flags"}
    rows = []
    for m in both:
        p, r = comp.get((m["model"], "parent")), comp.get((m["model"], "root"))
        rows.append([display_name(m["model"]),
                     _ci(p.get("auroc_diff"), p.get("auroc_diff_ci95"), True) if p else "–",
                     _ci(r.get("auroc_diff"), r.get("auroc_diff_ci95"), True) if r else "–"])
    t3 = _table(rows, ["Model", "Both − parent only", "Both − original only"],
                "Exp 2: change in mean AUROC from seeing both references", "tab:exp2",
                "Flags both versions can score; paired 95% intervals over the same resampled passages.")
    md = "\n\n".join(t[0] for t in (t1, t2, t3)) + "\n"
    tex = "% Generated by rumor_tracer eval. Needs \\usepackage{booktabs}.\n" + "\n\n".join(t[1] for t in (t1, t2, t3)) + "\n"
    return md, tex
