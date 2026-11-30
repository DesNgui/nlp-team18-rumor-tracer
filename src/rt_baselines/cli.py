"""Command line: python -m rt_baselines <command> --help

  demo         everything end to end on synthetic chains (no team data needed)
  chainlog     score the team's Chain Log xlsx directly -> score workbook (+ F1 against your flags)
  make-inputs  chain spreadsheet (seed_id, chain_id, chain_type, hop, text) -> standardized inputs
  synth        make synthetic training chains + exact labels from GOV.UK seeds
  probe        claim-only check: can the labels be guessed without any reference? (should be near chance)
  train        fit a model and save it
  predict      score standardized inputs in the parent / root / both contexts
  evaluate     macro-F1 + bootstrap CIs against gold labels, and the both-vs-single test
  excel        the score workbook (first 10 Chain A + 10 Chain B chains by default)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

from . import registry
from .base import Baseline
from .evaluate import compare_contexts, evaluate
from .excel import write_workbook
from .probe import claim_only_probe
from .schema import CONTEXTS, LABELS, load_gold, load_items, read_records, write_jsonl
from .synthetic import DEFAULT_DONORS, load_donors, make_dataset

PKG = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(PKG))                 # src/rt_baselines -> repo root
OUTPUTS = os.path.join(REPO, "runs", "baselines")            # runs/ is git-ignored
DEFAULT_SEEDS = os.path.join(PKG, "data", "seeds_govuk.jsonl")
PILOT = ("C004", "C011", "C115")


def _seeds(path: str) -> list[dict]:
    rows = read_records(path)
    for r in rows:
        if "seed_id" not in r or "text" not in r:
            raise SystemExit(f"{path}: every seed needs seed_id and text")
    return rows


def _model_kwargs(a) -> dict:
    kw = {}
    if a.model in ("sbert_cosine", "sbert_lr") and getattr(a, "encoder", None):
        kw["encoder"] = a.encoder
    if a.model == "nli_zeroshot" and getattr(a, "nli_model", None):
        kw["model_name"] = a.nli_model
    if a.model in ("tfidf_lr", "sbert_lr") and getattr(a, "C", None) is not None:
        kw["C"] = a.C
    return kw


def _contexts(s: str) -> list[str]:
    ctx = [c.strip() for c in s.split(",") if c.strip()]
    bad = [c for c in ctx if c not in CONTEXTS]
    if bad:
        raise SystemExit(f"unknown context(s) {bad}; use {','.join(CONTEXTS)}")
    return ctx


def _items_to_jsonl(items) -> list[dict]:
    return [it.to_input_dict() for it in items]


# ---------------------------------------------------------------- commands
def cmd_synth(a):
    seeds = _seeds(a.seeds)
    if a.ids:
        want = {x.strip() for x in a.ids.split(",")}
        seeds = [s for s in seeds if s["seed_id"] in want]
    elif a.role != "all":
        seeds = [s for s in seeds if s.get("role", "main") == a.role]
    if a.exclude:
        drop = {x.strip() for x in a.exclude.split(",")}
        seeds = [s for s in seeds if s["seed_id"] not in drop]
    if not seeds:
        raise SystemExit("no seeds selected")
    donors = None if a.no_donors else load_donors(a.donors, a.donor_part)
    items, gold = make_dataset(seeds, a.chains_per_seed, a.hops, a.seed, donors=donors)
    write_jsonl(a.out_inputs, _items_to_jsonl(items))
    write_jsonl(a.out_gold, gold)
    n_claims = sum(1 for g in gold if g["row_type"] == "child_claim")
    print(f"{len(seeds)} seeds -> {len(items) // a.hops} chains, {len(items)} hops, {n_claims} claims")
    print(f"  inputs: {a.out_inputs}\n  gold:   {a.out_gold}")


def cmd_train(a):
    items = load_items(a.inputs)
    claim_gold, omission_gold = load_gold(a.gold)
    model = registry.build(a.model, **_model_kwargs(a))
    t = time.time()
    model.fit(items, claim_gold, omission_gold)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    model.save(a.out)
    print(f"trained {model.name} on {len(items)} hops in {time.time() - t:.1f}s -> {a.out}")


def cmd_predict(a):
    if not a.weights and not a.model:
        raise SystemExit("give --weights (a trained model file) or --model (zero-shot: sbert_cosine, nli_zeroshot)")
    if a.weights:
        model = Baseline.load(a.weights)
    else:
        model = registry.build(a.model, **_model_kwargs(a))
        if model.needs_training:
            raise SystemExit(f"{a.model} must be trained first: run `train`, then pass --weights")
    items = load_items(a.inputs)
    t = time.time()
    records = model.predict_all(items, _contexts(a.contexts))
    write_jsonl(a.out, records)
    print(f"{model.name}: {len(records)} records ({len(items)} hops x {a.contexts}) in {time.time() - t:.1f}s -> {a.out}")


def cmd_evaluate(a):
    records = read_records(a.predictions)
    claim_gold, omission_gold = load_gold(a.gold)
    res = {"metrics": evaluate(records, claim_gold, omission_gold, a.bootstrap, a.seed),
           "both_vs_single": compare_contexts(records, claim_gold, a.bootstrap, a.seed)}
    _print_metrics(res)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"-> {a.out}")


def cmd_excel(a):
    items = load_items(a.inputs)
    records = read_records(a.predictions)
    claim_gold = omission_gold = None
    if a.gold:
        claim_gold, omission_gold = load_gold(a.gold)
    info = write_workbook(a.out, items, records, claim_gold, omission_gold, a.first, n_boot=a.bootstrap,
                          data_note=a.note or "")
    print(f"{info['chains']} chains, {info['claims_rows']} claim rows -> {a.out}")


def cmd_probe(a):
    tr, ev = load_items(a.train_inputs), load_items(a.eval_inputs)
    trg, _ = load_gold(a.train_gold)
    evg, _ = load_gold(a.eval_gold)
    _print_probe(claim_only_probe(tr, trg, ev, evg, a.bootstrap))


def _print_probe(m: dict) -> None:
    ci = m.get("macro_f1_ci95") or [float("nan")] * 2
    print(f"claim-only probe (sees no reference): macro-F1 {m['macro_f1']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]; "
          f"chance {m['chance_macro_f1']:.3f}. Per label: "
          + ", ".join(f"{l} {m[l]['f1']:.2f}" for l in LABELS))
    if m["macro_f1"] > m["chance_macro_f1"] + 0.15:
        print("  WARNING: well above chance, so the training data gives labels away; scores on it are inflated.")


def _chainlog_models(a, sources: dict) -> list:
    """Load or train the models. Training uses synthetic chains from GOV.UK seeds that are NOT in the chain log,
    so no passage the models are scored on was seen in training."""
    from .schema import gold_from_rows
    from .text import normalize_ws
    names = [n.strip() for n in a.models.split(",") if n.strip() and n.strip() != "nli_zeroshot"]
    nli_ckpts = [c.strip() for c in (a.nli_model or "").split(",") if c.strip()]
    if "nli_zeroshot" in a.models and not nli_ckpts:
        nli_ckpts = [""]                                   # default checkpoint
    names += ["nli_zeroshot"] * len(nli_ckpts)
    seeds = _seeds(a.seeds_file)
    roots = {v["root_text"] for v in sources.values() if v["root_text"]}
    urls = {v["url"] for v in sources.values() if v["url"]}
    overlap = sorted(s["seed_id"] for s in seeds if normalize_ws(s["text"]) in roots or s.get("url") in urls)
    os.makedirs(a.weights_dir, exist_ok=True)
    models, train = [], None
    nli_iter = iter(nli_ckpts)
    for name in names:
        path = os.path.join(a.weights_dir, f"{name}.pkl")
        if name == "alignscore":                             # zero-shot, fixed 0.5 thresholds (like MiniCheck)
            models.append(registry.build(name, size=a.alignscore_size))
            continue
        if name == "nli_zeroshot":
            ckpt = next(nli_iter)
            m = registry.build(name, model_name=ckpt) if ckpt else registry.build(name)
            if len(nli_ckpts) > 1:                           # keep several NLI checkpoints apart in the results
                m.name = "nli_" + m.model_name.split("/")[-1]
            models.append(m)
            continue
        if os.path.exists(path) and not a.retrain:
            m = Baseline.load(path)
            if set(overlap) <= set(getattr(m, "trained_excluding", [])):
                print(f"  {name}: loaded {path}")
                models.append(m)
                continue
            print(f"  {name}: saved model was trained on seeds now in the chain log; retraining")
        if train is None:
            pool = [s for s in seeds if s.get("role", "main") == "main" and s["seed_id"] not in set(overlap)]
            print(f"  training data: synthetic chains from {len(pool)} GOV.UK seeds "
                  f"(left out {len(overlap)} that appear in the chain log: {', '.join(overlap) or 'none'})")
            items, gold = make_dataset(pool, a.chains_per_seed, 5, a.seed, donors=load_donors(part="train"))
            train = (items, *gold_from_rows(gold))
        t = time.time()
        m = registry.build(name).fit(*train)
        m.trained_excluding = overlap
        m.save(path)
        print(f"  {name}: trained in {time.time() - t:.0f}s -> {path}")
        models.append(m)
    return models


def cmd_chainlog(a):
    from .chainlog import build_items, message_gold, read_chain_log, select_rows, write_scores_workbook
    rows, sources = read_chain_log(a.xlsx)
    chosen = select_rows(rows, sources, a.member, a.seed_range, a.first)
    items, skipped = build_items(chosen, sources)
    gold = message_gold(chosen)
    label = a.member or a.seed_range or "all"
    filled = sum(1 for r in chosen if r.child_text)
    print(f"read {len(rows)} rows; selected {len(chosen)} ({label}); {filled} have child_text; "
          f"{len(items)} can be scored; {len(gold)} have your flags")
    for rid, why in skipped:
        print(f"  skipped {rid}: {why}")
    if not items:
        raise SystemExit("Nothing to score yet: fill child_text in the Chain Log first.")
    models = _chainlog_models(a, sources)
    records, info = [], []
    for m in models:
        t = time.time()
        records += m.predict_all(items, CONTEXTS)
        info.append(m.describe())
        print(f"  {m.name}: scored {len(items)} messages x 3 contexts in {time.time() - t:.0f}s")
    out = os.path.abspath(a.out or os.path.join(OUTPUTS, "chainlog", f"baseline_scores_{label.replace(' ', '_')}.xlsx"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_jsonl(out.rsplit(".", 1)[0] + "_predictions.jsonl", records)
    res = write_scores_workbook(out, chosen, items, records, gold, skipped, info, a.bootstrap,
                                note=f"{os.path.basename(a.xlsx)}; selection: {label}", folds=a.folds, seed=a.seed)
    print(f"-> {out}")
    fmt = lambda v, ci: (f"{v:.3f}" if v is not None else "  -  ") + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
    if any("macro_f1" in m for m in res["metrics"]):
        print(f"  vs the team's flags (thresholds tuned on them, {a.folds}-fold by passage; 95% intervals):")
    for m in res["metrics"]:
        if "macro_f1" in m:
            print(f"  {m['model']:16} {m['context']:7} mean AUROC {fmt(m.get('mean_auroc'), m.get('mean_auroc_ci95'))}"
                  f"   macro-F1 {fmt(m['macro_f1'], m.get('macro_f1_ci95'))}   ({m['n_messages']} messages)")
    shared = [c for c in res.get("comparisons", []) if c["flags"] == "shared flags"]
    if shared:
        print("  both vs single reference (flags both contexts can score; F1 and AUROC differences):")
    for c in shared:
        ci, aci = c.get("f1_diff_ci95"), c.get("auroc_diff_ci95")
        print(f"  {c['model']:16} both - {c['single']:6} F1 {c['f1_diff']:+.3f}" + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "")
              + (f"   AUROC {c['auroc_diff']:+.3f}" if "auroc_diff" in c else "")
              + (f" [{aci[0]:+.3f}, {aci[1]:+.3f}]" if aci else "") + f"   F1: {c['verdict']}; AUROC: {c['verdict_auroc']}")


def cmd_make_inputs(a):
    from .chains import inputs_from_file
    seeds = {s["seed_id"]: s["text"] for s in _seeds(a.seeds)} if a.seeds else None
    rows = []
    for path in a.chains:
        rows += inputs_from_file(path, seeds)
    write_jsonl(a.out, rows)
    kinds = {}
    for r in rows:
        kinds.setdefault(r["chain_type"], set()).add(r["chain_id"])
    print(", ".join(f"{len(v)} {k} chains" for k, v in sorted(kinds.items())) + f", {len(rows)} hops -> {a.out}")


def cmd_demo(a):
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "predictions"), exist_ok=True)
    seeds = _seeds(a.seeds)
    main = sorted((s for s in seeds if s.get("role", "main") == "main"), key=lambda s: s["seed_id"])
    order = [s["seed_id"] for s in main]
    random.Random(a.seed).shuffle(order)
    eval_ids, train_ids = set(order[:10]), set(order[10:])
    by_id = {s["seed_id"]: s for s in main}
    print(f"[1/5] synthetic chains: {len(train_ids)} train seeds x {a.chains_per_seed} chains, "
          f"{len(eval_ids)} held-out seeds x 2 chains (pilot seeds {', '.join(PILOT)} are not used); "
          f"added text from real sentences of different donor stories for train and eval")
    pool_seeds = [by_id[i] for i in sorted(train_ids)]
    tr_items, tr_gold = make_dataset([by_id[i] for i in sorted(train_ids)], a.chains_per_seed, 5, a.seed,
                                     pool_seeds=pool_seeds, donors=load_donors(a.donors, "train"))
    ev_items, ev_gold = make_dataset([by_id[i] for i in sorted(eval_ids)], 2, 5, a.seed + 1, pool_seeds=pool_seeds,
                                     donors=load_donors(a.donors, "eval"))
    paths = {k: os.path.join(out, f"{k}.jsonl") for k in ("train_inputs", "train_gold", "eval_inputs", "eval_gold")}
    write_jsonl(paths["train_inputs"], _items_to_jsonl(tr_items))
    write_jsonl(paths["train_gold"], tr_gold)
    write_jsonl(paths["eval_inputs"], _items_to_jsonl(ev_items))
    write_jsonl(paths["eval_gold"], ev_gold)
    tr_claim, tr_om = load_gold(paths["train_gold"])
    ev_claim, ev_om = load_gold(paths["eval_gold"])
    tr_items, ev_items = load_items(paths["train_inputs"]), load_items(paths["eval_inputs"])

    names = ["tfidf_lr"] + ([] if a.no_sbert else ["sbert_cosine", "sbert_lr"]) + (["nli_zeroshot"] if a.nli_model else [])
    records, info = [], []
    for k, name in enumerate(names, 2):
        kw = {"model_name": a.nli_model} if name == "nli_zeroshot" else {}
        model = registry.build(name, **kw)
        t = time.time()
        if name == "nli_zeroshot":
            pass  # zero-shot: no training, default 0.5 thresholds
        else:
            model.fit(tr_items, tr_claim, tr_om)
        recs = model.predict_all(ev_items, CONTEXTS)
        write_jsonl(os.path.join(out, "predictions", f"{name}.jsonl"), recs)
        if model.needs_training:
            os.makedirs(os.path.join(out, "models"), exist_ok=True)
            model.save(os.path.join(out, "models", f"{name}.pkl"))
        records += recs
        info.append(model.describe())
        print(f"[{min(k, 4)}/5] {name}: trained and scored in {time.time() - t:.1f}s")
    res = {"metrics": evaluate(records, ev_claim, ev_om, a.bootstrap, a.seed),
           "both_vs_single": compare_contexts(records, ev_claim, a.bootstrap, a.seed),
           "claim_only_probe": claim_only_probe(tr_items, tr_claim, ev_items, ev_claim, min(a.bootstrap, 2000), a.seed)}
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    xlsx = os.path.join(out, "baseline_scores_demo.xlsx")
    write_workbook(xlsx, ev_items, records, ev_claim, ev_om, first=0, model_info=info, n_boot=a.bootstrap,
                   data_note="SYNTHETIC demo chains (held-out GOV.UK seeds, edits made on purpose; added text from "
                             "real sentences of donor stories). Not real results.")
    print(f"[5/5] workbook -> {xlsx}\n")
    _print_metrics(res)
    print()
    _print_probe(res["claim_only_probe"])


def _print_metrics(res: dict) -> None:
    head = f"{'model':14} {'context':7} " + " ".join(f"{l[:13]:>13}" for l in LABELS) + "  macro-F1   95% CI"
    print(head)
    print("-" * len(head))
    for m in res["metrics"]:
        if "macro_f1" not in m:
            print(f"{m['model']:14} {m['context']:7} {m.get('note', '')}")
            continue
        ci = m.get("macro_f1_ci95")
        cis = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"
        print(f"{m['model']:14} {m['context']:7} " + " ".join(f"{m[l]['f1']:>13.3f}" for l in LABELS)
              + f"  {m['macro_f1']:>8.3f}   {cis}")
    if res.get("both_vs_single"):
        print("\nboth vs single context (macro-F1 difference, paired bootstrap 95% CI)")
        for c in res["both_vs_single"]:
            parts = []
            for s in ("parent", "root"):
                d = c.get(f"both_minus_{s}")
                if d:
                    ci = d["ci95"]
                    parts.append(f"{s} labels {d['diff']:+.3f}" + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""))
            print(f"  {c['model']:14} " + "   ".join(parts) + f"   supported: {c['hypothesis_supported']}")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="python -m rt_baselines", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("demo", help="run everything on synthetic chains")
    s.add_argument("--seeds", default=DEFAULT_SEEDS)
    s.add_argument("--out", default=os.path.join(OUTPUTS, "demo"))
    s.add_argument("--chains-per-seed", type=int, default=4)
    s.add_argument("--no-sbert", action="store_true", help="TF-IDF only (no torch needed)")
    s.add_argument("--nli-model", help="also run zero-shot NLI with this checkpoint, e.g. cross-encoder/nli-deberta-v3-xsmall")
    s.add_argument("--bootstrap", type=int, default=10000)
    s.add_argument("--seed", type=int, default=18)
    s.add_argument("--donors", default=DEFAULT_DONORS, help="donor stories for added text (part = train / eval)")
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("synth", help="synthetic chains + exact labels from GOV.UK seeds")
    s.add_argument("--seeds", default=DEFAULT_SEEDS)
    s.add_argument("--role", default="main", choices=["main", "pilot", "all"])
    s.add_argument("--ids", help="comma-separated seed_ids (e.g. the frozen train split)")
    s.add_argument("--exclude", help="comma-separated seed_ids to leave out")
    s.add_argument("--chains-per-seed", type=int, default=4)
    s.add_argument("--hops", type=int, default=5)
    s.add_argument("--seed", type=int, default=18)
    s.add_argument("--out-inputs", required=True)
    s.add_argument("--out-gold", required=True)
    s.add_argument("--donors", default=DEFAULT_DONORS, help="donor stories whose real sentences become added text")
    s.add_argument("--donor-part", default="train", choices=["train", "eval", "all"],
                   help="train for training data, eval for evaluation data (keep them different)")
    s.add_argument("--no-donors", action="store_true", help="use the old templates instead (they leak; not advised)")
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("probe", help="claim-only check on any labelled train/eval data")
    s.add_argument("--train-inputs", required=True, nargs="+")
    s.add_argument("--train-gold", required=True, nargs="+")
    s.add_argument("--eval-inputs", required=True, nargs="+")
    s.add_argument("--eval-gold", required=True, nargs="+")
    s.add_argument("--bootstrap", type=int, default=2000)
    s.set_defaults(fn=cmd_probe)

    s = sub.add_parser("chainlog", help="score the team's chain log (xlsx) and write the score workbook")
    s.add_argument("--xlsx", required=True, help="the team's 'NLP RumourTracer Chain Log.xlsx' (save and close it first)")
    s.add_argument("--member", help='only seeds assigned to this name in the Sources sheet, e.g. "Zhi Kai"')
    s.add_argument("--seed-range", help='e.g. "seed_021-seed_030" or "seed_021,seed_022"')
    s.add_argument("--first", type=int, default=10, help="first N chains of each type (Chain A, Chain B); 0 = all")
    s.add_argument("--models", default="tfidf_lr,sbert_cosine,sbert_lr")
    s.add_argument("--nli-model", help="also run zero-shot NLI with this checkpoint; comma-separate to run several")
    s.add_argument("--alignscore-size", default="large", choices=["large", "base"],
                   help="AlignScore checkpoint when 'alignscore' is in --models (large = the paper's main model)")
    s.add_argument("--weights-dir", default=os.path.join(OUTPUTS, "chainlog_models"))
    s.add_argument("--retrain", action="store_true", help="ignore saved models and train again")
    s.add_argument("--seeds-file", default=DEFAULT_SEEDS, help="GOV.UK seeds used to make synthetic training data")
    s.add_argument("--chains-per-seed", type=int, default=4)
    s.add_argument("--seed", type=int, default=18)
    s.add_argument("--bootstrap", type=int, default=10000)
    s.add_argument("--folds", type=int, default=5,
                   help="cross-validation groups of passages for tuning thresholds on the team's flags")
    s.add_argument("--out", help="workbook path (default outputs/chainlog/baseline_scores_<selection>.xlsx)")
    s.set_defaults(fn=cmd_chainlog)

    s = sub.add_parser("make-inputs", help="chain spreadsheet (one row per message) -> standardized inputs")
    s.add_argument("--chains", required=True, nargs="+", help=".csv or .xlsx with seed_id, chain_id, chain_type, hop, text")
    s.add_argument("--seeds", default=DEFAULT_SEEDS, help="used for the root when a chain has no hop-0 row")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_make_inputs)

    s = sub.add_parser("train", help="fit a model and save it")
    s.add_argument("--model", required=True, choices=list(registry.MODELS))
    s.add_argument("--inputs", required=True, nargs="+")
    s.add_argument("--gold", required=True, nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument("--encoder", help="SBERT checkpoint (default all-MiniLM-L6-v2)")
    s.add_argument("--nli-model", help="NLI checkpoint (default MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli)")
    s.add_argument("--C", type=float, help="logistic regression inverse regularisation (tfidf_lr 10.0, sbert_lr 1.0)")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("predict", help="score inputs in each context")
    s.add_argument("--weights", help="model file from `train`")
    s.add_argument("--model", choices=list(registry.MODELS), help="zero-shot model to run without training")
    s.add_argument("--inputs", required=True, nargs="+")
    s.add_argument("--contexts", default="parent,root,both")
    s.add_argument("--out", required=True)
    s.add_argument("--encoder")
    s.add_argument("--nli-model")
    s.set_defaults(fn=cmd_predict)

    s = sub.add_parser("evaluate", help="macro-F1, CIs and the both-vs-single test")
    s.add_argument("--predictions", required=True, nargs="+")
    s.add_argument("--gold", required=True, nargs="+")
    s.add_argument("--bootstrap", type=int, default=10000)
    s.add_argument("--seed", type=int, default=18)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("excel", help="score workbook")
    s.add_argument("--inputs", required=True, nargs="+")
    s.add_argument("--predictions", required=True, nargs="+")
    s.add_argument("--gold", nargs="+")
    s.add_argument("--first", type=int, default=10, help="chains per chain type (0 = all)")
    s.add_argument("--bootstrap", type=int, default=10000)
    s.add_argument("--note", help="what the data is, shown in the 'about' sheet")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_excel)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
