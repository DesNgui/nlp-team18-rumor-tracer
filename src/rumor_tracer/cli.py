"""Single entry point: python -m rumor_tracer <command>."""
import argparse

import pandas as pd

from rumor_tracer import paths


def _rows(p):
    return len(pd.read_csv(p)) if p.exists() and p.stat().st_size else 0


def cmd_status(_):
    import json
    sheet = paths.DATA / "sheet"
    if (sheet / "hops.jsonl").exists():
        hops = [json.loads(line) for line in (sheet / "hops.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        print("Working dataset: data/sheet/ (collected telephone-game chains)")
        print(f"Passages: {_rows(sheet / 'sources.csv')}; chains: {len({h['chain_id'] for h in hops})}; messages: {len(hops)}")
        print(f"Passage split: {'frozen in data/splits/' if paths.SPLIT_JSON.exists() else 'missing'}")
        if paths.SPLIT_JSON.exists():
            split = json.loads(paths.SPLIT_JSON.read_text(encoding='utf-8'))
            print({name: len(members) for name, members in split.items()})
    else:
        print("No working hops found in data/sheet/hops.jsonl")
    print("Original data templates and catalogues: archive/initial-data-scaffold/")
    print("Synthetic baseline training passages: src/rt_baselines/data/")
    claims = paths.DATA / 'claims/messages.jsonl'
    if claims.exists():
        print(f"Claim cache: {sum(bool(line.strip()) for line in claims.read_text(encoding='utf-8').splitlines())} distinct original/hop texts")
    run = paths.RUNS / 'claimdriftnet-v1'
    if (run / 'spec.json').exists():
        spec = json.loads((run / 'spec.json').read_text())
        trained = {v['name'] for v in spec['config']['variants']}
        fits = list(run.glob('*/seed-*/fit_complete.json'))
        learned = sum(p.parent.parent.name in trained for p in fits)
        controls = len(fits) - learned
        tests = len(list(run.glob('*/seed-*/metrics_test.json')))
        expected = len(trained) * len(spec['config']['seeds'])
        print(f"ClaimDriftNet: {learned}/{expected} trained fits; {controls}/3 frozen controls; {tests}/{expected+3} test jobs")
        print('Required-fact coverage: ' + ('complete' if (run/'coverage_manifest.json').exists() else 'pending'))


def cmd_seeds(a):
    df = __import__("rumor_tracer.seeds", fromlist=["build"]).build(include_pilot=not a.main_only)
    print(f"wrote {len(df)} seeds -> {paths.SEEDS_CSV.relative_to(paths.ROOT)}")


def cmd_split(a):
    s = __import__("rumor_tracer.split", fromlist=["build"]).build(overwrite=a.overwrite)
    print({k: len(v) for k, v in s.items()})


def cmd_train(a):
    from rumor_tracer.models.baselines import train
    train(a.models, a.sheet_dir, a.weights_dir, a.retrain, a.chains_per_seed, a.seed)


def cmd_score(a):
    from rumor_tracer.models.baselines import score
    score(a.run, a.models, a.nli_model, a.alignscore_size, a.sheet_dir, a.member, a.seed_range, a.first,
          a.weights_dir, a.retrain, a.chains_per_seed, a.seed, a.overwrite)


def cmd_eval(a):
    from rumor_tracer.eval import guard_test_access
    if a.split != "all":
        raise SystemExit("This legacy eval command scores whole-sheet runs: use --split all. "
                         "For the fixed split use: python -m rumor_tracer.models.fixed_split test --run <name>.")
    guard_test_access(a.split, a.final, a.run)
    from rumor_tracer.models.baselines import evaluate
    res = evaluate(a.run, a.sheet_dir, a.bootstrap, a.folds, a.seed)
    for m in res["metrics"]:
        if "macro_f1" in m and m["context"] == "both":
            ci = m.get("mean_auroc_ci95")
            print(f"  {m['model']:28} mean AUROC {m.get('mean_auroc') or 0:.3f}"
                  + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "") + f"   macro-F1 {m['macro_f1']:.3f}")


def cmd_import_sheet(a):
    from rumor_tracer.sheet import import_sheet
    r = import_sheet(a.path, replace_reviewed=a.replace_reviewed)
    print(f"{r['hops']} hops from {r['seeds_with_hops']} seeds ({r['complete_chains']} complete chains, "
          f"{r['hops_fully_labelled']} fully labelled) -> data/sheet/")
    for w in r["warnings"]:
        print(f"  [{w['kind']}] {w['where']}: {w['message']}")


def cmd_serve(a):
    import uvicorn
    uvicorn.run("rumor_tracer.api.app:app", host=a.host, port=a.port, reload=a.reload)


def cmd_extract(a):
    from rumor_tracer.extract.claims import main as extract
    extract([a.stage])


def cmd_align(_):
    from rumor_tracer.align.claims import build
    build()


def _todo(stage):
    def f(_):
        raise NotImplementedError(f"Not built yet: see src/rumor_tracer/{stage}/README.md")
    return f


def main(argv=None):
    p = argparse.ArgumentParser(prog="rumor_tracer")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="what exists so far").set_defaults(fn=cmd_status)
    s = sub.add_parser("seeds", help="rebuild archived legacy seed CSV (separate from collected hops)")
    s.add_argument("--main-only", action="store_true")
    s.set_defaults(fn=cmd_seeds)
    s = sub.add_parser("import-sheet", help="team Google Sheet export (.xlsx) -> data/sheet/")
    s.add_argument("path")
    s.add_argument("--replace-reviewed", action="store_true", help="replace corrected working data; invalidates the existing split snapshot")
    s.set_defaults(fn=cmd_import_sheet)
    s = sub.add_parser("serve", help="run the web app API (and built frontend) on localhost")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("split", help="split actual sheet passages 25/10/15, keeping both complete chains together")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_split)
    s = sub.add_parser("extract", help="frozen Qwen claims; full run requires a checked training pilot")
    s.add_argument("--stage", choices=["pilot", "all"], default="pilot")
    s.set_defaults(fn=cmd_extract)
    sub.add_parser("align", help="retrieve up to three related claims per reference").set_defaults(fn=cmd_align)
    for stage, desc in [("generate", "AI hops -> data/chains/")]:
        sub.add_parser(stage, help=desc).set_defaults(fn=_todo(stage))

    def model_args(s, models_default):
        s.add_argument("--models", default=models_default,
                       help="comma-separated: tfidf_lr, sbert_cosine, sbert_lr, nli_zeroshot, alignscore")
        s.add_argument("--sheet-dir", default=str(paths.DATA / "sheet"), help="output of import-sheet")
        s.add_argument("--weights-dir", default=str(paths.RUNS / "models"), help="where learned baselines are saved")
        s.add_argument("--retrain", action="store_true", help="ignore saved models and train again")
        s.add_argument("--chains-per-seed", type=int, default=4, help="synthetic training chains per GOV.UK passage")
        s.add_argument("--seed", type=int, default=18)

    s = sub.add_parser("train", help="train the learned baselines -> runs/models/")
    model_args(s, "tfidf_lr,sbert_cosine,sbert_lr")
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("score", help="score the imported sheet with the baselines -> runs/<run>/preds.jsonl")
    s.add_argument("--run", required=True, help="run name, e.g. baselines-2026-12-01")
    model_args(s, "tfidf_lr,sbert_cosine,sbert_lr")
    s.add_argument("--nli-model", help="NLI checkpoint(s), comma-separated (adds nli_zeroshot)")
    s.add_argument("--alignscore-size", default="large", choices=["large", "base"])
    s.add_argument("--member", help='only passages assigned to this name in Sources, e.g. "Zhi Kai"')
    s.add_argument("--seed-range", help='e.g. "seed_001-seed_020" or "seed_021,seed_022"')
    s.add_argument("--first", type=int, default=0, help="first N chains of each type (0 = all)")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_score)
    s = sub.add_parser("eval", help="metrics + report tables for a scored run -> runs/<run>/")
    s.add_argument("--run", required=True)
    s.add_argument("--sheet-dir", default=str(paths.DATA / "sheet"))
    s.add_argument("--split", choices=["all", "dev", "test"], default="all")
    s.add_argument("--final", action="store_true", help="required for --split test")
    s.add_argument("--bootstrap", type=int, default=10000, help="passage resamples for the 95%% intervals")
    s.add_argument("--folds", type=int, default=5, help="cross-validation groups for tuning thresholds")
    s.add_argument("--seed", type=int, default=18)
    s.set_defaults(fn=cmd_eval)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
