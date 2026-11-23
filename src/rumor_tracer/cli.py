"""Single entry point: python -m rumor_tracer <command>."""
import argparse

import pandas as pd

from rumor_tracer import paths


def _rows(p):
    return len(pd.read_csv(p)) if p.exists() and p.stat().st_size else 0


def cmd_status(_):
    checks = [
        ("seeds (data pack)", paths.SEEDS_RAW),
        ("seeds.csv", paths.SEEDS_CSV),
        ("team retellings", paths.RETELLINGS / "retellings.csv"),
        ("chains", paths.CHAINS_CSV),
        ("messages (target 500)", paths.MESSAGES_CSV),
    ]
    for name, p in checks:
        print(f"{name:24} {_rows(p):>5} rows   {p.relative_to(paths.ROOT)}")
    print(f"{'family split':24} {'frozen' if paths.SPLIT_JSON.exists() else 'missing':>5}")


def cmd_seeds(a):
    df = __import__("rumor_tracer.seeds", fromlist=["build"]).build(include_pilot=not a.main_only)
    print(f"wrote {len(df)} seeds -> {paths.SEEDS_CSV.relative_to(paths.ROOT)}")


def cmd_split(a):
    s = __import__("rumor_tracer.split", fromlist=["build"]).build(overwrite=a.overwrite)
    print({k: len(v) for k, v in s.items()})


def cmd_eval(a):
    from rumor_tracer.eval import guard_test_access
    guard_test_access(a.split, a.final, a.run)
    raise NotImplementedError("Evaluation: see src/rumor_tracer/eval/README.md")


def cmd_import_sheet(a):
    from rumor_tracer.sheet import import_sheet
    r = import_sheet(a.path)
    print(f"{r['hops']} hops from {r['seeds_with_hops']} seeds ({r['complete_chains']} complete chains, "
          f"{r['hops_fully_labelled']} fully labelled) -> data/sheet/")
    for w in r["warnings"]:
        print(f"  [{w['kind']}] {w['where']}: {w['message']}")


def cmd_serve(a):
    import uvicorn
    uvicorn.run("rumor_tracer.api.app:app", host=a.host, port=a.port, reload=a.reload)


def _todo(stage):
    def f(_):
        raise NotImplementedError(f"Not built yet: see src/rumor_tracer/{stage}/README.md")
    return f


def main(argv=None):
    p = argparse.ArgumentParser(prog="rumor_tracer")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="what exists so far").set_defaults(fn=cmd_status)
    s = sub.add_parser("seeds", help="data pack -> data/seeds/seeds.csv")
    s.add_argument("--main-only", action="store_true")
    s.set_defaults(fn=cmd_seeds)
    s = sub.add_parser("import-sheet", help="team Google Sheet export (.xlsx) -> data/sheet/")
    s.add_argument("path")
    s.set_defaults(fn=cmd_import_sheet)
    s = sub.add_parser("serve", help="run the web app API (and built frontend) on localhost")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("split", help="freeze train/dev/test families")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_split)
    for stage, desc in [("generate", "AI hops -> data/chains/"), ("extract", "atomic claims -> data/claims/"),
                        ("align", "claim alignment -> data/claims/"), ("train", "train a model -> runs/")]:
        sub.add_parser(stage, help=desc).set_defaults(fn=_todo(stage if stage != "train" else "models"))
    s = sub.add_parser("eval", help="score a run")
    s.add_argument("--run", required=True)
    s.add_argument("--split", choices=["dev", "test"], default="dev")
    s.add_argument("--final", action="store_true", help="required for --split test")
    s.set_defaults(fn=cmd_eval)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
