"""Development selection and locked evaluation on the existing story split."""
import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rumor_tracer.models import align_claims_v2 as v2
from rumor_tracer.models.claimdriftnet_v3 import paired_features, results
from rumor_tracer.models.fixed_split import write_json
from rumor_tracer.eval.fixed_split import (targets, fit_thresholds, decisions, read_jsonl,
                                           save_predictions, fingerprint, paired_context_comparison)
from rumor_tracer.paths import ROOT, RUNS

RUN = RUNS / "claimdriftnet-v4"
REPORT = ROOT / "report/results/claimdriftnet-v4"
VARIANTS = ("text_logistic", "text_trees", "history_logistic", "history_trees")


def text_features(child, ref):
    def tokens(s):
        return re.findall(r"[a-z]+|\d+(?:\.\d+)?", s.lower().replace(",", ""))
    c, r = tokens(child), tokens(ref)
    cs, rs = set(c), set(r)
    cn, rn = ({t for t in words if t[0].isdigit()} for words in (cs, rs))
    def bigrams(words):
        return set(zip(words, words[1:]))
    cb, rb = bigrams(c), bigrams(r)
    names = lambda s: set(re.findall(r"\b[A-Z][a-z]{2,}\b|\b[A-Z]{2,}\b", s))
    return [len(c)/max(1,len(r)), len(cs-rs)/max(1,len(cs)), len(rs-cs)/max(1,len(rs)),
            len(cb-rb)/max(1,len(cb)), len(cn-rn), len(rn-cn), len(cn & rn),
            len(names(child)-names(ref)), len(c), len(r), sum(map(len,c))/max(1,len(c))]


def inputs(split):
    path = ROOT / "data/splits" / f"{split}.jsonl"
    if fingerprint(path) != v2.read(v2.RUN/"lock.json")["sources"][path.relative_to(ROOT).as_posix()]:
        raise ValueError("Split changed since v2")
    rows = read_jsonl(path)
    evidence = read_jsonl(v2.RUN/f"evidence_{split}.jsonl")
    history = {}
    features = []
    if [r["row_id"] for r in rows] != [r["row_id"] for r in evidence]:
        raise ValueError("Evidence order differs")
    for r,e in zip(rows,evidence):
        claims = e["claims"]
        semantic, _ = paired_features(claims)
        lexical = []
        for ref in ("parent_text", "root_text"):
            lexical.extend(text_features(r["child_text"], r[ref]))
            per_claim = np.array([text_features(c["child_claim"], r[ref]) for c in claims])
            lexical.extend(per_claim.max(axis=0))
        vector = np.array(semantic + lexical)
        prior = history.setdefault(r["chain_id"], [])
        if len(prior) != r["hop"]-1:
            raise ValueError("Missing or unordered chain history")
        # Earlier local evidence is available when this retelling arrives.
        local = np.array(semantic[:4])
        peak = np.maximum.reduce([local, *prior])
        mean = np.mean([local, *prior],axis=0)
        prior.append(local)
        features.append(np.r_[vector, peak, mean])
    return rows,np.array(features)


def project(x,name):
    return x if name.startswith("history") else x[:,:-8]


def scores(models,x):
    return v2.six_scores(np.column_stack([m.predict_proba(x)[:,1] for m in models]))


def main(stage):
    RUN.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True,parents=True)
    lockpath = REPORT/"lock.json"
    if stage == "fit":
        if (REPORT/"test.json").exists():
            raise ValueError("Test completed; use the saved fit")
        train,x = inputs("train")
        dev,xd = inputs("dev")
        summary = {}
        for name in VARIANTS:
            models = []
            for flag in v2.FLAGS:
                model = (ExtraTreesClassifier(n_estimators=300,min_samples_leaf=5,max_features=.8,
                         random_state=18,n_jobs=2) if name.endswith("trees") else
                         make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000)))
                model.fit(project(x,name),[r["labels"][flag] for r in train])
                models.append(model)
            probs = scores(models,project(xd,name))
            cuts = fit_thresholds(probs,targets(dev))
            summary[name] = results(dev,decisions(probs,cuts))
            joblib.dump((models,cuts),RUN/f"{name}.joblib",compress=3)
        winner = max(summary,key=lambda name:summary[name]["macro_f1"])
        write_json(REPORT/"development.json",summary)
        write_json(lockpath,dict(winner=winner,model_sha256=fingerprint(RUN/f"{winner}.joblib"),
                                 code_sha256=fingerprint(Path(__file__))))
        print({k:round(v["macro_f1"],4) for k,v in summary.items()},winner)
    else:
        lock = v2.read(lockpath)
        name = lock["winner"]
        path = RUN/f"{name}.joblib"
        assert fingerprint(path)==lock["model_sha256"] and fingerprint(Path(__file__))==lock["code_sha256"]
        models,cuts = joblib.load(path)
        rows,x = inputs("test")
        probs = scores(models,project(x,name))
        pred = decisions(probs,cuts)
        report = results(rows,pred)
        report["without_hop4"] = results([r for r in rows if r["hop"]!=4],pred[[r["hop"]!=4 for r in rows]])["macro_f1"]
        report["comparisons"] = {}
        for other, baseline in (("qwen_claims",v2.RUN/"qwen_claims_test.jsonl"),
                                ("deberta_parent_seed13",RUNS/"fixed-split-v1/deberta_ft/parent/seed-13/preds_test.jsonl")):
            rec = read_jsonl(baseline)
            assert [r["row_id"] for r in rec]==[r["row_id"] for r in rows]
            bp = np.array([[r["predictions"][k] or 0 for k in v2.LABELS] for r in rec])
            report["comparisons"][other] = paired_context_comparison(rows,[pred],[bp],v2.COLUMNS)
        write_json(REPORT/"test.json",report)
        save_predictions(RUN/"preds_test.jsonl",rows,probs,cuts,name,"both",18)
        print(name, report["macro_f1"], report["without_hop4"], report["comparisons"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","test"))
    main(parser.parse_args().stage)
