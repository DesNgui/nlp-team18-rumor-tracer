"""Compare shared and separate supervised warnings using two frozen claim verifiers."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from rt_baselines.nli import ZeroShotNLI
from rumor_tracer.models import claimdriftnet_v4 as v4
from rumor_tracer.models.align_claims_v2 import six_scores
from rumor_tracer.eval.fixed_split import fit_thresholds, targets, decisions, save_predictions, fingerprint
from rumor_tracer.models.claimdriftnet_v3 import results
from rumor_tracer.models.fixed_split import write_json

RUN = v4.RUN.with_name("claimdriftnet-v5")
REPORT = v4.REPORT.with_name("claimdriftnet-v5")
REV = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"


def inputs(split):
    rows, _ = v4.inputs(split)
    evidence = v4.read_jsonl(v4.v2.RUN/f"evidence_{split}.jsonl")
    pairs = []
    for r,e in zip(rows,evidence):
        for ref in ("parent","root"):
            pairs.extend((r[ref+"_text"],c["child_claim"]) for c in e["claims"])
            pairs.append((r[ref+"_text"],r["child_text"]))
    model = ZeroShotNLI(revision=REV,batch_size=12)
    probs = model.probs(*zip(*pairs))
    index = 0
    examples = []
    for r,e in zip(rows,evidence):
        features = []
        for ref in ("parent","root"):
            claims = e["claims"]
            n = len(claims)
            raw = probs[index:index+n]
            full = probs[index+n]
            index += n+1
            align = np.array([[c[ref]["support"],c[ref]["unsupported_addition"],c[ref]["contradiction"]] for c in claims])
            text = r[ref+"_text"]
            lexical = v4.text_features(r["child_text"],text)
            claim_lex = np.max([v4.text_features(c["child_claim"],text) for c in claims],axis=0)
            views = (align,raw,(raw+align)/2)
            stats = np.concatenate([stat(view,axis=0) for view in views for stat in (np.min,np.max,np.mean)])
            features.append(np.r_[stats,full,lexical,claim_lex])
        examples.append(features)
    assert index == len(probs)
    return rows,np.array(examples)


def design(x,ref):
    return np.c_[x[:,ref],x[:,1-ref]]


def predict(models,x,shared):
    columns=[]
    for ref in range(2):
        for kind in range(2):
            clf = models[kind if shared else 2*ref+kind]
            columns.append(clf.predict_proba(design(x,ref))[:,1])
    return six_scores(np.column_stack(columns))


def run(stage):
    RUN.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True,parents=True)
    lockpath=REPORT/"lock.json"
    if stage=="fit":
        if (REPORT/"test.json").exists():
            raise ValueError("Test already completed")
        rows,x=inputs("train")
        dev,xd=inputs("dev")
        table={}
        for shared in (True,False):
            for trees in (True,False):
                name=("shared" if shared else "separate")+("_trees" if trees else "_linear")
                models=[]
                for idx in range(2 if shared else 4):
                    refs=range(2) if shared else [idx//2]
                    xx=np.concatenate([design(x,ref) for ref in refs])
                    yy=[r["labels"][v4.v2.FLAGS[ref*2+idx%2]] for ref in refs for r in rows]
                    clf=(ExtraTreesClassifier(n_estimators=300,min_samples_leaf=5,random_state=18,
                         max_features=.8,n_jobs=2) if trees else make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=1000)))
                    models.append(clf.fit(xx,yy))
                s=predict(models,xd,shared)
                cuts=fit_thresholds(s,targets(dev))
                table[name]=results(dev,decisions(s,cuts))
                joblib.dump((models,shared,cuts),RUN/f"{name}.joblib",compress=3)
        winner=max(table,key=lambda n:table[n]["macro_f1"])
        write_json(REPORT/"development.json",table)
        write_json(lockpath,dict(winner=winner,sha256=fingerprint(RUN/f"{winner}.joblib"),code=fingerprint(Path(__file__))))
        print({n:v["macro_f1"] for n,v in table.items()},winner)
    else:
        lock=v4.v2.read(lockpath)
        name=lock["winner"]
        path=RUN/f"{name}.joblib"
        assert fingerprint(path)==lock["sha256"] and fingerprint(Path(__file__))==lock["code"]
        models,shared,cuts=joblib.load(path)
        rows,x=inputs("test")
        s=predict(models,x,shared)
        pred=decisions(s,cuts)
        report=results(rows,pred)
        later=[r["hop"]!=4 for r in rows]
        report["without_hop4"]=results([r for r,keep in zip(rows,later) if keep],pred[later])["macro_f1"]
        write_json(REPORT/"test.json",report)
        save_predictions(RUN/"preds_test.jsonl",rows,s,cuts,name,"both",18)
        print(name,report["macro_f1"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","test"))
    run(parser.parse_args().stage)
