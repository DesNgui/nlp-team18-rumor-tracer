"""Fuse model families by their ranks relative to the development messages."""
import argparse
from pathlib import Path
import joblib
import numpy as np
from rumor_tracer.models import claimdriftnet_v4 as v4
from rumor_tracer.models.claimdriftnet_v3 import results
from rumor_tracer.eval.fixed_split import fit_thresholds, targets, decisions, save_predictions, fingerprint
from rumor_tracer.models.fixed_split import write_json

RUN=v4.RUN.with_name("claimdriftnet-v6")
REPORT=v4.REPORT.with_name("claimdriftnet-v6")


def families(split):
    rows,x=v4.inputs(split)
    def load(path):
        records=v4.read_jsonl(path)
        assert [r["row_id"] for r in records]==[r["row_id"] for r in rows]
        return np.array([[r["scores"][k] for k in v4.v2.FLAGS] for r in records])
    run=v4.RUN.parent
    ft=run/"fixed-split-v1/deberta_ft"
    baseline=run/"fixed-split-v1"
    by_context={ctx:np.mean([load(ft/ctx/f"seed-{seed}"/f"preds_{split}.jsonl") for seed in (13,42,87)],axis=0)
                for ctx in ("parent","root","both")}
    fine=(by_context["both"]+np.c_[by_context["parent"][:,:2],by_context["root"][:,2:]])/2
    trees,_=joblib.load(v4.RUN/"text_trees.joblib")
    tree=v4.scores(trees,v4.project(x,"text_trees"))[:,v4.v2.COLUMNS]
    return rows,dict(trees=tree,finetuned=fine,
        claims=load(v4.v2.RUN/f"qwen_claims_{split}.jsonl"),
        sentence=load(baseline/"alignscore/both/seed-18"/f"preds_{split}.jsonl"),
        nli=load(baseline/"nli_zeroshot/both/seed-18"/f"preds_{split}.jsonl"))


def fuse(values,reference):
    ranked=[]
    for name in values:
        matrix=values[name]
        columns=[]
        for i in range(4):
            base=np.sort(reference[name][:,i])
            left=np.searchsorted(base,matrix[:,i],"left")
            right=np.searchsorted(base,matrix[:,i],"right")
            columns.append((left+right)/(2*len(base)))
        ranked.append(np.array(columns).T)
    return v4.v2.six_scores(np.mean(ranked,axis=0))


def robust_cuts(rows,s):
    # Median over leave-one-story-out threshold fits limits individual story influence.
    cuts=[]
    for story in sorted({r["seed_id"] for r in rows}):
        mask=np.array([r["seed_id"]!=story for r in rows])
        cuts.append([fit for fit in fit_thresholds(s[mask],targets(rows)[mask]) if fit is not None])
    four=np.median(cuts,axis=0).tolist()
    return [*four[:2],None,*four[2:],None]


def main(stage):
    RUN.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True,parents=True)
    lockpath=REPORT/"lock.json"
    if stage=="fit":
        if (REPORT/"test.json").exists():
            raise ValueError("Completed run")
        dev,d=families("dev")
        s=fuse(d,d)
        cuts=robust_cuts(dev,s)
        save_predictions(RUN/"preds_dev.jsonl",dev,s,cuts,"v6","both",18)
        write_json(REPORT/"development.json",results(dev,decisions(s,cuts)))
        write_json(lockpath,dict(thresholds=cuts,reference={k:v.tolist() for k,v in d.items()},
                                  code=fingerprint(Path(__file__))))
    else:
        lock=v4.v2.read(lockpath)
        assert fingerprint(Path(__file__))==lock["code"]
        rows,x=families("test")
        s=fuse(x,{k:np.array(v) for k,v in lock["reference"].items()})
        cuts=lock["thresholds"]
        pred=decisions(s,cuts)
        report=results(rows,pred)
        mask=[r["hop"]!=4 for r in rows]
        report["without_hop4"]=results([r for r,k in zip(rows,mask) if k],pred[mask])["macro_f1"]
        write_json(REPORT/"test.json",report)
        save_predictions(RUN/"preds_test.jsonl",rows,s,cuts,"v6","both",18)
    print(stage,v4.v2.read(REPORT/("development.json" if stage=="fit" else "test.json"))["macro_f1"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","test"))
    main(parser.parse_args().stage)
