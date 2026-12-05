"""V7: compare learned claim pooling and fusion on grouped story splits."""
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from torch import nn

from rumor_tracer.models import claimdriftnet_v6 as v6
from rumor_tracer.models.claimdriftnet_v3 import results
from rumor_tracer.eval.fixed_split import (targets, decisions, read_jsonl, save_predictions,
                                         paired_context_comparison, fingerprint)
from rumor_tracer.models.fixed_split import write_json

v4 = v6.v4
RUN = v6.RUN.with_name("claimdriftnet-v7")
REPORT = v6.REPORT.with_name("claimdriftnet-v7")
BASE = ("histogram", "attention", "attention_separate")
METHODS = ("v6_rank", *BASE, "median_rank", "expanded_rank", "stacked")
COLS = list(v4.v2.COLUMNS)


def inputs(split):
    rows, _ = v4.inputs(split)
    evidence = read_jsonl(v4.v2.RUN / f"evidence_{split}.jsonl")
    bags = []
    for row, record in zip(rows, evidence):
        values = []
        for claim in record["claims"]:
            pair = []
            for ref in ("parent", "root"):
                lexical = v4.text_features(claim["child_claim"], row[ref+"_text"])
                probabilities = [claim[ref][k] for k in ("support","contradiction","unsupported_addition")]
                pair.append(np.r_[probabilities, np.log1p(lexical)])
            values.append(pair)
        bags.append(np.asarray(values,dtype="float32"))
    return rows,bags


class Attention(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(width,24),nn.Tanh())
        self.gate = nn.Linear(24,2)
        self.verdict = nn.Linear(24,2)

    def forward(self,x,valid):
        h = self.embedding(x)
        weights = self.gate(h).masked_fill(~valid[:,:,None],-torch.inf).softmax(1)
        return (weights*self.verdict(h)).sum(1)


def tensor(bags, separate):
    lengths = [len(b) for b in bags for _ in range(2)]
    width = bags[0].shape[-1]*(1 if separate else 2)
    data = np.zeros((len(lengths),max(lengths),width),dtype="float32")
    for i,b in enumerate(bags):
        for ref in range(2):
            data[2*i+ref,:len(b)] = b[:,ref] if separate else np.c_[b[:,ref],b[:,1-ref]]
    return torch.from_numpy(data),torch.arange(max(lengths))[None,:]<torch.tensor(lengths)[:,None]


def histograms(bags):
    vectors=[]
    for bag in bags:
        per_ref=[]
        for ref in range(2):
            b=bag[:,ref]
            hist=[np.histogram(b[:,k],bins=np.linspace(0,1,6))[0]/len(b) for k in range(3)]
            per_ref.append(np.concatenate([*hist,b.mean(0),b.max(0)]))
        for ref in range(2):
            vectors.append(np.r_[per_ref[ref],per_ref[1-ref]])
    return np.array(vectors)


def train(bags,rows):
    y=targets(rows)[:,COLS].reshape(-1,2)
    hx=histograms(bags)
    fits={"histogram":[make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(hx,y[:,k])
                       for k in range(2)]}
    for name in BASE[1:]:
        x,valid=tensor(bags,name=="attention_separate")
        fits[name]=[]
        for seed in (13,42,87):
            torch.manual_seed(seed)
            net=Attention(x.shape[-1])
            opt=torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.02)
            loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y)-y.sum(0))/y.sum(0),dtype=torch.float))
            for _ in range(55):
                opt.zero_grad()
                loss(net(x,valid),torch.tensor(y,dtype=torch.float)).backward()
                opt.step()
            fits[name].append(net.state_dict())
    return fits


def infer(fits,bags):
    hx=histograms(bags)
    out={"histogram":np.column_stack([m.predict_proba(hx)[:,1] for m in fits["histogram"]]).reshape(-1,4)}
    with torch.no_grad():
        for name in BASE[1:]:
            x,valid=tensor(bags,name=="attention_separate")
            predictions=[]
            for weights in fits[name]:
                model=Attention(x.shape[-1])
                model.load_state_dict(weights)
                predictions.append(model(x,valid).sigmoid().numpy().reshape(-1,4))
            out[name]=np.mean(predictions,axis=0)
    return out


def combine(method,reference,labels,query):
    if method in BASE:
        return v4.v2.six_scores(query[method])
    names=[k for k in reference if k not in BASE]
    if method!="v6_rank":
        names.extend(("attention","histogram"))
    def ranked(data):
        return np.stack([v6.fuse({n:data[n]},{n:reference[n]})[:,COLS] for n in names],axis=-1)
    q=ranked(query)
    if method=="stacked":
        d=ranked(reference)
        columns=[]
        for j in range(4):
            y=labels[:,j]
            if len(np.unique(y))<2:
                columns.append(np.full(len(q),y.mean()))
            else:
                m=LogisticRegression(C=1,max_iter=500).fit(d[:,j],y)
                columns.append(m.predict_proba(q[:,j])[:,1])
        return v4.v2.six_scores(np.column_stack(columns))
    aggregate=np.median if method=="median_rank" else np.mean
    return v4.v2.six_scores(aggregate(q,axis=2))


def calibrated(method,ref,rows,query):
    y=targets(rows)[:,COLS]
    cuts=v6.robust_cuts(rows,combine(method,ref,y,ref))
    scores=combine(method,ref,y,query)
    return scores,cuts


def select(data,mask):
    return {key:x[mask] for key,x in data.items()}


def evaluate_grouped(dev,d):
    groups=np.array([r["seed_id"] for r in dev])
    summary={}
    for method in METHODS:
        pred=np.zeros((len(dev),6),int)
        for story in np.unique(groups):
            fit=groups!=story
            s,c=calibrated(method,select(d,fit),[r for r,k in zip(dev,fit) if k],select(d,~fit))
            pred[~fit]=decisions(s,c)
        summary[method]=results(dev,pred)
    return summary


def train_story_check(rows,bags):
    # Each of five folds contains one story from each source group.
    with (v4.ROOT/"data/splits/passage_membership.csv").open(encoding="utf-8-sig") as f:
        members=[m for m in csv.DictReader(f) if m["split"]=="train"]
    fold={}
    for source in sorted({m["source_group"] for m in members}):
        ids=sorted(m["seed_id"] for m in members if m["source_group"]==source)
        assert len(ids)==5
        fold.update({story:i for i,story in enumerate(ids)})
    which=np.array([fold[r["seed_id"]] for r in rows])
    predictions={m:np.zeros((len(rows),6),int) for m in BASE}
    for i in range(5):
        valid=which==i
        cal=which==(i+1)%5
        fit=~(valid|cal)
        subset=lambda items,mask:[item for item,keep in zip(items,mask) if keep]
        models=train(subset(bags,fit),subset(rows,fit))
        calibration=infer(models,subset(bags,cal))
        held=infer(models,subset(bags,valid))
        for m in BASE:
            s,c=calibrated(m,calibration,subset(rows,cal),held)
            predictions[m][valid]=decisions(s,c)
    return {m:results(rows,p) for m,p in predictions.items()}


def main(stage):
    torch.set_num_threads(1)
    RUN.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True,parents=True)
    lockpath=REPORT/"lock.json"
    fitpath=RUN/"models.joblib"
    if stage=="fit":
        if (REPORT/"test.json").exists():
            raise ValueError("Completed experiment")
        rows,bags=inputs("train")
        write_json(REPORT/"training_story_folds.json",train_story_check(rows,bags))
        models=train(bags,rows)
        dev,db=inputs("dev")
        _,d=v6.families("dev")
        d.update(infer(models,db))
        summary=evaluate_grouped(dev,d)
        winner=max((m for m in METHODS if m!="v6_rank"),key=lambda m:summary[m]["macro_f1"])
        write_json(REPORT/"development.json",summary)
        joblib.dump((models,d,dev),fitpath,compress=3)
        write_json(lockpath,dict(primary=winner,methods=METHODS,model=fingerprint(fitpath),
                                 code=fingerprint(Path(__file__))))
        print("Held-story dev:",{k:round(v["macro_f1"],4) for k,v in summary.items()},winner)
        return
    lock=v4.v2.read(lockpath)
    assert fingerprint(fitpath)==lock["model"] and fingerprint(Path(__file__))==lock["code"]
    models,d,dev=joblib.load(fitpath)
    rows,tb=inputs("test")
    _,t=v6.families("test")
    t.update(infer(models,tb))
    preds={}
    report={}
    no4=np.array([r["hop"]!=4 for r in rows])
    for m in lock["methods"]:
        s,c=calibrated(m,d,dev,t)
        p=decisions(s,c)
        preds[m]=p
        save_predictions(RUN/f"{m}_test.jsonl",rows,s,c,m,"separate" if m=="attention_separate" else "both",18)
        report[m]=results(rows,p)
        report[m]["without_hop4"]=results([r for r,k in zip(rows,no4) if k],p[no4])["macro_f1"]
    comparisons={}
    for a,b in [(lock["primary"],"v6_rank"),("attention","attention_separate")]:
        mask=np.array([r["hop"]>1 if a=="attention" and b=="attention_separate" else True for r in rows])
        comparisons[a+"_vs_"+b]=paired_context_comparison([r for r,k in zip(rows,mask) if k],
                [preds[a][mask]],[preds[b][mask]],COLS)
    write_json(REPORT/"test.json",report)
    write_json(REPORT/"paired.json",comparisons)
    print("Test:",{k:round(v["macro_f1"],4) for k,v in report.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","test"))
    main(parser.parse_args().stage)
