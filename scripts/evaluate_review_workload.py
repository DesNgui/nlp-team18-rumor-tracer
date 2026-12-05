"""Reproduce detection at a fixed budget from the compact scores in the repository."""
import json
import numpy as np
from rumor_tracer.eval.fixed_split import read_jsonl
from rumor_tracer.paths import ROOT
from rumor_tracer.models.fixed_split import write_json

OUT=ROOT/"report/results/review-workload"
FLAGS=("parent_contradiction","parent_addition","root_contradiction","root_addition")

def queue(values, ids, slots):
    # Stable tie break by ID, without access to answers.
    return np.lexsort((ids,-values))[:slots]

def main():
    summary={}
    for split in ("dev","test"):
        rows=read_jsonl(ROOT/f"data/splits/{split}.jsonl")
        records=read_jsonl(OUT/f"{split}_scores.jsonl")
        ids=np.array([r["row_id"] for r in rows])
        assert list(ids)==[r["row_id"] for r in records]
        y=np.array([any(r["labels"][k] for k in FLAGS) for r in rows])
        groups=np.array([r["seed_id"] for r in rows])
        summary[split]={}
        for pooled in ("max","mean_top_two"):
            values={}
            for version in ("V6","V7"):
                s=np.sort(np.array([r[version] for r in records]),axis=1)
                values[version]=s[:,-1] if pooled=="max" else s[:,-2:].mean(axis=1)
            for budget in (.1,.2,.3):
                slots=round(len(rows)*budget)
                result={}
                for v,s in values.items():
                    hits=int(y[queue(s,ids,slots)].sum())
                    result[v]=dict(slots=slots,caught=hits,false_alarms=slots-hits,missed=int(y.sum())-hits)
                rng=np.random.default_rng(18)
                blocks=[np.flatnonzero(groups==g) for g in sorted(set(groups))]
                differences=[]
                for draw in rng.integers(len(blocks),size=(2000,len(blocks))):
                    ix=np.concatenate([blocks[j] for j in draw])
                    counts=[y[ix[queue(s[ix],ids[ix],slots)]].sum() for s in values.values()]
                    differences.append(int(counts[1]-counts[0]))
                result["v7_minus_v6_caught_ci95"]=np.quantile(differences,[.025,.975]).tolist()
                summary[split][f"{pooled}_{budget:.0%}"]=result
    write_json(OUT/"results.json",summary)
    for split,table in summary.items():
        print(split,[(k,v["V6"]["caught"],v["V7"]["caught"],v["v7_minus_v6_caught_ci95"]) for k,v in table.items()])

if __name__=="__main__":
    main()
