"""Compare the team's original frozen ensemble on the four-warning split."""
import io
import json
import openpyxl
import subprocess
import numpy as np
from rumor_tracer.models import align_claims_v2 as v2
from rumor_tracer.models.claimdriftnet_v3 import results

TEAM="b03a5db3f1c0473d4852ed3c8657e020831c26e8"

def git_rows(commit,path):
    raw=subprocess.check_output(["git","show",f"{commit}:{path}"],cwd=v2.ROOT)
    return [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]

def main():
    blob=subprocess.check_output(["git","show",TEAM+":results/baselines/baseline_scores_all_passages.xlsx"],cwd=v2.ROOT)
    workbook=openpyxl.load_workbook(io.BytesIO(blob),read_only=True)
    chains=workbook["chains"].values
    next(chains)
    old={(chain,hop):text for _,chain,_,hop,_,text in chains}
    workbook.close()
    scores={(r["chain_id"],r["hop"]):r["scores"] for r in git_rows(TEAM,"results/claimdriftnet/hop_scores.jsonl") if r["view"]=="both" and r["model"]=="claimdriftnet"}
    data={}
    for split in ("dev","test"):
        rows=v2.read_jsonl(v2.ROOT/f"data/splits/{split}.jsonl")
        matched=[r for r in rows if all(r[k].split()==old[r["chain_id"],hop].split() for k,hop in (("root_text",0),("parent_text",r["hop"]-1),("child_text",r["hop"])))]
        if split=="test" and len(matched)!=len(rows):
            raise ValueError("Test texts differ from scoring snapshot")
        s=v2.six_scores([[scores[r["chain_id"],r["hop"]][k] for k in v2.FLAGS] for r in matched])
        data[split]=(matched,s)
    dev,ds=data["dev"]
    test,ts=data["test"]
    cuts=v2.fit_thresholds(ds,v2.targets(dev))
    result=results(test,v2.decisions(ts,cuts))
    result.update(dev_matches=len(dev),test_matches=len(test),thresholds=cuts,source_commit=TEAM)
    v2.write_json(v2.REPORT.with_name("review-workload")/"team_ensemble.json",result)
    print(len(dev),len(test),result["macro_f1"])

if __name__=="__main__":
    main()
