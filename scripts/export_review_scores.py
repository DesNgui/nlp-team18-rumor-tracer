"""Export held-story development and frozen test warning scores for queue evaluation."""
import json
import joblib
import numpy as np
from rumor_tracer.models import claimdriftnet_v7 as v7

def main():
    out=v7.REPORT.with_name("review-workload")
    out.mkdir(exist_ok=True)
    _,families,dev=joblib.load(v7.RUN/"models.joblib")
    stories=np.array([r["seed_id"] for r in dev])
    versions={"V6":"v6_rank","V7":"expanded_rank"}
    for split in ("dev","test"):
        rows=v7.read_jsonl(v7.v4.ROOT/f"data/splits/{split}.jsonl")
        scores={}
        for label,method in versions.items():
            if split=="dev":
                assert [r["row_id"] for r in rows]==[r["row_id"] for r in dev]
                matrix=np.zeros((len(dev),4))
                for story in np.unique(stories):
                    fit=stories!=story
                    s=v7.combine(method,v7.select(families,fit),v7.targets(dev)[fit][:,v7.COLS],v7.select(families,~fit))
                    matrix[~fit]=s[:,v7.COLS]
            else:
                rec=v7.read_jsonl(v7.RUN/f"{method}_test.jsonl")
                assert [r["row_id"] for r in rows]==[r["row_id"] for r in rec]
                matrix=np.array([[r["scores"][k] for k in v7.v4.v2.FLAGS] for r in rec])
            scores[label]=matrix
        with (out/f"{split}_scores.jsonl").open("w",encoding="utf8") as f:
            for i,r in enumerate(rows):
                print(json.dumps({"row_id":r["row_id"],**{k:v[i].tolist() for k,v in scores.items()}}),file=f)

if __name__=="__main__":
    main()
