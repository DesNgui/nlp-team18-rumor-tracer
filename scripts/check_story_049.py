"""Sensitivity to the team's flagged development story, with base models fixed."""
import joblib
import numpy as np
from rumor_tracer.models import claimdriftnet_v7 as v
from rumor_tracer.models.fixed_split import write_json

def main():
    fits,d,dev=joblib.load(v.RUN/'models.joblib')
    keep=np.array([r['seed_id']!='seed_049' for r in dev])
    rows,bags=v.inputs('test')
    _,t=v.v6.families('test')
    t.update(v.infer(fits,bags))
    out={}
    for name in ('v6_rank','expanded_rank'):
        s,c=v.calibrated(name,v.select(d,keep),[r for r,k in zip(dev,keep) if k],t)
        out[name]=v.results(rows,v.decisions(s,c))
    write_json(v.REPORT.with_name('review-workload')/'without_dev_story_049.json',out)
    print({n:r['macro_f1'] for n,r in out.items()})

if __name__=='__main__':
    main()
