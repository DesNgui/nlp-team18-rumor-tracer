"""Separate required-original-fact coverage. No claimed gold omission metric."""
import argparse
import json
import yaml
from pathlib import Path

from rumor_tracer.eval.fixed_split import load_fixed_data,read_jsonl,fingerprint
from rumor_tracer.extract.claims import text_id
from rumor_tracer.models.fixed_split import write_json
from rumor_tracer.paths import ROOT


def run(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='claimdriftnet-v1')
    args=parser.parse_args(argv)
    if Path(args.run).name != args.run: parser.error('Use a single run name')
    from rumor_tracer.models.claim_experiment import validate_claims
    validate_claims()
    import huggingface_hub.file_download as hub
    hub.are_symlinks_supported=lambda cache_dir=None:False
    from rt_baselines.nli import ZeroShotNLI
    folder=ROOT/"data/claims"
    extraction={m["text_id"]:m for m in read_jsonl(folder/"messages.jsonl")}
    required={m["text_id"]:m for m in read_jsonl(folder/"required_claims.jsonl")}
    data,dataset=load_fixed_data(ROOT)
    config=yaml.safe_load((ROOT/'configs/models/claimdriftnet_v1.yaml').read_text())
    model=ZeroShotNLI(model_name=config['encoder'],batch_size=4,revision=config['encoder_revision'])
    identity=[]
    for key,selection in required.items():
        source=extraction[key]
        claims=[c for c in source['claims'] if c['claim_id'] in selection['required_claim_ids']]
        probabilities=model.probs([source['text']]*len(claims),[c['text'] for c in claims])
        identity.append({'seed_ids':source['seed_ids'],'required_claims':len(claims),
                         'classified_preserved':sum(int(p.argmax())==0 for p in probabilities)})
    identity_total=sum(r['required_claims'] for r in identity)
    identity_preserved=sum(r['classified_preserved'] for r in identity)
    write_json(ROOT/'runs'/args.run/'coverage_identity_checks.json',{'roots':identity,'total_required_claims':identity_total,
        'classified_preserved':identity_preserved,'preservation_fraction':identity_preserved/identity_total,
        'purpose':'Positive control: the original itself should support its own source-quoted required facts. This is not task omission accuracy.'})
    for split,rows in data.items():
        out=[]
        for row in rows:
            root=text_id(row["root_text"])
            wanted=set(required[root]["required_claim_ids"])
            claims=[c for c in extraction[root]["claims"] if c["claim_id"] in wanted]
            p=model.probs([row["child_text"]]*len(claims),[c["text"] for c in claims])
            facts=[{"claim_id":c["claim_id"],"text":c["text"],"status":("preserved","not_supported","contradicted")[int(pr.argmax())],
                    "support_score":float(pr[0]),"contradiction_score":float(pr[2])} for c,pr in zip(claims,p)]
            count=sum(f["status"]=="preserved" for f in facts)
            out.append({"row_id":row["row_id"],"required_claims":len(facts),"preserved":count,"coverage":count/len(facts),"facts":facts})
        path=ROOT/"runs"/args.run/f"coverage_{split}.jsonl";path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("".join(json.dumps(r)+"\n" for r in out),encoding="utf-8")
        print("COVERAGE",split,len(out),flush=True)
    write_json(ROOT/"runs"/args.run/"coverage_manifest.json",{"dataset_sha256":dataset["hops_sha256"],
               "required_claims_sha256":fingerprint(folder/"required_claims.jsonl"),"verifier":"frozen DeBERTa NLI",
               "verifier_revision":config['encoder_revision'],
               'original_identity_preservation_fraction':identity_preserved/identity_total,
               "decision":"argmax entailment/neutral/contradiction; no threshold tuning without coverage gold",
               "limit":"Not-supported is not proof of omission. No coverage/omission accuracy claimed without task-specific gold labels."})


if __name__=="__main__":run()
