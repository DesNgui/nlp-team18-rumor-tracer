"""ClaimDriftNet experiment: cached claims, dev-only choices, separate test stage."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml

from rumor_tracer.align.claims import CORE_LABELS
from rumor_tracer.eval.fixed_split import (load_fixed_data, read_jsonl, fingerprint, fit_thresholds,
    targets, evaluate, save_predictions, paired_context_comparison)
from rumor_tracer.models.fixed_split import write_json,free_memory
from rumor_tracer.paths import ROOT,RUNS


def six_scores(core):
    core=np.asarray(core,float)
    if core.ndim!=2 or core.shape[1]!=4 or not np.isfinite(core).all() or ((core<0)|(core>1)).any():
        raise ValueError('Expected four finite probability scores per message')
    result=np.full((len(core),6),np.nan)
    result[:,[0,1,3,4]]=core
    return result


def validate_claims():
    raw,dataset=load_fixed_data(ROOT)
    folder=ROOT/"data/claims"
    manifest=json.loads((folder/"alignment_manifest.json").read_text())
    if dataset["hops_sha256"]!=manifest["dataset_sha256"] or fingerprint(folder/"messages.jsonl")!=manifest["extractions_sha256"]:
        raise ValueError("Claim cache no longer matches the frozen dataset")
    if fingerprint(folder/'required_claims.jsonl')!=manifest['required_claims_sha256']:
        raise ValueError('Required-claim selections changed after preparation')
    aligned={name:read_jsonl(folder/f"aligned_{name}.jsonl") for name in raw}
    for split,rows in aligned.items():
        if fingerprint(folder/f"aligned_{split}.jsonl")!=manifest["counts"][split]["sha256"]:
            raise ValueError("Aligned data changed after preparation")
        if [r["row_id"] for r in rows]!=[r["row_id"] for r in raw[split]]:
            raise ValueError("Raw/aligned message order differs")
        for row,source in zip(rows,raw[split]):
            if row["labels"]!={k:source["labels"][k] for k in CORE_LABELS}:
                raise ValueError("Message supervision changed")
    return raw,aligned,manifest


def frozen_claim_scores(rows,context,checkpoint,revision=None):
    from rt_baselines.nli import ZeroShotNLI
    from rumor_tracer.models.message_baselines import references
    model=ZeroShotNLI(model_name=checkpoint,batch_size=4,revision=revision)
    pairs=[]; locations=[]
    for i,row in enumerate(rows):
        for j,claim in enumerate(row["claims"]):
            for ref in references(context):
                pairs.append((" ".join(c["text"] for c in claim[ref+"_candidates"]),claim["text"]))
                locations.append((i,j,ref))
    probabilities=model.probs([a for a,b in pairs],[b for a,b in pairs])
    by={}
    for location,p in zip(locations,probabilities):
        by[location]=[float(p[2]),float(p[1])]
    result=[]
    for i,row in enumerate(rows):
        values=[]
        for j in range(len(row["claims"])):
            values.append(sum([by[(i,j,ref if context=="both" else context)] for ref in ("parent","root")],[]))
        result.append(np.max(values,axis=0))
    del model;free_memory()
    return np.array(result)


def tasks(config):
    for variant in config["variants"]:
        for seed in config["seeds"]:
            yield variant,seed
    for context in ("parent","root","both"):
        yield {"name":"claims_nli_"+context,"context":context,"frozen":True},18


def metrics(raw,scores,thresholds,config):
    result=evaluate(raw,scores,thresholds,config["bootstrap_passages"])
    result['by_hop']={}
    for hop in range(1,6):
        indexes=[i for i,r in enumerate(raw) if r['hop']==hop]
        if indexes:
            result['by_hop'][str(hop)]=evaluate([raw[i] for i in indexes],scores[indexes],thresholds,0)
    for name,indexes in (("later_hops",[i for i,r in enumerate(raw) if r["hop"]>1]),("without_hop4",[i for i,r in enumerate(raw) if r["hop"]!=4])):
        result[name]=evaluate([raw[i] for i in indexes],scores[indexes],thresholds,config["bootstrap_passages"])
    result["task"]="contradiction and addition only; omission not trained"
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit","test","summary"])
    parser.add_argument("--run",default="claimdriftnet-v1")
    parser.add_argument("--only-variant")
    args=parser.parse_args(argv)
    if Path(args.run).name!=args.run:
        parser.error("Use a single run name")
    if os.name=="nt":
        import huggingface_hub.file_download as hub
        hub.are_symlinks_supported=lambda cache_dir=None:False
    import torch
    torch.set_num_threads(4)
    from rumor_tracer.models import claimdriftnet as net
    config=yaml.safe_load((ROOT/"configs/models/claimdriftnet_v1.yaml").read_text())
    raw,data,alignment=validate_claims()
    out=RUNS/args.run
    source_paths=['models/claimdriftnet.py','models/claim_experiment.py','align/claims.py','eval/fixed_split.py']
    spec={"config":config,"alignment":alignment,"code_sha256":{p:fingerprint(ROOT/'src/rumor_tracer'/p) for p in source_paths}}
    spec['nli_code_sha256']=fingerprint(ROOT/'src/rt_baselines/nli.py')
    if (out/"spec.json").exists():
        if json.loads((out/"spec.json").read_text())!=spec:
            raise ValueError("Run settings/cache changed; choose a new run name")
    elif args.stage=="fit":
        write_json(out/"spec.json",spec)
        import platform,importlib.metadata
        write_json(out/'environment.json',{'python':platform.python_version(),'platform':platform.platform(),
            'packages':{name:importlib.metadata.version(name) for name in ('torch','transformers','sentence-transformers','bitsandbytes','numpy','scikit-learn','accelerate')},
            'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    else:
        raise ValueError("Fit first")
    all_tasks=list(tasks(config))
    if args.only_variant and args.only_variant not in {v['name'] for v,s in all_tasks}:
        parser.error('Unknown variant name: '+args.only_variant)
    if args.stage=='fit' and (out/'test_protocol.json').exists() and any(not (out/v['name']/f'seed-{s}'/'fit_complete.json').exists() for v,s in all_tasks):
        raise ValueError('Test has already been opened; use a new run name instead of refitting this run')
    if args.stage=="test":
        missing=[(v["name"],s) for v,s in all_tasks if not (out/v["name"]/f"seed-{s}"/"fit_complete.json").exists()]
        if missing:
            raise ValueError(f"All fits must finish before test: {missing}")
        if not (out/'test_protocol.json').exists():
            from rumor_tracer.eval import guard_test_access
            guard_test_access('test',True,args.run,who='local ClaimDriftNet run; all 15 dev fits completed')
        write_json(out/"test_protocol.json",{"threshold_source":"dev only","fit_jobs":len(all_tasks),"dataset_sha256":alignment["dataset_sha256"]})
    for variant,seed in all_tasks:
        if args.only_variant and variant["name"]!=args.only_variant:
            continue
        folder=out/variant["name"]/f"seed-{seed}"
        if args.stage=="fit" and not (folder/"fit_complete.json").exists():
            print(f"FIT {variant['name']}/{seed}",flush=True)
            folder.mkdir(parents=True,exist_ok=True)
            if variant.get("frozen"):
                core=frozen_claim_scores(data["dev"],variant["context"],config["encoder"],config['encoder_revision'])
            else:
                core=net.train(data["train"],data["dev"],variant["context"],seed,config,folder,variant["factual_features"])
                reloaded,_,truncated=net.predict(folder/'checkpoint',data['dev'],variant['context'],config)
                difference=float(np.abs(core-reloaded).max())
                write_json(folder/'checkpoint_reload_check.json',{'messages':len(reloaded),'max_probability_difference':difference,'truncated_dev_claim_inputs':truncated})
                if difference>0.0005:raise ValueError('Reloaded detector differs from its selected checkpoint scores')
                core=reloaded
            scores=six_scores(core); thresholds=fit_thresholds(scores,targets(raw["dev"]))
            write_json(folder/"thresholds.json",{"source":"dev","values":thresholds})
            save_predictions(folder/"preds_dev.jsonl",raw["dev"],scores,thresholds,variant["name"],variant["context"],seed)
            weights={p.name:fingerprint(p) for p in (folder/'checkpoint').glob('*.safetensors')} if not variant.get('frozen') else {}
            write_json(folder/"fit_complete.json",{"thresholds_sha256":fingerprint(folder/"thresholds.json"),"checkpoint_sha256":weights,"variant":variant,"seed":seed})
        if args.stage=="test" and not (folder/"metrics_test.json").exists():
            expected=json.loads((folder/"fit_complete.json").read_text())["thresholds_sha256"]
            if fingerprint(folder/"thresholds.json")!=expected:
                raise ValueError("Thresholds changed after fitting")
            complete=json.loads((folder/'fit_complete.json').read_text())
            for name,sha in complete.get('checkpoint_sha256',{}).items():
                if fingerprint(folder/'checkpoint'/name)!=sha: raise ValueError('Checkpoint changed after fitting')
            thresholds=json.loads((folder/"thresholds.json").read_text())["values"]
            if variant.get("frozen"):
                core=frozen_claim_scores(data["test"],variant["context"],config["encoder"],config['encoder_revision'])
            else:
                core,explanations,truncated=net.predict(folder/"checkpoint",data["test"],variant["context"],config)
                write_json(folder/"claim_explanations.json",{"labels":CORE_LABELS,"truncated_inputs":truncated,"messages":explanations,
                           "limit":"Claim scores learned from message labels; not independently validated claim verdicts"})
            scores=six_scores(core)
            save_predictions(folder/"preds_test.jsonl",raw["test"],scores,thresholds,variant["name"],variant["context"],seed)
            result=metrics(raw["test"],scores,thresholds,config)
            write_json(folder/"metrics_test.json",result)
            print(f"TEST {variant['name']}/{seed}: core F1={result['macro_f1_supported']:.4f}",flush=True)
    if args.stage in ("test","summary"):
        summarize(out,config,raw)


def summarize(out,config,raw):
    rows=[]
    for variant in [v for v in config["variants"]]+[{"name":"claims_nli_"+c,"frozen":True} for c in ("parent","root","both")]:
        results=[]
        for seed in [18] if variant.get("frozen") else config["seeds"]:
            path=out/variant["name"]/f"seed-{seed}"/"metrics_test.json"
            if path.exists(): results.append(json.loads(path.read_text()))
        if results:
            rows.append({"variant":variant["name"],"completed_seeds":len(results),
                "f1_mean":float(np.mean([r["macro_f1_supported"] for r in results])),"f1_std":float(np.std([r["macro_f1_supported"] for r in results])),
                "auroc_mean":float(np.mean([r["mean_auroc_supported"] for r in results])),
                "without_hop4_f1":float(np.mean([r["without_hop4"]["macro_f1_supported"] for r in results]))})
    comparisons=[]
    for path in (RUNS/"fixed-split-v1").rglob("preds_test.jsonl"):
        records=read_jsonl(path)
        by_id={r["row_id"]:r for r in records}
        ordered=[by_id[r["row_id"]] for r in raw["test"]]
        if any(any(r["scores"][label] is None for label in CORE_LABELS) for r in ordered):continue
        core=np.array([[r["scores"][k] for k in CORE_LABELS] for r in ordered])
        thresholds=json.loads((path.parent/"thresholds.json").read_text())["values"]
        thresholds[2]=thresholds[5]=None
        result=metrics(raw["test"],six_scores(core),thresholds,config)
        result.update({"model":records[0]["model"],"context":records[0]["context"],"seed":records[0]["training_seed"],
                       "source":str(path.relative_to(ROOT)),"note":"Existing six-output model, re-scored on contradiction/addition only; no re-training or test threshold selection"})
        comparisons.append(result)
    write_json(out/"baseline_core_comparisons.json",comparisons)
    write_json(out/"summary.json",{"labels":CORE_LABELS,"rows":rows,"test_messages":150,"annotation_scope":"Current message labels; only targeted corrections"})
    paired=[]
    later=[r for r in raw["test"] if r["hop"]>1]
    for name in ("claims_both","claimdriftnet"):
        for single,columns in (("claims_parent",(0,1)),("claims_root",(3,4))):
            predictions=[]
            complete=True
            for variant in (name,single):
                seed_values=[]
                for seed in config["seeds"]:
                    path=out/variant/f"seed-{seed}"/"preds_test.jsonl"
                    if not path.exists():complete=False;break
                    by_id={r["row_id"]:r for r in read_jsonl(path)}
                    seed_values.append(np.array([[by_id[r["row_id"]]["predictions"][k] or 0 for k in
                        ("parent_contradiction","parent_addition","parent_omission","root_contradiction","root_addition","root_omission")] for r in later]))
                predictions.append(seed_values)
            if complete:
                result=paired_context_comparison(later,*predictions,columns,config["bootstrap_passages"])
                result.update({"both_variant":name,"single_variant":single});paired.append(result)
    write_json(out/"context_comparisons.json",paired)


if __name__=="__main__":
    main()
