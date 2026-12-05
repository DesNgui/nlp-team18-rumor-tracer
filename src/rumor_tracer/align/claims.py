"""Retrieve up to three candidate reference claims; similarity is never a drift verdict."""
import json
import re
from pathlib import Path

import numpy as np

from rumor_tracer.eval.fixed_split import load_fixed_data, read_jsonl, fingerprint
from rumor_tracer.extract.claims import text_id, inventory, validate_extraction
from rumor_tracer.models.fixed_split import write_json
from rumor_tracer.paths import ROOT

CORE_LABELS = ("parent_contradiction", "parent_addition", "root_contradiction", "root_addition")


def factual_features(child, reference):
    """Four explicit checks; approximate signals, never expected answers."""
    def numbers(s):
        return set(re.findall(r"\d+(?:[,.]\d+)*(?:\s*%)?", s.lower().replace(",", "")))
    def dates(s):
        result=set(re.findall(r"\b(?:19|20)\d\d\b|\bq[1-4]\b|\b(?:january|february|march|april|june|july|august|september|october|november|december)\b", s.lower()))
        if re.search(r'\b(?:in|during|since|last|next|this|by)\s+may\b|\b\d{1,2}\s+may\b|\bmay\s+\d',s,re.I): result.add('may')
        return result
    def negative(s):
        return bool(re.search(r"\b(?:not|no|never|without|neither)\b|n't\b", s.lower()))
    def hedged(s):
        return bool(re.search(r"\b(?:may|might|could|expected|approximately|about|roughly|up to)\b", s.lower()))
    return [float(numbers(child) != numbers(reference)), float(dates(child) != dates(reference)),
            float(negative(child) != negative(reference)), float(hedged(child) != hedged(reference))]


def build():
    from rt_baselines.sbert import Encoder
    folder = ROOT / "data/claims"
    gate = json.loads((folder / "pilot_check.json").read_text())
    if not gate.get("passed"):
        raise ValueError("Pilot has not passed")
    data, dataset = load_fixed_data(ROOT)
    extraction_manifest = json.loads((folder/'extraction_manifest.json').read_text())
    if extraction_manifest['dataset_sha256'] != dataset['hops_sha256'] or gate['prompt_sha256'] != extraction_manifest['prompt_sha256']:
        raise ValueError('Pilot, extraction and dataset versions differ')
    from rumor_tracer.extract import claims as extractor
    if gate.get('extractor_sha256') != fingerprint(Path(extractor.__file__)):
        raise ValueError('Extractor changed after the checked pilot')
    extraction = {m["text_id"]: m for m in read_jsonl(folder / "messages.jsonl")}
    messages,_ = inventory()
    if set(extraction) != set(messages): raise ValueError('Claim inventory does not match the complete dataset')
    for key,message in messages.items():
        record=extraction[key]
        if record['text'] != message['text'] or record['aliases'] != message['aliases']:
            raise ValueError('Claim source text/aliases changed')
        if record['claims'] != validate_extraction(message['text'],record['raw_claims'],key):
            raise ValueError('Claim normalization changed after extraction')
    required=read_jsonl(folder/'required_claims.jsonl')
    roots={key for key,m in messages.items() if any(a.endswith(':root') for a in m['aliases'])}
    if {r['text_id'] for r in required}!=roots or len(required)!=len(roots):
        raise ValueError('Required-original-claim selections are incomplete or repeated')
    for record in required:
        if record['policy_sha256']!=gate['required_policy_sha256'] or not record['required_claim_ids'] or not set(record['required_claim_ids'])<={c['claim_id'] for c in extraction[record['text_id']]['claims']}:
            raise ValueError('Required-claim policy or selected IDs changed')
    needed = {text_id(r[k]) for rows in data.values() for r in rows for k in ("root_text", "parent_text", "child_text")}
    if not needed <= extraction.keys():
        raise ValueError(f"Extraction incomplete: {len(needed - extraction.keys())} texts missing")
    encoder = Encoder(device="cpu", batch_size=16)
    # Pin retrieval to the same downloaded checkpoint used by the existing baselines.
    from sentence_transformers import SentenceTransformer
    encoder._model = SentenceTransformer(encoder.model_name, revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', device='cpu')
    all_texts = [c["text"] for m in extraction.values() for c in m["claims"]]
    encoder.encode(all_texts)
    def candidates(child, refs):
        scores = encoder.encode([child])[0] @ encoder.encode([c["text"] for c in refs]).T
        indexes = np.argsort(-scores, kind="stable")[:3]
        return [{**refs[i], "similarity": float(scores[i])} for i in indexes]
    counts = {}
    for split, rows in data.items():
        output = []
        for row in rows:
            child_claims = extraction[text_id(row["child_text"])]["claims"]
            reference_claims = {ref: extraction[text_id(row[ref + "_text"])]["claims"] for ref in ("parent", "root")}
            claims = []
            for child in child_claims:
                entry = {"claim_id": child["claim_id"], "text": child["text"], "evidence": child["evidence"]}
                for ref in ("parent", "root"):
                    matches = candidates(child["text"], reference_claims[ref])
                    entry[ref + "_candidates"] = matches
                    entry[ref + "_features"] = factual_features(child["text"], matches[0]["text"]) if matches else [0.] * 4
                claims.append(entry)
            output.append({"row_id": row["row_id"], "seed_id": row["seed_id"], "chain_id": row["chain_id"], "hop": row["hop"],
                           "claims": claims, "labels": {k: row["labels"][k] for k in CORE_LABELS}})
        path = folder / f"aligned_{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in output), encoding="utf-8")
        counts[split] = {"messages": len(output), "child_claims": sum(len(r["claims"]) for r in output), "sha256": fingerprint(path)}
    write_json(folder / "alignment_manifest.json", {"dataset_sha256": dataset["hops_sha256"], "extractions_sha256": fingerprint(folder / "messages.jsonl"),
               "extractor_prompt_sha256": gate["prompt_sha256"], "encoder": encoder.model_name,
               "encoder_revision": '1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
               'required_claims_sha256':fingerprint(folder/'required_claims.jsonl'),
               "top_k": 3, "no_match_allowed": True, "matching_is_support": False, "counts": counts})
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    build()
