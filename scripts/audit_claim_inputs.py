"""Record how many claim inputs exceed the declared detector length, without scoring labels."""
import argparse
from pathlib import Path

import yaml
from transformers import AutoTokenizer

from rumor_tracer.models.claim_experiment import validate_claims
from rumor_tracer.models.claimdriftnet import claim_inputs
from rumor_tracer.models.fixed_split import write_json
from rumor_tracer.paths import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='claimdriftnet-v1')
    args=parser.parse_args()
    if Path(args.run).name!=args.run:parser.error('Use a single run name')
    _,data,_=validate_claims()
    config=yaml.safe_load((ROOT/'configs/models/claimdriftnet_v1.yaml').read_text())
    tokenizer=AutoTokenizer.from_pretrained(config['encoder'],revision=config['encoder_revision'])
    result={'max_length':config['max_length'],'claim_chunk_size':config['claim_chunk_size'],'contexts':{},
            'limit':'Long text pairs are truncated by the tokenizer; all claim instances remain in message pooling.'}
    for context in ('parent','root','both'):
        result['contexts'][context]={}
        for split,rows in data.items():
            count=0; affected=[]; maximum=0
            for row in rows:
                pairs=[claim_inputs(claim,context)[:2] for claim in row['claims']]
                encoded=tokenizer([p[0] for p in pairs],[p[1] for p in pairs],truncation=False)
                lengths=[len(ids) for ids in encoded['input_ids']]
                bad=sum(n>config['max_length'] for n in lengths)
                count+=len(lengths);maximum=max(maximum,max(lengths))
                if bad:affected.append({'row_id':row['row_id'],'truncated_claim_inputs':bad})
            entry={'messages':len(rows),'claim_inputs':count,'longest_untruncated_tokens':maximum,
                   'truncated_claim_inputs':sum(r['truncated_claim_inputs'] for r in affected),'affected_messages':affected}
            result['contexts'][context][split]=entry
            print(context,split,'truncated',entry['truncated_claim_inputs'],'/',count,flush=True)
    write_json(ROOT/'runs'/args.run/'input_length_audit.json',result)


if __name__=='__main__':main()
