"""Frozen Qwen extraction, cached by exact text; pilot approval is required before full extraction."""
import argparse
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path

from rumor_tracer.eval.fixed_split import load_fixed_data, fingerprint, read_jsonl
from rumor_tracer.models.fixed_split import write_json
from rumor_tracer.paths import ROOT

PILOT = {"seed_001", "seed_011", "seed_021", "seed_033", "seed_041"}
MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def text_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def inventory():
    data, manifest = load_fixed_data(ROOT)
    messages = {}
    for split, rows in data.items():
        for row in rows:
            for alias, text in ((row["seed_id"] + ":root", row["root_text"]), (row["row_id"], row["child_text"])):
                key = text_id(text)
                record = messages.setdefault(key, {"text_id": key, "text": text, "aliases": [], "seed_ids": [], "splits": []})
                for field, value in (("aliases", alias), ("seed_ids", row["seed_id"]), ("splits", split)):
                    if value not in record[field]:
                        record[field].append(value)
    return messages, manifest


def parse_claims(raw):
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("No JSON object")
    value=raw[start:end+1]
    try:
        parsed=json.loads(value)
    except json.JSONDecodeError:
        # Accept a wrong/missing array closer only. Decode each JSON string without changing its content.
        prefix=re.match(r'\s*\{\s*"claims"\s*:\s*\[\s*',value)
        if prefix is None:raise
        position=prefix.end(); decoded=[]; decoder=json.JSONDecoder()
        while position<len(value):
            item,position=decoder.raw_decode(value,position)
            if not isinstance(item,str):raise ValueError("Expected claim string")
            decoded.append(item)
            while position<len(value) and value[position].isspace():position+=1
            if position<len(value) and value[position]==',':
                position+=1
                while position<len(value) and value[position].isspace():position+=1
                continue
            if re.fullmatch(r'[\]\}\s]+',value[position:]):break
            raise ValueError("Invalid JSON content beyond claim strings")
        parsed={"claims":decoded}
    claims = parsed["claims"]
    if not isinstance(claims, list) or not claims or any(not isinstance(c, str) or not c.strip() for c in claims):
        raise ValueError("Expected nonempty list of strings")
    return list(dict.fromkeys(c.strip() for c in claims))


def quote_span(text, claim):
    from rt_baselines.text import find_span
    exact=find_span(text,claim)
    if exact is not None:return exact
    # The collected sheet has replacement characters for punctuation. Match only
    # punctuation variants, then return the ORIGINAL span, never Qwen's repair.
    classes={"'":"['\u2018\u2019\ufffd]",'"':'["\u201c\u201d\ufffd]',
             '-':'[-\u2013\u2014\ufffd]'}
    patterns=[]
    def punctuation(char): return unicodedata.category(char).startswith('P') or unicodedata.category(char)=='Sc'
    for index,char in enumerate(claim):
        if char.isspace():
            adjacent_punctuation=(index>0 and punctuation(claim[index-1])) or (index+1<len(claim) and punctuation(claim[index+1]))
            patterns.append(r'\s*' if adjacent_punctuation else r'\s+');continue
        canonical={ '\u2018':"'",'\u2019':"'",'\u201c':'"','\u201d':'"','\u2013':'-','\u2014':'-'}.get(char,char)
        numeric_punctuation=index>0 and index+1<len(claim) and claim[index-1].isdigit() and claim[index+1].isdigit()
        if not numeric_punctuation and canonical in classes:patterns.append(r'\s*'+classes[canonical]+r'\s*')
        elif punctuation(char): patterns.append(r'\s*'+re.escape(char)+r'\s*')
        else:patterns.append(re.escape(char))
    match=re.search(''.join(patterns),text,re.I)
    return (match.start(),match.end()) if match else None


def ground_claim(text, claim):
    # Extractive quotes prevent invented subjects; context-dependent clauses keep their source trace.
    from rt_baselines.text import find_span
    exact = quote_span(text, claim)
    if exact is None:
        exact = quote_span(text, claim.rstrip(".;:,"))
    if exact is None:
        # British/US terminal-punctuation placement around closing quotation marks.
        moved=re.sub(r'(["\u201d\u2019])([.!?])$',r'\2\1',claim)
        if moved==claim:moved=re.sub(r'([.!?])(["\u201d\u2019])$',r'\2\1',claim)
        if moved!=claim:exact=quote_span(text,moved)
    if exact is None:
        # Permit only copying an existing grammatical/modal prefix within the same sentence.
        # Example: 'it may issue a fine' from 'it may declare ..., issue a fine'.
        from rt_baselines.text import split_sentences
        words=claim.split()
        for count in range(1,min(5,len(words)-2)):
            prefix=" ".join(words[:count]); body=" ".join(words[count:]).rstrip(".;:,")
            if not set(re.findall(r"\w+",prefix.lower())) <= {"it","they","may","might","could","would","will","can","must","should"}:
                continue
            body_span=find_span(text,body)
            if body_span is None:continue
            for sentence in split_sentences(text):
                sentence_span=find_span(text,sentence)
                if sentence_span and sentence_span[0]<=body_span[0] and sentence_span[1]>=body_span[1]:
                    prefix_span=find_span(text[sentence_span[0]:body_span[0]],prefix)
                    if prefix_span:
                        start,end=body_span
                        return {"start":start,"end":end,"text":text[start:end],"claim_text":claim,
                                "copied_prefix":prefix,"prefix_source_start":sentence_span[0]+prefix_span[0],
                                "prefix_source_end":sentence_span[0]+prefix_span[1],"context":sentence}
        raise ValueError("Claim is not source grounded; invented categories or qualifiers are forbidden")
    start, end = exact
    return {"start": start, "end": end, "text": text[start:end]}


def normalize_claims(text,raw_claims,key):
    # Split explicit coordinated factual clauses and join isolated list items back to their governing claim.
    cue=re.compile(r",\s*(?=(?:marking|continuing|extending|outpacing|exceeding|beating|adding|with only|with \d|down from|compared|chiefly|largely|mostly)\b)|\s+and\s+(?=(?:marking|continuing|extending|outpacing|exceeding|beating)\b)",re.I)
    pieces=[]
    for claim in raw_claims:
        pieces.extend(part.strip(" ,") for part in cue.split(claim) if part.strip(" ,"))
    grounded=[]
    for claim in pieces:
        try: evidence=ground_claim(text,claim)
        except ValueError as error:
            raise ValueError(f'Non-source quote: {claim!r}. Copy the original words exactly, including typos and web-link markers; do not silently tidy the source.') from error
        tokens=re.findall(r"\w+",claim.lower())
        list_fragment=(len(tokens)<4 or re.match(r"^(?:such as|including)\b",claim,re.I)) and not re.search(r"\d",claim)
        if list_fragment and grounded and not evidence.get("copied_prefix"):
            previous=grounded[-1]
            if previous["end"]<=evidence["start"] and not re.search(r"[.!?]\s",text[previous["end"]:evidence["start"]]):
                previous["end"]=evidence["end"]
                previous["text"]=text[previous["start"]:previous["end"]]
                previous.pop("claim_text",None)
                continue
        grounded.append(evidence)
    result=[];seen=set()
    from rt_baselines.text import split_sentences, find_span
    # Hard-wrapped spreadsheet prose still has grammatical sentences across lines.
    sentences = [(sentence, find_span(text,sentence)) for sentence in split_sentences(re.sub(r'\s+',' ',text))]
    for evidence in grounded:
        claim=evidence.get("claim_text",evidence["text"])
        # Retain the common condition/modal when a model splits its consequences.
        # This explicitly groups qualified clauses; it does not rescue ungrounded output.
        for sentence, span in sentences:
            if not span or not (span[0] <= evidence['start'] and span[1] >= evidence['end']): continue
            conditional = re.search(r'\b(?:if|unless)\b|^\s*(?:Should|In case)\b',sentence,re.I)
            shared_modal = re.search(r'\b(?:may|might|could|would)\b',sentence) and re.match(r'^(?:and |or |leading |resulting |impose |require |issue )',claim,re.I)
            if conditional or shared_modal:
                evidence={'start':span[0],'end':span[1],'text':text[span[0]:span[1]],'grouped_to_preserve_qualification':True}
                claim=evidence['text']
            break
        if claim in seen:continue
        seen.add(claim)
        result.append({"claim_id":key[:16]+f":c{len(result)+1}","text":claim,"evidence":evidence})
    result=[c for c in result if not any(other is not c and other['evidence'].get('grouped_to_preserve_qualification')
        and other['evidence']['start']<=c['evidence']['start'] and other['evidence']['end']>=c['evidence']['end'] for other in result)]
    for index, claim in enumerate(result): claim['claim_id']=key[:16]+f':c{index+1}'
    return result


def validate_extraction(text, raw_claims, key):
    if any(re.match(r'^\s*["\u201c]?(?:Retell the following|Keep it to|Output only|Message:)',c,re.I) for c in raw_claims):
        raise ValueError('An instruction wrapper was extracted as a factual claim; exclude instructions and extract only the factual message')
    claims = normalize_claims(text, raw_claims, key)
    # A source-only completeness check, applied identically to every split.
    # Standalone quantities, not fragments of IDs/ordinals such as Q2 or 19th.
    quantity_pattern = r"(?<!\w)\d+(?:[,.]\d+)*(?!\w)"
    quantities = set(re.findall(quantity_pattern, text))
    retained = set(re.findall(quantity_pattern, " ".join(c["text"] for c in claims)))
    missing = quantities - retained
    if missing:
        raise ValueError("Source quantities missing from claims: " + ", ".join(sorted(missing)))
    return claims


REPAIR_POLICY = "Your previous extraction failed a source-only check: {error}. Try again. Copy contiguous source quotes only. Preserve every quantity and its scope, and retain conditions/uncertainty. Return the complete claims list, not just a correction."


def required_guardrails(claims, selected):
    """Task rules supplement the frozen selector; no retelling or drift answer enters."""
    reasons={c['claim_id']:[] for c in claims}
    for index,c in enumerate(claims):
        if c['claim_id'] in selected: reasons[c['claim_id']].append('selector: main finding')
        if index==0: reasons[c['claim_id']].append('rule: primary finding/context')
        if re.search(r'\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion)\b',c['text'],re.I):
            reasons[c['claim_id']].append('rule: quantitative finding and scope')
        if re.search(r'\b(?:may|might|could|would|if|unless|potential|possible|uncertain|expected)\b',c['text']):
            reasons[c['claim_id']].append('rule: condition/uncertainty')
    return {key:why for key,why in reasons.items() if why}


def checked_generation(model, tokenizer, message, raw, prompt, max_new_tokens, raw_path):
    """Bounded source-only retries; never use drift labels or substitute sentences."""
    import torch
    for attempt in range(3):
        raw_path.with_suffix(f".attempt-{attempt}.txt").write_text(raw, encoding="utf-8")
        try:
            claims = parse_claims(raw)
            return claims, validate_extraction(message["text"], claims, message["text_id"]), attempt
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            if attempt == 2:
                raise
            content = prompt.replace("{text}", message["text"]) + "\n\n" + REPAIR_POLICY.format(error=str(error))
            encoded = tokenizer.apply_chat_template([{"role":"system","content":"You extract faithful factual claims. Output JSON only."},
                {"role":"user","content":content}], add_generation_prompt=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                output = model.generate(encoded, attention_mask=torch.ones_like(encoded), max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            raw = tokenizer.decode(output[0, encoded.shape[1]:], skip_special_tokens=True)
            raw_path.write_text(raw, encoding="utf-8")


def select_required(model,tokenizer,folder,messages,stage):
    import torch
    roots=[m for m in messages.values() if any(a.endswith(":root") for a in m["aliases"]) and (stage=="all" or PILOT & set(m["seed_ids"]))]
    extractions={r["text_id"]:r for r in read_jsonl(folder/"messages.jsonl")}
    path=folder/"required_claims.jsonl"
    done={r["text_id"]:r for r in read_jsonl(path)} if path.exists() else {}
    prompt_path=ROOT/"prompts/required_claims_v2.txt"
    prompt=prompt_path.read_text(encoding="utf-8")
    for root in roots:
        if root["text_id"] in done:
            if done[root["text_id"]]["policy_sha256"]!=fingerprint(prompt_path):raise ValueError("Required-claim policy changed")
            continue
        claims=extractions[root["text_id"]]["claims"]
        short_ids={f'c{i+1}':c['claim_id'] for i,c in enumerate(claims)}
        content=prompt.replace("{claims}",json.dumps([{'claim_id':f'c{i+1}','text':c['text']} for i,c in enumerate(claims)],ensure_ascii=False))
        for attempt in range(3):
            encoded=tokenizer.apply_chat_template([{"role":"user","content":content}],add_generation_prompt=True,return_tensors="pt").to("cuda")
            with torch.inference_mode():output=model.generate(encoded,attention_mask=torch.ones_like(encoded),max_new_tokens=512,do_sample=False,pad_token_id=tokenizer.pad_token_id)
            raw=tokenizer.decode(output[0,encoded.shape[1]:],skip_special_tokens=True)
            audit=ROOT/'runs/claim_extraction/required_raw'/f'{root["text_id"]}.attempt-{attempt}.txt'
            audit.parent.mkdir(parents=True,exist_ok=True);audit.write_text(raw,encoding='utf-8')
            try:
                selected=parse_claims(raw.replace('"required_claim_ids"', '"claims"', 1))
                if not set(selected)<=short_ids.keys(): raise ValueError('Invalid required-claim IDs')
                ids=[short_ids[k] for k in selected];break
            except (ValueError,KeyError,json.JSONDecodeError):
                if attempt==2: raise
                content += '\nUse only these exact IDs: '+', '.join(short_ids)+'. Return a nonempty list of their IDs.'
        reasons=required_guardrails(claims,ids)
        record={"text_id":root["text_id"],"seed_ids":root["seed_ids"],"required_claim_ids":list(reasons),"selection_reasons":reasons,
                "policy_sha256":fingerprint(prompt_path),"selected_from":"original only; no retelling or label input"}
        with path.open("a",encoding="utf-8") as stream:stream.write(json.dumps(record)+"\n")
        print("REQUIRED",root["seed_ids"],len(reasons),flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "all"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    args = parser.parse_args(argv)
    import torch
    import huggingface_hub.file_download as hub_files
    hub_files.are_symlinks_supported = lambda cache_dir=None: False
    from huggingface_hub import model_info
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    torch.set_num_threads(4)
    folder = ROOT / "data/claims"
    folder.mkdir(parents=True, exist_ok=True)
    messages, dataset = inventory()
    prompt_path = ROOT / "prompts/extract_claims_v5.txt"
    prompt = prompt_path.read_text(encoding="utf-8")
    manifest_path = folder / "extraction_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["prompt_sha256"] != fingerprint(prompt_path) or manifest["dataset_sha256"] != dataset["hops_sha256"]:
            raise ValueError("Extraction prompt/dataset changed: preserve this cache and use a new version.")
    else:
        manifest = {"model": MODEL, "revision": model_info(MODEL).sha, "prompt_sha256": fingerprint(prompt_path),
                    "dataset_sha256": dataset["hops_sha256"], "quantization": "NF4 4-bit; frozen",
                    "generation": {"do_sample": False, "max_new_tokens": args.max_new_tokens}, "pilot_seed_ids": sorted(PILOT)}
        write_json(manifest_path, manifest)
    if args.stage == "all":
        approval = json.loads((folder / "pilot_check.json").read_text())
        if not approval.get("passed") or approval["prompt_sha256"] != manifest["prompt_sha256"]:
            raise ValueError("Pilot must pass for this exact prompt before full extraction.")
        if approval.get("extractor_sha256") != fingerprint(Path(__file__)):
            raise ValueError("Extractor code changed after the pilot; repeat the pilot check")
    wanted = [m for m in messages.values() if args.stage == "all" or PILOT & set(m["seed_ids"])]
    cache_path = folder / "messages.jsonl"
    cached = {r["text_id"]: r for r in read_jsonl(cache_path)} if cache_path.exists() else {}
    if cached:
        invalid=[]
        for key, record in cached.items():
            original=record.setdefault("raw_claims",[c["text"] for c in record["claims"]])
            try: record["claims"]=validate_extraction(record["text"],original,record["text_id"])
            except ValueError:
                if args.stage=='all':raise ValueError('Cached extraction failed frozen validation; repeat the learning pilot')
                invalid.append(key)
                archived=ROOT/'runs/claim_extraction/rejected_pilot_cache'/f'{key}.json'
                write_json(archived,record)
        for key in invalid: del cached[key]
        cache_path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in cached.values()),encoding="utf-8")
    todo = [m for m in wanted if m["text_id"] not in cached]
    write_json(folder / "message_inventory.json", list(messages.values()))
    required_path=folder/"required_claims.jsonl"
    selected={r["text_id"] for r in read_jsonl(required_path)} if required_path.exists() else set()
    needed_roots={m["text_id"] for m in wanted if any(a.endswith(":root") for a in m["aliases"])}
    if not todo and needed_roots <= selected:
        print(f"All {len(wanted)} messages already extracted", flush=True)
        return
    local = ROOT / "runs/model_assets/qwen3-4b-instruct-2507"
    location = str(local) if all((local/f"model-{i:05d}-of-00003.safetensors").exists() for i in range(1,4)) else MODEL
    tokenizer = AutoTokenizer.from_pretrained(location, revision=manifest["revision"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(location, revision=manifest["revision"], device_map={"":0},
             quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                    bnb_4bit_compute_dtype=torch.float16), dtype=torch.float16,
             low_cpu_mem_usage=True).eval()
    started = time.time()
    for offset in range(0, len(todo), args.batch_size):
        batch = todo[offset:offset+args.batch_size]
        texts = [tokenizer.apply_chat_template([{"role":"system", "content":"You extract faithful atomic factual claims. Output JSON only."},
                 {"role":"user", "content":prompt.replace("{text}", m["text"])}], tokenize=False, add_generation_prompt=True) for m in batch]
        encoded = tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                                       pad_token_id=tokenizer.pad_token_id)
        outputs = tokenizer.batch_decode(generated[:, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
        for message, raw in zip(batch, outputs):
            raw_path = ROOT / "runs/claim_extraction/raw" / (message["text_id"] + ".txt")
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(raw, encoding="utf-8")
            try:
                claims, grounded, retries = checked_generation(model,tokenizer,message,raw,prompt,args.max_new_tokens,raw_path)
                record = {**message, "generation_batch_size":len(batch),"raw_claims":claims,
                          "source_only_retries":retries,"claims":grounded}
            except (ValueError, KeyError, json.JSONDecodeError) as error:
                write_json(folder / "last_failure.json", {"text_id": message["text_id"], "aliases": message["aliases"], "error": str(error)})
                raise RuntimeError(f"Extraction failed for {message['aliases']}; inspect saved raw output, no sentence fallback used") from error
            with cache_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False)+"\n")
        print(f"EXTRACT {args.stage}: {offset+len(batch)}/{len(todo)} new messages; {time.time()-started:.1f}s", flush=True)
    select_required(model,tokenizer,folder,messages,args.stage)


if __name__ == "__main__":
    main()
