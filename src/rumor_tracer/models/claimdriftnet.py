"""Claim-level DeBERTa, two decision heads, trained through message-level max pooling."""
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rumor_tracer.align.claims import CORE_LABELS


def claim_inputs(claim, context):
    refs = ("parent", "root") if context == "both" else (context,)
    reference = "\n".join(ref.upper()+": "+" | ".join(c["text"] for c in claim[ref+"_candidates"])+" [NO SUPPORT IS ALSO POSSIBLE]" for ref in refs)
    features = sum([claim[ref+"_features"] if ref in refs else [0.] * 4 for ref in ("parent", "root")], [])
    return claim["text"], reference, features


class ClaimDriftNet(nn.Module):
    def __init__(self, encoder, with_features=False):
        super().__init__()
        self.encoder = encoder
        self.with_features = with_features
        size = encoder.config.hidden_size + (8 if with_features else 0)
        self.dropout = nn.Dropout(.1)
        self.local_head = nn.Linear(size, 2)
        self.original_head = nn.Linear(size, 2)

    def forward(self, encoded, features):
        hidden = self.encoder(**encoded).last_hidden_state[:, 0]
        if self.with_features:
            hidden = torch.cat([hidden, features.to(hidden.dtype)], dim=-1)
        hidden = self.dropout(hidden)
        return torch.cat([self.local_head(hidden), self.original_head(hidden)], dim=-1)


def encode_bags(tokenizer, rows, context, max_length):
    bags, truncated = [], 0
    for row in rows:
        values = [claim_inputs(c, context) for c in row["claims"]]
        if not values:
            raise ValueError("Empty claim bag is not permitted")
        first, second, features = zip(*values)
        full = tokenizer(list(first), list(second), truncation=False)
        truncated += sum(len(ids) > max_length for ids in full["input_ids"])
        encoded = tokenizer(list(first), list(second), truncation=True, max_length=max_length)
        bags.append((encoded, np.array(features, dtype=np.float32)))
    return bags, truncated


def bag_logits(model, tokenizer, bag, device, chunk_size=4):
    encoded, features = bag
    outputs = []
    for start in range(0, len(features), chunk_size):
        batch = tokenizer.pad([{k:v[i] for k,v in encoded.items()} for i in range(start, min(len(features),start+chunk_size))],
                              padding=True, return_tensors="pt").to(device)
        outputs.append(model(batch, torch.tensor(features[start:start+chunk_size],device=device)))
    claims = torch.cat(outputs)
    return claims.amax(dim=0), claims


def predict_model(model, tokenizer, rows, context, config):
    bags, truncated = encode_bags(tokenizer, rows, context, config["max_length"])
    model.eval()
    device = next(model.parameters()).device
    logits, explanations = [], []
    with torch.inference_mode():
        for row, bag in zip(rows, bags):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type=="cuda"):
                message, claims = bag_logits(model, tokenizer, bag, device, config["claim_chunk_size"])
            logits.append(message.float().cpu())
            explanations.append({"row_id":row["row_id"],"claim_ids":[c["claim_id"] for c in row["claims"]],
                                 "scores": torch.sigmoid(claims.float()).cpu().tolist()})
    logits = torch.stack(logits)
    y = torch.tensor([[r["labels"][k] for k in CORE_LABELS] for r in rows],dtype=torch.float32)
    return torch.sigmoid(logits).numpy(), nn.functional.binary_cross_entropy_with_logits(logits,y).item(), explanations, truncated


def train(train_rows,dev_rows,context,seed,config,out,with_features=False):
    from transformers import AutoModel,AutoTokenizer
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer=AutoTokenizer.from_pretrained(config["encoder"],revision=config["encoder_revision"])
    encoder=AutoModel.from_pretrained(config["encoder"],revision=config["encoder_revision"],low_cpu_mem_usage=True).float()
    encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model=ClaimDriftNet(encoder,with_features).to(device)
    bags,truncated=encode_bags(tokenizer,train_rows,context,config["max_length"])
    y=torch.tensor([[r["labels"][k] for k in CORE_LABELS] for r in train_rows],dtype=torch.float32,device=device)
    positives=y.sum(0); weights=((len(y)-positives)/positives.clamp(min=1)).clamp(min=1,max=20)
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(config["lr"]),weight_decay=.01,foreach=False)
    accumulate=config["effective_batch_size"]
    total=math.ceil(len(train_rows)/accumulate)*config["epochs"]; warmup=max(1,int(total*.1))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:(s+1)/warmup if s<warmup else max(0.,(total-s)/max(1,total-warmup)))
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    best=float("inf"); history=[]; rng=np.random.default_rng(seed); started=time.time()
    probe=dict(model.encoder.named_parameters())["encoder.layer.0.attention.self.query_proj.weight"].detach().cpu().clone()
    tokenizer.save_pretrained(out/"checkpoint")
    for epoch in range(config["epochs"]):
        model.train(); optimizer.zero_grad(set_to_none=True); loss_sum=0.
        for step,index in enumerate(rng.permutation(len(train_rows))):
            divisor=min(accumulate,len(train_rows)-(step//accumulate)*accumulate)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
                logits,_=bag_logits(model,tokenizer,bags[index],device,config["claim_chunk_size"])
                loss=nn.functional.binary_cross_entropy_with_logits(logits.float(),y[index],pos_weight=weights)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite claim training loss")
            loss_sum+=loss.item(); scaler.scale(loss/divisor).backward()
            if (step+1)%accumulate==0 or step+1==len(train_rows):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            if (step+1)%25==0:
                print(f"CLAIM TRAIN {context} features={with_features} seed={seed} epoch={epoch+1} {step+1}/{len(train_rows)}",flush=True)
        scores,dev_loss,explanations,dev_truncated=predict_model(model,tokenizer,dev_rows,context,config)
        changed=float((dict(model.encoder.named_parameters())["encoder.layer.0.attention.self.query_proj.weight"].detach().cpu()-probe).abs().max())
        if changed<=0 or not np.isfinite(changed):
            raise RuntimeError('Encoder weights did not update; refusing to describe this as fine-tuning')
        record={"epoch":epoch+1,"train_weighted_bce":loss_sum/len(train_rows),"dev_bce":dev_loss,
                "encoder_weight_max_change":changed,"elapsed_seconds":time.time()-started,
                "truncated_train_claim_inputs":truncated,"truncated_dev_claim_inputs":dev_truncated}
        if dev_loss<best:
            best=dev_loss; model.encoder.save_pretrained(out/"checkpoint",safe_serialization=True)
            from safetensors.torch import save_file
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items() if not k.startswith("encoder.")},out/"checkpoint/heads.safetensors")
            (out/"checkpoint/claim_config.json").write_text(json.dumps({"with_features":with_features,"labels":CORE_LABELS,"context":context},indent=2))
            np.save(out/"best_dev_scores.npy",scores); record["selected"]=True
        history.append(record); (out/"training_log.json").write_text(json.dumps(history,indent=2))
        print(f"CLAIM EPOCH {context}/{seed} {epoch+1}: dev loss={dev_loss:.4f}",flush=True)
    del model,encoder,optimizer,scheduler,scaler,y; gc.collect(); torch.cuda.empty_cache()
    return np.load(out/"best_dev_scores.npy")


def predict(checkpoint,rows,context,config):
    from transformers import AutoModel,AutoTokenizer
    from safetensors.torch import load_file
    checkpoint=Path(checkpoint)
    metadata=json.loads((checkpoint/"claim_config.json").read_text())
    tokenizer=AutoTokenizer.from_pretrained(checkpoint)
    encoder=AutoModel.from_pretrained(checkpoint,low_cpu_mem_usage=True).float()
    model=ClaimDriftNet(encoder,metadata["with_features"])
    result=model.load_state_dict(load_file(checkpoint/"heads.safetensors"),strict=False)
    if result.unexpected_keys or any(not k.startswith("encoder.") for k in result.missing_keys):
        raise RuntimeError("Checkpoint heads do not match the architecture")
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    scores,_,explanations,truncated=predict_model(model,tokenizer,rows,context,config)
    del model,encoder;gc.collect();torch.cuda.empty_cache()
    return scores,explanations,truncated
