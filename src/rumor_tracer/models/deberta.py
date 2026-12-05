"""Fine-tune DeBERTa on six whole-message flags; never manufacture sentence labels."""
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from rumor_tracer.eval.fixed_split import LABELS, targets
from rumor_tracer.models.message_baselines import input_pair


def tokenize_rows(tokenizer, rows, context, max_length):
    pairs = [input_pair(r, context) for r in rows]
    return tokenizer([a for a, _ in pairs], [b for _, b in pairs], max_length=max_length,
                     truncation=True, padding=False)


def batches(torch, tokenizer, encoded, order, batch_size, device):
    for start in range(0, len(order), batch_size):
        indexes = order[start:start + batch_size]
        batch = tokenizer.pad([{key: values[i] for key, values in encoded.items()} for i in indexes],
                              padding=True, return_tensors="pt")
        yield indexes, {k: v.to(device) for k, v in batch.items()}


def predict_with_model(model, tokenizer, rows, context, config):
    import torch
    encoded = tokenize_rows(tokenizer, rows, context, config["max_length"])
    logits = []
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        for _, batch in batches(torch, tokenizer, encoded, list(range(len(rows))), config["batch_size"], device):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                values = model(**batch).logits.float()
            logits.append(values.cpu())
    all_logits = torch.cat(logits)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(all_logits, torch.tensor(targets(rows))).item()
    return torch.sigmoid(all_logits).numpy(), loss


def train(train_rows, dev_rows, context, seed, config, out):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(config["checkpoint"])
    model = AutoModelForSequenceClassification.from_pretrained(
        config["checkpoint"], num_labels=6, problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
        ignore_mismatched_sizes=True, low_cpu_mem_usage=True).float().to(device)
    if config.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    encoded = tokenize_rows(tokenizer, train_rows, context, config["max_length"])
    y = torch.tensor(targets(train_rows), device=device)
    positives = y.sum(dim=0)
    weights = ((len(y) - positives) / positives.clamp(min=1)).clamp(min=1, max=20)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=.01, foreach=False)
    accumulation = int(config.get("both_gradient_accumulation", config["gradient_accumulation"]) if context == "both" else config["gradient_accumulation"])
    batch_size = int(config.get("both_batch_size", config["batch_size"]) if context == "both" else config["batch_size"])
    batches_per_epoch = math.ceil(len(train_rows) / batch_size)
    total_updates = math.ceil(batches_per_epoch / accumulation) * int(config["epochs"])
    warmup = max(1, int(total_updates * .1))
    def schedule(step):
        return (step + 1) / warmup if step < warmup else max(0., (total_updates - step) / max(1, total_updates - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_loss, history = float("inf"), []
    rng = np.random.default_rng(seed)
    started = time.time()
    initial = {name: p.detach().cpu().clone() for name, p in model.named_parameters()
               if name in ("deberta.encoder.layer.0.attention.self.query_proj.weight", "classifier.weight")}
    tokenizer.save_pretrained(out / "checkpoint")
    for epoch in range(int(config["epochs"])):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.
        order = rng.permutation(len(train_rows)).tolist()
        for step, (indexes, batch) in enumerate(batches(torch, tokenizer, encoded, order, batch_size, device)):
            group_size = min(accumulation, batches_per_epoch - (step // accumulation) * accumulation)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits.float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[indexes], pos_weight=weights)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss; no final-test evaluation performed.")
            total_loss += loss.item() * len(indexes)
            scaler.scale(loss / group_size).backward()
            if (step + 1) % accumulation == 0 or step + 1 == batches_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 25 == 0:
                print(f"deberta_ft {context} seed={seed} epoch={epoch+1}: batch {step+1}/{batches_per_epoch}", flush=True)
        dev_scores, dev_loss = predict_with_model(model, tokenizer, dev_rows, context, config)
        changes = {name: float((p.detach().cpu() - initial[name]).abs().max())
                   for name, p in model.named_parameters() if name in initial}
        row = {"epoch": epoch + 1, "train_weighted_bce": total_loss / len(train_rows),
               "micro_batch_size": batch_size, "gradient_accumulation": accumulation, "max_length": config["max_length"],
               "dev_bce": dev_loss, "elapsed_seconds": time.time() - started,
               "weight_max_changes": changes}
        history.append(row)
        if dev_loss < best_loss:
            best_loss = dev_loss
            model.save_pretrained(out / "checkpoint", safe_serialization=True)
            np.save(out / "best_dev_scores.npy", dev_scores)
            row["selected"] = True
        (out / "training_log.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(f"deberta_ft {context} seed={seed}: epoch {epoch+1}, train BCE={row['train_weighted_bce']:.4f}, dev BCE={dev_loss:.4f}, saved={row.get('selected', False)}", flush=True)
    del optimizer, scheduler, scaler, model, y
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.load(out / "best_dev_scores.npy")


def predict(checkpoint, rows, context, config):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, low_cpu_mem_usage=True)
    model = model.float().to("cuda" if torch.cuda.is_available() else "cpu")
    result, _ = predict_with_model(model, tokenizer, rows, context, config)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
