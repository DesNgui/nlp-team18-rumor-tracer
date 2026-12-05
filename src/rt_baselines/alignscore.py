"""Baseline: AlignScore (Zha et al., ACL 2023), inference only, on a modern PyTorch / transformers stack.

The official package pins torch<2, pytorch-lightning<2 and transformers<5, so it cannot be installed on current
Colab. This module re-implements just the scoring path:
- model code adapted from AlignScore (https://github.com/yuh-zha/AlignScore, MIT, (c) 2023 yuh-zha);
- via the Lightning-free PyTorch port in lm-polygraph
  (src/lm_polygraph/generation_metrics/alignscore_utils.py, https://github.com/IINemo/lm-polygraph, MIT, (c) 2023 MBZUAI).
Training code, spaCy and the auto pip-install are left out.

What it does:
1. The model is RoBERTa with a 3-way head. The class order was checked in AlignScore's own training code:
   0 = aligned (SUPPORTS / entailment), 1 = not stated (NOT ENOUGH INFO / neutral), 2 = contradicted (REFUTES).
2. The official AlignScore score ("nli_sp" mode) is P(aligned). The context is split into chunks of about 350
   words, the score is the max over chunks, then the mean over the claim's sentences. Our references are 80-120
   words, so they are always one chunk.
3. Mapping to our labels, the same way as the NLI baseline:
   - contradiction = P(contradicted);
   - unsupported_addition = P(not stated);
   - omitted (per reference claim) = 1 - P(aligned), with premise = the child message.
   - The official score P(aligned) is also kept, as "support", in every claim entry.

Checkpoints (yzha/AlignScore on Hugging Face, MIT): base = roberta-base (1.97 GB file); large = roberta-large
(4.9 GB file; the paper's main model). The files are big because they also hold training state.
"""
from __future__ import annotations

import numpy as np

from .base import Baseline, best_f1_threshold, claim_targets, omission_targets, reference_for_label, refs_in
from .schema import LABEL_KEY, LABELS, Item, make_record
from .text import split_sentences

CHECKPOINTS = {"base": ("roberta-base", "AlignScore-base.ckpt"), "large": ("roberta-large", "AlignScore-large.ckpt")}
REPO = "yzha/AlignScore"
CHUNK_WORDS = 350          # AlignScore splits long contexts into ~350-word chunks
HEADS = ("base_model.", "bin_layer.", "tri_layer.", "reg_layer.")


def _build(size: str, device: str):
    """RoBERTa + AlignScore heads with the checkpoint weights. Refuses to run if any needed weight is missing."""
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer, RobertaModel

    base_name, filename = CHECKPOINTS[size]

    class AlignModel(nn.Module):           # same layer names as AlignScore's BERTAlignModel
        def __init__(self, config):
            super().__init__()
            self.base_model = RobertaModel(config)          # weights come from the checkpoint below
            self.bin_layer = nn.Linear(config.hidden_size, 2)
            self.tri_layer = nn.Linear(config.hidden_size, 3)
            self.reg_layer = nn.Linear(config.hidden_size, 1)

        def forward(self, input_ids, attention_mask):
            pooled = self.base_model(input_ids=input_ids, attention_mask=attention_mask).pooler_output
            return self.tri_layer(pooled)                   # dropout is off at inference, as in eval mode

    config = AutoConfig.from_pretrained(base_name)
    model = AlignModel(config)
    path = hf_hub_download(REPO, filename)                  # cached; resumable
    ckpt = None
    # Safe loader first. The file is a PyTorch Lightning checkpoint that may also store non-tensor training state,
    # which the safe loader rejects; it comes from the paper authors' own repository (yzha/AlignScore, MIT).
    # mmap reads tensors from disk instead of copying the whole file into memory.
    for weights_only, mmap in ((True, True), (False, True), (False, False)):
        try:
            ckpt = torch.load(path, map_location="cpu", mmap=mmap, weights_only=weights_only)
            break
        except Exception as e:                              # noqa: BLE001 - try the next, less strict option
            last = e
            if weights_only:
                print(f"  AlignScore: safe loading of {filename} refused ({type(e).__name__}); "
                      f"loading it with full unpickling (official checkpoint from {REPO})")
    if ckpt is None:
        raise RuntimeError(f"could not load {path}: {last}")
    state = {k: v for k, v in ckpt["state_dict"].items() if k.startswith(HEADS)}
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        raise RuntimeError(f"AlignScore checkpoint is missing {len(result.missing_keys)} weights, e.g. "
                           f"{result.missing_keys[:3]}; refusing to score with random weights.")
    model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(base_name)
    return model, tok, sorted(set(result.unexpected_keys))


def _chunks(text: str) -> list[str]:
    """AlignScore's context chunking: group sentences so each chunk is about 350 words."""
    sents = split_sentences(text) or [""]
    n_chunk = len(text.split()) // CHUNK_WORDS + 1
    per = max(len(sents) // n_chunk, 1)
    return [" ".join(sents[i:i + per]) for i in range(0, len(sents), per)]


class AlignScoreBaseline(Baseline):
    name = "alignscore"
    version = "v1"
    needs_training = False

    def __init__(self, size: str = "large", device: str | None = None, batch_size: int = 16, max_length: int = 512):
        super().__init__()
        if size not in CHECKPOINTS:
            raise ValueError(f"size must be one of {list(CHECKPOINTS)}")
        self.size, self.device, self.batch_size, self.max_length = size, device, batch_size, max_length
        self._model = self._tok = None
        self._cache: dict = {}
        self.unexpected_keys: list[str] = []

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_model=None, _tok=None, _cache={})
        return state

    def describe(self) -> dict:
        return {"model": self.name, "version": self.version, "checkpoint": f"{REPO}/{CHECKPOINTS[self.size][1]}",
                "backbone": CHECKPOINTS[self.size][0], "mode": "nli_sp (3-way head)"}

    def _load(self):
        if self._model is None:
            import torch
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model, self._tok, self.unexpected_keys = _build(self.size, self.device)

    def _pair_probs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """3-way probabilities [aligned, not stated, contradicted] for (premise chunk, hypothesis sentence) pairs."""
        import torch
        self._load()
        todo = [p for p in dict.fromkeys(pairs) if p not in self._cache]
        for s in range(0, len(todo), self.batch_size):
            batch = todo[s:s + self.batch_size]
            enc = self._tok([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                            max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self._model(enc["input_ids"], enc["attention_mask"]).float()
            self._cache.update(zip(batch, torch.softmax(logits, dim=-1).cpu().numpy()))
        return np.stack([self._cache[p] for p in pairs]) if pairs else np.zeros((0, 3))

    def probs(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        """Per (premise, hypothesis): AlignScore-style aggregation of the 3-way vector.
        For each hypothesis sentence, take the chunk with the highest P(aligned); then average over the hypothesis's
        sentences. Column 0 is then exactly the official AlignScore (nli_sp) score."""
        out = []
        for prem, hyp in zip(premises, hypotheses):
            chunks, sents = _chunks(prem), split_sentences(hyp) or [hyp]
            P = self._pair_probs([(c, s) for c in chunks for s in sents]).reshape(len(chunks), len(sents), 3)
            best = P[P[:, :, 0].argmax(axis=0), np.arange(len(sents))]      # (sentences, 3)
            out.append(best.mean(axis=0))
        return np.array(out).reshape(-1, 3)

    def _claims(self, it: Item, context: str) -> list[dict]:
        per_ref = {}
        for ref in {reference_for_label(l, context) for l in LABELS}:
            per_ref[ref] = self.probs([it.reference_text(ref)] * len(it.child_claims), [c.text for c in it.child_claims])
        claims = []
        for j, c in enumerate(it.child_claims):
            entry = {"claim_id": c.claim_id, "child_claim": c.text, "parent": {}, "root": {}}
            for label in LABELS:
                ref, kind = LABEL_KEY[label]
                p = per_ref[reference_for_label(label, context)][j]
                entry[ref][kind] = round(float(p[2] if kind == "contradiction" else p[1]), 4)
                entry[ref]["support"] = round(float(p[0]), 4)          # the official AlignScore score
            claims.append(entry)
        return claims

    def _omissions(self, it: Item, context: str) -> list[dict]:
        out = []
        for ref in refs_in(context):
            refs = it.reference_claims(ref)
            p = self.probs([it.child_text] * len(refs), [r.text for r in refs])
            out += [{"reference_type": ref, "reference_claim_id": rc.claim_id, "reference_claim": rc.text,
                     "omitted": round(float(1 - pr[0]), 4)} for rc, pr in zip(refs, p)]
        return out

    def fit(self, items, claim_gold, omission_gold=None):
        """No training. With gold labels, tunes one decision threshold per label (use dev data, not test)."""
        rows, Y = claim_targets(items, claim_gold)
        if rows:
            per_item = {i: self._claims(items[i], "both") for i in {i for i, _ in rows}}
            for k, label in enumerate(LABELS):
                ref, kind = LABEL_KEY[label]
                self.thresholds[label] = best_f1_threshold([per_item[i][j][ref][kind] for i, j in rows], Y[:, k])
        if omission_gold:
            scores, ys = [], []
            for i, ref, j, g in omission_targets(items, omission_gold):
                it = items[i]
                scores.append(float(1 - self.probs([it.child_text], [it.reference_claims(ref)[j].text])[0][0]))
                ys.append(g)
            self.thresholds["omitted"] = best_f1_threshold(scores, ys)
        return self

    def predict(self, items, context):
        out = []
        for it in items:
            th = {label: self.thresholds.get(label, 0.5) for label in LABELS}
            th["omitted"] = self.thresholds.get("omitted", 0.5)
            out.append(make_record(it, self.name, self.version, context, self._claims(it, context),
                                   self._omissions(it, context), th))
        return out
