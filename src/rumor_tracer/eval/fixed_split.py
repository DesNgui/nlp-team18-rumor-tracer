"""Fixed-split validation, dev-only thresholds and message-level evaluation."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from rt_baselines.chainlog import MSG_LABELS

LABELS = tuple(MSG_LABELS)
FOUR_FLAGS = (1, 2, 4, 5)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fixed_data(root):
    root = Path(root)
    folder = root / "data/splits"
    manifest = json.loads((folder / "split_manifest.json").read_text(encoding="utf-8"))
    for filename, key in (("hops.jsonl", "hops_sha256"), ("sources.csv", "source_sha256")):
        if fingerprint(root / "data/sheet" / filename) != manifest[key]:
            raise ValueError("Working dataset changed after the split was frozen; reconcile the split first.")
    members = json.loads((folder / "family_splits.json").read_text(encoding="utf-8"))
    canonical = {r["row_id"]: r for r in read_jsonl(root / "data/sheet/hops.jsonl")}
    result, seen, passages = {}, set(), set()
    for name in ("train", "dev", "test"):
        rows = read_jsonl(folder / f"{name}.jsonl")
        ids = {r["seed_id"] for r in rows}
        if ids != set(members[name]) or passages & ids:
            raise ValueError("Passage membership is inconsistent or overlaps across sets.")
        passages |= ids
        for row in rows:
            if row["row_id"] in seen or row != canonical.get(row["row_id"]):
                raise ValueError("Split export differs from the frozen working data or repeats messages.")
            if any(type(row["labels"].get(k)) is not int or row["labels"][k] not in (0, 1) for k in LABELS):
                raise ValueError("Six binary message labels are required.")
            seen.add(row["row_id"])
        if len(rows) != manifest["counts"][name]["messages"]:
            raise ValueError("Unexpected split size.")
        result[name] = rows
    if seen != set(canonical):
        raise ValueError("Split does not cover the working dataset exactly once.")
    return result, manifest


def targets(rows):
    return np.array([[r["labels"][label] for label in LABELS] for r in rows], dtype=np.float32)


def fit_thresholds(dev_scores, dev_labels):
    """Only settings-set labels enter this function. No test labels or OOF refitting."""
    scores, y = np.asarray(dev_scores, float), np.asarray(dev_labels, int)
    out = []
    for k in range(len(LABELS)):
        supported = np.isfinite(scores[:, k])
        if not supported.all():
            if supported.any():
                raise ValueError("A flag must be consistently supported, or consistently missing.")
            out.append(None)
            continue
        s, truth = scores[:, k], y[:, k]
        if not truth.any():
            out.append(1.000001)  # deliberately flag nothing, selected on dev only
            continue
        if truth.all():
            out.append(0.0)
            continue
        candidates = np.unique(np.r_[0., 0.5, s, 1.000001])
        pred = s[:, None] >= candidates[None, :]
        tp = (pred & truth[:, None].astype(bool)).sum(axis=0)
        fp = (pred & ~truth[:, None].astype(bool)).sum(axis=0)
        fn = (~pred & truth[:, None].astype(bool)).sum(axis=0)
        f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
        tied = np.where(f1 == f1.max())[0]
        chosen = min(tied, key=lambda i: (abs(candidates[i] - .5), -candidates[i]))
        out.append(float(candidates[chosen]))
    return out


def decisions(scores, thresholds):
    scores = np.asarray(scores, float)
    return np.column_stack([np.zeros(len(scores), dtype=int) if t is None else
                            (scores[:, k] >= t).astype(int) for k, t in enumerate(thresholds)])


def evaluate(rows, scores, thresholds, bootstrap=2000, bootstrap_seed=18):
    scores = np.asarray(scores, float)
    y, pred = targets(rows).astype(int), decisions(scores, thresholds)
    supported = [k for k in range(len(LABELS)) if np.isfinite(scores[:, k]).all()]
    if any(np.isfinite(scores[:, k]).any() for k in set(range(6)) - set(supported)):
        raise ValueError("Inconsistent missing scores.")
    p, r, f, support = precision_recall_fscore_support(y, pred, average=None, zero_division=0)
    per_flag = {}
    for k, label in enumerate(LABELS):
        ok = k in supported
        per_flag[label] = {"supported": ok, "positive_labels": int(support[k]),
                           "predicted_positive": int(pred[:, k].sum()) if ok else None,
                           "precision": float(p[k]) if ok else None, "recall": float(r[k]) if ok else None,
                           "f1": float(f[k]) if ok else None,
                           "auroc": float(roc_auc_score(y[:, k], scores[:, k])) if ok and len(set(y[:, k])) == 2 else None}
    result = {"messages": len(rows), "passages": len({row["seed_id"] for row in rows}), "per_flag": per_flag,
              "supported_flags": [LABELS[k] for k in supported],
              "macro_f1_supported": float(f[supported].mean()) if supported else None,
              "macro_f1_six": float(f.mean()) if len(supported) == 6 else None,
              "macro_f1_common_four": float(f[list(FOUR_FLAGS)].mean()) if set(FOUR_FLAGS) <= set(supported) else None}
    for suffix, ks in (("supported", supported), ("common_four", FOUR_FLAGS)):
        auc = [per_flag[LABELS[k]]["auroc"] for k in ks if per_flag[LABELS[k]]["auroc"] is not None]
        complete = suffix != "common_four" or set(FOUR_FLAGS) <= set(supported)
        result[f"mean_auroc_{suffix}"] = float(np.mean(auc)) if auc and complete else None
        result[f"auroc_flags_{suffix}"] = [LABELS[k] for k in ks if per_flag[LABELS[k]]["auroc"] is not None] if complete else []
    if bootstrap and supported:
        groups = sorted({row["seed_id"] for row in rows})
        index = {g: i for i, g in enumerate(groups)}
        counts = np.zeros((len(groups), 6, 3))
        for i, row in enumerate(rows):
            counts[index[row["seed_id"]], :, 0] += pred[i] * y[i]
            counts[index[row["seed_id"]], :, 1] += pred[i] * (1 - y[i])
            counts[index[row["seed_id"]], :, 2] += (1 - pred[i]) * y[i]
        draws = np.random.default_rng(bootstrap_seed).integers(0, len(groups), (bootstrap, len(groups)))
        total = counts[draws].sum(axis=1)
        bf = 2 * total[:, :, 0] / np.maximum(1, 2 * total[:, :, 0] + total[:, :, 1] + total[:, :, 2])
        result["macro_f1_supported_ci95"] = np.quantile(bf[:, supported].mean(axis=1), [.025, .975]).tolist()
        if set(FOUR_FLAGS) <= set(supported):
            result["macro_f1_common_four_ci95"] = np.quantile(bf[:, FOUR_FLAGS].mean(axis=1), [.025, .975]).tolist()
    return result


def save_predictions(path, rows, scores, thresholds, model, context, seed):
    predicted = decisions(scores, thresholds)
    with Path(path).open("w", encoding="utf-8") as stream:
        for row, score, pred in zip(rows, scores, predicted):
            record = {"row_id": row["row_id"], "seed_id": row["seed_id"], "chain_id": row["chain_id"],
                      "hop": row["hop"], "model": model, "context": context, "training_seed": seed,
                      "scores": {label: float(score[k]) if np.isfinite(score[k]) else None for k, label in enumerate(LABELS)},
                      "predictions": {label: int(pred[k]) if thresholds[k] is not None else None for k, label in enumerate(LABELS)}}
            stream.write(json.dumps(record) + "\n")


def paired_context_comparison(rows, both_predictions, single_predictions, columns, bootstrap=2000):
    """Passage-paired comparison, averaging F1 over trained seeds on each shared resample."""
    y = targets(rows).astype(int)
    groups = sorted({r["seed_id"] for r in rows})
    idx = {g: i for i, g in enumerate(groups)}
    draws = np.random.default_rng(18).integers(0, len(groups), (bootstrap, len(groups)))
    boot_by_context, point = [], []
    for predictions in (both_predictions, single_predictions):
        seed_boot, seed_points = [], []
        for pred in predictions:
            counts = np.zeros((len(groups), 6, 3))
            for i, row in enumerate(rows):
                counts[idx[row["seed_id"]], :, 0] += pred[i] * y[i]
                counts[idx[row["seed_id"]], :, 1] += pred[i] * (1-y[i])
                counts[idx[row["seed_id"]], :, 2] += (1-pred[i]) * y[i]
            total = counts.sum(axis=0)
            f = 2 * total[:, 0] / np.maximum(1, 2*total[:, 0]+total[:, 1]+total[:, 2])
            seed_points.append(float(f[list(columns)].mean()))
            bt = counts[draws].sum(axis=1)
            bf = 2*bt[:, :, 0] / np.maximum(1, 2*bt[:, :, 0]+bt[:, :, 1]+bt[:, :, 2])
            seed_boot.append(bf[:, columns].mean(axis=1))
        point.append(float(np.mean(seed_points)))
        boot_by_context.append(np.mean(seed_boot, axis=0))
    difference = boot_by_context[0] - boot_by_context[1]
    return {"messages": len(rows), "passages": len(groups), "flags": [LABELS[k] for k in columns],
            "both_f1": point[0], "single_f1": point[1], "difference": point[0]-point[1],
            "difference_ci95": np.quantile(difference, [.025, .975]).tolist()}
