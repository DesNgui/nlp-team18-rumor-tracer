"""Read-only dataset audit; writes findings, never changes data or labels.

Run from the repository root: python scripts/audit_dataset.py
"""
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


def norm(text):
    return " ".join(text.split())


def groups(rows, key, identifier):
    out = defaultdict(list)
    for row in rows:
        value = key(row)
        if value:
            out[value].append(identifier(row))
    return [ids for ids in out.values() if len(ids) > 1]


def auroc(pairs):
    pos = [s for s, y in pairs if y]
    neg = [s for s, y in pairs if not y]
    if not pos or not neg:
        return None
    return round(sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg)), 4)


def main():
    path = ROOT / "data/sheet"
    sources = list(csv.DictReader((path / "sources.csv").open(encoding="utf-8-sig")))
    raw = (path / "hops.jsonl").read_bytes()
    hops = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    by_seed = {s["seed_id"]: s for s in sources}
    chains = defaultdict(list)
    flags = [f"{ref}_{kind}" for ref in ("parent", "root")
             for kind in ("contradiction", "addition", "omission")]
    issues = defaultdict(list)
    for h in hops:
        chains[h["chain_id"]].append(h)
        rid = h["row_id"]
        source = by_seed.get(h["seed_id"])
        if not source:
            issues["unknown_seed"].append(rid)
        elif norm(h["root_text"]) != norm(source["root_text"]):
            issues["root_mismatch_sources"].append(rid)
        if any(not h.get(k, "").strip() for k in ("root_text", "parent_text", "child_text")):
            issues["empty_text"].append(rid)
        if any(type(h["labels"].get(f)) is not int or h["labels"].get(f) not in (0, 1) for f in flags):
            issues["invalid_or_missing_flags"].append(rid)
        for ref in ("parent", "root"):
            expected = int(any(h["labels"].get(f"{ref}_{k}") == 1 for k in ("contradiction", "addition", "omission")))
            if h.get(f"{ref}_change") != expected:
                issues["derived_change_mismatch"].append({"row_id": rid, "reference": ref})
        if norm(h["parent_text"]) == norm(h["root_text"]):
            mismatch = [k for k in ("contradiction", "addition", "omission")
                        if h["labels"].get(f"parent_{k}") != h["labels"].get(f"root_{k}")]
            if mismatch:
                issues["identical_references_conflicting_labels"].append({"row_id": rid, "kinds": mismatch})
        if norm(h["child_text"]) == norm(h["parent_text"]):
            issues["exact_parent_copies"].append({"row_id": rid, "labels": h["labels"]})
            if any(h["labels"].get(f"parent_{k}") for k in ("contradiction", "addition", "omission")):
                issues["exact_copy_positive_parent_flags"].append(rid)
        if h["row_id"] != f"{h['chain_id']}_h{h['hop']}":
            issues["row_id_mismatch"].append(rid)
        if h["child_words"] != len(h["child_text"].split()):
            issues["child_word_count_mismatch"].append(rid)
    for cid, rows in chains.items():
        rows.sort(key=lambda r: r["hop"])
        if [r["hop"] for r in rows] != [1, 2, 3, 4, 5]:
            issues["incomplete_or_duplicate_hops"].append(cid)
        if len({r["seed_id"] for r in rows}) != 1 or len({r["chain_type"] for r in rows}) != 1:
            issues["inconsistent_chain_metadata"].append(cid)
        previous = rows[0]["root_text"]
        for h in rows:
            if norm(h["parent_text"]) != norm(previous):
                issues["parent_link_mismatch"].append(h["row_id"])
            previous = h["child_text"]
    issues["duplicate_source_ids"] = groups(sources, lambda r: r["seed_id"], lambda r: r["seed_id"])
    issues["duplicate_row_ids"] = groups(hops, lambda r: r["row_id"], lambda r: r["row_id"])
    issues["duplicate_source_urls"] = groups(sources, lambda r: r["source_url"].rstrip("/"), lambda r: r["seed_id"])
    issues["duplicate_source_texts"] = groups(sources, lambda r: norm(r["root_text"]).lower(), lambda r: r["seed_id"])
    issues["duplicate_child_texts"] = groups(hops, lambda r: norm(r["child_text"]).lower(), lambda r: r["row_id"])
    issues["non_http_source_urls"] = [{"seed_id": s["seed_id"], "source_url": s["source_url"]}
                                     for s in sources if urlsplit(s["source_url"]).scheme not in ("http", "https") or not urlsplit(s["source_url"]).netloc]
    for seed in by_seed:
        if Counter(h["chain_type"] for h in hops if h["seed_id"] == seed) != {"human_ai": 5, "ai_only": 5}:
            issues["unexpected_chains_per_seed"].append(seed)
    train_seeds = [json.loads(line) for line in (ROOT / "src/rt_baselines/data/seeds_govuk.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    donors = [json.loads(line) for line in (ROOT / "src/rt_baselines/data/donors_govuk.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    urls = {s["source_url"] for s in sources}
    texts = {norm(s["root_text"]) for s in sources}
    overlap = [s["seed_id"] for s in train_seeds if s.get("url") in urls or norm(s["text"]) in texts]
    pool = [s for s in train_seeds if s.get("role", "main") == "main" and s["seed_id"] not in overlap]
    by_hop = {str(hop): {"n": len(rs), "positive_flags": {f: sum(r["labels"].get(f, 0) for r in rs) for f in flags},
                        "mean_child_words": round(sum(len(r["child_text"].split()) for r in rs) / len(rs), 2)}
              for hop in range(1, 6) if (rs := [r for r in hops if r["hop"] == hop])}
    near = []
    sets = [set(re.findall(r"\w+", s["root_text"].lower())) for s in sources]
    for i, a in enumerate(sets):
        for j in range(i):
            similarity = len(a & sets[j]) / max(1, len(a | sets[j]))
            if similarity >= 0.5:
                near.append({"seeds": [sources[j]["seed_id"], sources[i]["seed_id"]], "word_jaccard": round(similarity, 3)})
    result = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "hops_sha256": hashlib.sha256(raw).hexdigest(),
        "counts": {"sources": len(sources), "chains": len(chains), "hops": len(hops)},
        "issue_counts": {k: len(v) for k, v in issues.items()}, "issues": dict(issues),
        "status_counts": dict(Counter(h.get("status") for h in hops)),
        "positive_flags": {f: sum(h["labels"].get(f, 0) for h in hops) for f in flags},
        "by_hop": by_hop, "near_source_candidates": near,
        "hop4_indicator_auroc": {f: auroc([(int(h["hop"] == 4), h["labels"][f]) for h in hops]) for f in flags},
        "publishers": dict(Counter(s["publisher"] for s in sources)),
        "source_domains": dict(Counter(urlsplit(s["source_url"]).netloc for s in sources)),
        "models_by_hop": {str(i): dict(Counter(h["model_version"] for h in hops if h["hop"] == i)) for i in range(1, 6)},
        "training": {"bundled_seed_count": len(train_seeds), "bundled_roles": dict(Counter(s.get("role") for s in train_seeds)),
                     "excluded_overlapping_seeds": overlap, "eligible_training_seeds": len(pool),
                     "donor_story_parts": dict(Counter(s.get("part") for s in donors)),
                     "donors_overlapping_sheet": [s["seed_id"] for s in donors if s.get("url") in urls or norm(s["text"]) in texts]},
        "limits": "Structural and consistency audit only. Binary flags and todo/done do not establish label correctness or independent review. URL/text exclusion does not rule out related-article or pretraining overlap."
    }
    out = ROOT / "runs/audit-current"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
