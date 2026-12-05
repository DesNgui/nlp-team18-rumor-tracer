"""Keep each actual sheet passage and both of its complete chains in one set."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from rumor_tracer.config import load
from rumor_tracer.paths import DATA, SPLITS


def build(overwrite: bool = False, *, sheet_dir: Path | None = None,
          out_dir: Path | None = None, config: dict | None = None) -> dict:
    sheet_dir, out_dir = Path(sheet_dir or DATA / "sheet"), Path(out_dir or SPLITS)
    cfg = config or load("splits")
    split_path = out_dir / "family_splits.json"
    if split_path.exists() and not overwrite:
        raise SystemExit(f"{split_path} is frozen. Pass --overwrite only if the team agreed.")
    sources_path, hops_path = sheet_dir / "sources.csv", sheet_dir / "hops.jsonl"
    sources = list(csv.DictReader(sources_path.open(encoding="utf-8-sig")))
    hops = [json.loads(line) for line in hops_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [s["seed_id"] for s in sources]
    sizes = {name: int(cfg[name]) for name in ("train", "dev", "test")}
    if len(ids) != len(set(ids)) or len(ids) != sum(sizes.values()):
        raise ValueError("Need unique sheet sources matching the configured 25/10/15 passage counts.")
    by_seed = defaultdict(list)
    for hop in hops:
        by_seed[hop["seed_id"]].append(hop)
    if set(by_seed) != set(ids):
        raise ValueError("Source table and messages contain different passage IDs.")
    if len({h["row_id"] for h in hops}) != len(hops):
        raise ValueError("Duplicate message IDs.")
    chain_owners = {}
    for sid, rows in by_seed.items():
        chains = defaultdict(list)
        source = next(s for s in sources if s["seed_id"] == sid)
        for row in rows:
            owner = chain_owners.setdefault(row["chain_id"], sid)
            if owner != sid:
                raise ValueError("One chain belongs to multiple passages.")
            if " ".join(row["root_text"].split()) != " ".join(source["root_text"].split()):
                raise ValueError(f"{row['row_id']}: root disagrees with source table.")
            chains[row["chain_id"]].append(row)
        if len(chains) != 2 or Counter(r["chain_type"] for r in rows) != {"human_ai": 5, "ai_only": 5}:
            raise ValueError(f"{sid}: expected one human-first and one AI-only five-hop chain.")
        for rows_in_chain in chains.values():
            rows_in_chain.sort(key=lambda r: r["hop"])
            if [r["hop"] for r in rows_in_chain] != [1, 2, 3, 4, 5]:
                raise ValueError(f"{sid}: incomplete chain.")
            previous = source["root_text"]
            for row in rows_in_chain:
                if " ".join(row["parent_text"].split()) != " ".join(previous.split()):
                    raise ValueError(f"{row['row_id']}: broken parent link.")
                previous = row["child_text"]
    groups = defaultdict(list)
    for source in sources:
        groups[source["source_group"]].append(source["seed_id"])
    rng = random.Random(cfg["random_seed"])
    split = {name: [] for name in sizes}
    group_counts = {}
    for group, members in sorted(groups.items()):
        members = sorted(members)
        rng.shuffle(members)
        allocation = {name: len(members) * count / len(ids) for name, count in sizes.items()}
        if any(not count.is_integer() for count in allocation.values()):
            raise ValueError(f"{group}: cannot distribute this group exactly in the configured proportions.")
        start = 0
        group_counts[group] = {}
        for name, count in allocation.items():
            stop = start + int(count)
            split[name].extend(members[start:stop])
            group_counts[group][name] = int(count)
            start = stop
    split = {name: sorted(members) for name, members in split.items()}
    if {name: len(members) for name, members in split.items()} != sizes:
        raise ValueError("Split totals do not match configuration.")
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    assignment = {sid: name for name, members in split.items() for sid in members}
    with (out_dir / "passage_membership.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["seed_id", "split", "source_group", "assigned_to", "title"])
        writer.writeheader()
        for source in sorted(sources, key=lambda s: s["seed_id"]):
            writer.writerow({**{k: source[k] for k in ("seed_id", "source_group", "assigned_to", "title")},
                             "split": assignment[source["seed_id"]]})
    counts = {}
    for name, members in split.items():
        selected = [h for h in hops if h["seed_id"] in set(members)]
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(h, ensure_ascii=False) + "\n" for h in selected), encoding="utf-8")
        counts[name] = {"passages": len(members), "chains": len({h["chain_id"] for h in selected}),
                        "messages": len(selected), "distinct_parent_root_messages": sum(h["hop"] > 1 for h in selected)}
    manifest = {"dataset": "data/sheet", "random_seed": cfg["random_seed"], "grouped_by": "seed_id: root + both chains + all five hops",
                "balanced_by": "source_group", "counts": counts, "source_group_counts": group_counts,
                "source_sha256": hashlib.sha256(sources_path.read_bytes()).hexdigest(),
                "hops_sha256": hashlib.sha256(hops_path.read_bytes()).hexdigest(),
                "annotation_scope": "Only seven messages have targeted corrections; original review statuses retained.",
                "test_status": "Reserved for future model choices. This existing dataset was inspected and previously scored; it is not newly collected unseen data.",
                "training_status": "Split created only; no models trained on this split."}
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return split
