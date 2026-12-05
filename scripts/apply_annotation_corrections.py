"""Apply the explicit correction list to the preserved original, with a CSV change log."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    raw = ROOT / "data/raw/sheet/hops.jsonl"
    original = raw.read_bytes()
    target = ROOT / "data/sheet/hops.jsonl"
    allowed = {hashlib.sha256(original).hexdigest()}
    manifest_path = ROOT / "data/review/correction_manifest.json"
    if manifest_path.exists():
        allowed.add(json.loads(manifest_path.read_text(encoding="utf-8"))["corrected_sha256"])
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() not in allowed:
        raise SystemExit("Working data changed since the correction snapshot; reconcile edits before reapplying.")
    rows = [json.loads(line) for line in original.decode("utf-8").splitlines() if line]
    by_id = {r["row_id"]: r for r in rows}
    spec = json.loads((ROOT / "data/review/annotation_corrections.json").read_text(encoding="utf-8"))
    for change in spec["corrections"]:
        row = by_id[change["row_id"]]
        field = change["field"]
        if row["labels"][field] != change["old"]:
            raise ValueError(f"Original value mismatch: {row['row_id']} {field}")
        ref = field.split("_")[0]
        if change["reference_evidence"] not in row[f"{ref}_text"]:
            raise ValueError(f"Missing reference evidence: {row['row_id']} {field}")
        if change["child_evidence"] not in row["child_text"]:
            raise ValueError(f"Missing child evidence: {row['row_id']} {field}")
        row["labels"][field] = change["new"]
    for row in rows:
        for ref in ("parent", "root"):
            row[f"{ref}_change"] = int(any(row["labels"][f"{ref}_{k}"] for k in ("contradiction", "addition", "omission")))
    target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    log = ROOT / "data/review/annotation_changes.csv"
    with log.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(spec["corrections"][0]))
        writer.writeheader()
        writer.writerows(spec["corrections"])
    manifest = {"version": spec["version"], "date": spec["date"], "scope": spec["scope"],
                "changed_messages": len({r["row_id"] for r in spec["corrections"]}),
                "changed_flags": len(spec["corrections"]), "original_sha256": hashlib.sha256(original).hexdigest(),
                "corrected_sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "status_fields": "preserved"}
    (ROOT / "data/review/correction_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
