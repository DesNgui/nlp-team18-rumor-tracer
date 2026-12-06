"""Check data preservation and complete-chain separation on the actual sheet snapshot."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from rumor_tracer import split

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_corrections_change_only_declared_flags_and_derived_values():
    original = {r["row_id"]: r for r in read_rows(ROOT / "data/raw/sheet/hops.jsonl")}
    current = {r["row_id"]: r for r in read_rows(ROOT / "data/sheet/hops.jsonl")}
    changes = json.loads((ROOT / "data/review/annotation_corrections.json").read_text(encoding="utf-8"))["corrections"]
    expected = {(c["row_id"], c["field"]): c for c in changes}
    actual = {}
    assert original.keys() == current.keys()
    for rid, row in current.items():
        for key, old_value in original[rid].items():
            if key not in ("labels", "parent_change", "root_change"):
                assert row[key] == old_value
        for field, value in row["labels"].items():
            old = original[rid]["labels"][field]
            if value != old:
                actual[(rid, field)] = (old, value)
        for ref in ("parent", "root"):
            assert row[f"{ref}_change"] == int(any(row["labels"][f"{ref}_{k}"] for k in ("contradiction", "addition", "omission")))
    assert actual == {key: (c["old"], c["new"]) for key, c in expected.items()}
    assert len(actual) == 13 and len({rid for rid, _ in actual}) == 7


def test_split_keeps_all_descendants_and_reference_context(tmp_path):
    assignment = split.build(out_dir=tmp_path)
    assert {k: len(v) for k, v in assignment.items()} == {"train": 25, "dev": 10, "test": 15}
    assert len(set().union(*(set(v) for v in assignment.values()))) == 50
    assert sum(len(v) for v in assignment.values()) == 50
    original = {r["row_id"]: r for r in read_rows(ROOT / "data/sheet/hops.jsonl")}
    seen = set()
    for name, members in assignment.items():
        rows = read_rows(tmp_path / f"{name}.jsonl")
        assert Counter(r["seed_id"] for r in rows) == {sid: 10 for sid in members}
        assert len({r["chain_id"] for r in rows}) == len(members) * 2
        for row in rows:
            assert row == original[row["row_id"]]
            assert row["row_id"] not in seen
            seen.add(row["row_id"])
    assert seen == original.keys()
    manifest = json.loads((tmp_path / "split_manifest.json").read_text(encoding="utf-8"))
    assert all(counts == {"train": 5, "dev": 2, "test": 3} for counts in manifest["source_group_counts"].values())
    assert manifest["hops_sha256"] == hashlib.sha256((ROOT / "data/sheet/hops.jsonl").read_bytes()).hexdigest()


def test_split_is_repeatable_and_refuses_silent_replacement(tmp_path):
    first = split.build(out_dir=tmp_path / "one")
    assert first == split.build(out_dir=tmp_path / "two")
    with pytest.raises(SystemExit, match="frozen"):
        split.build(out_dir=tmp_path / "one")


def test_broken_parent_is_rejected_before_writing_split(tmp_path):
    sheet = tmp_path / "sheet"
    sheet.mkdir()
    (sheet / "sources.csv").write_bytes((ROOT / "data/sheet/sources.csv").read_bytes())
    rows = read_rows(ROOT / "data/sheet/hops.jsonl")
    rows[0]["parent_text"] = "Wrong previous message"
    (sheet / "hops.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    output = tmp_path / "split"
    with pytest.raises(ValueError, match="broken parent"):
        split.build(sheet_dir=sheet, out_dir=output)
    assert not output.exists()


def test_import_cannot_silently_replace_corrected_working_copy(tmp_path, monkeypatch):
    from rumor_tracer import sheet
    (tmp_path / "review").mkdir()
    (tmp_path / "review/correction_manifest.json").write_text("{}")
    monkeypatch.setattr(sheet.paths, "DATA", tmp_path)
    monkeypatch.setattr(sheet, "SHEET_DIR", tmp_path / "sheet")
    with pytest.raises(SystemExit, match="targeted annotation corrections"):
        sheet.import_sheet("not-read.xlsx", out_dir=tmp_path / "sheet")
