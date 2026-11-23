"""Sheet import + web API checks. Uses a tiny made-up sheet, not the real data."""
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from rumor_tracer import sheet  # noqa: E402
from rumor_tracer.api import app as api_app  # noqa: E402
from rumor_tracer.api.textdiff import number_check, word_diff  # noqa: E402

ROOT = ("The council approved 4.9 million dollars for 12 new parks in 2026, "
        "according to a report released on Monday by the city planning office.")
HOPS_A = [
    "The council approved $4.9 million for 12 parks in 2026, the planning office said on Monday.",
    "Officials okayed $4.9 million for a dozen parks in 2026.",
    "Officials approved $5 million for parks this year.",
    "The city is spending $5 million on parks.",
    "The city is spending $5 million on 20 new parks.",
]
HOPS_B = [
    "A report from the city planning office says the council approved 4.9 million dollars for 12 parks in 2026.",
    "The council approved 4.9 million dollars for 12 parks in 2026.",
    "Council approved $4.9m for 12 parks.",
]

CL_HEADER = ["row_id", "seed_id", "chain_id", "chain_type", "hop", "author", "model", "model_version", "prompt_id",
             "root_text", "parent_text", "prompt_to_copy", "child_text", "child_words", "words_vs_parent",
             *sheet.FLAG_COLS[:3], "parent_change", *sheet.FLAG_COLS[3:], "root_change", "status", "notes"]


def _rows(chain, ctype, texts, total=5):
    out, parent = [], ROOT
    for i in range(1, total + 1):
        child = texts[i - 1] if i <= len(texts) else ""
        human = ctype == "human_ai" and i == 1
        prompt = "(Human hop)" if human else f"Retell this.\n\nMessage:\n{parent}"
        flags = ["0", "1", "1", "0", "1", "1"] if (chain == "A_001" and i == 3) else [""] * 6
        out.append([f"{chain}_h{i}", "seed_001", chain, ctype, str(i), "human" if human else "ai",
                    "human" if human else "qwen", "n/a" if human else "Qwen3.7-Plus",
                    "human-retell" if human else "ai-retell", ROOT, parent if child or i == 1 else "", prompt, child,
                    "", "", *flags[:3], "", *flags[3:], "", "todo", ""])
        parent = child
    return out


def _book():
    sources = [sheet.SOURCE_COLS,
               ["seed_001", "Desmond", "Test group", "https://example.org/a", "Example Office", "Parks funding",
                "2026-11-19", ROOT, ""],
               ["seed_002", "Shani", "Test group", "", "", "", "", "", ""]]
    chain_log = [CL_HEADER, *_rows("A_001", "human_ai", HOPS_A), *_rows("B_001", "ai_only", HOPS_B)]
    return {"Sources": sources, "Chain Log": chain_log}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    s, h, r = sheet.convert(_book())
    sheet.write(s, h, r, tmp_path)
    monkeypatch.setattr(api_app, "store", api_app.Store(tmp_path))
    return TestClient(api_app.app)


def test_convert_keeps_only_filled_hops_and_warns():
    sources, hops, report = sheet.convert(_book())
    assert len(sources) == 2 and len(hops) == 8
    assert report["complete_chains"] == 1
    kinds = {(w["kind"], w["where"]) for w in report["warnings"]}
    assert ("incomplete", "B_001") in kinds
    assert ("root_length", "seed_001") in kinds  # 25-word root in the fixture


def test_flags_and_change_columns():
    _, hops, _ = sheet.convert(_book())
    h3 = next(h for h in hops if h["row_id"] == "A_001_h3")
    assert h3["labels"]["parent_addition"] == 1 and h3["labels"]["parent_contradiction"] == 0
    assert h3["parent_change"] == 1 and h3["root_change"] == 1
    assert next(h for h in hops if h["row_id"] == "A_001_h1")["root_change"] is None


def test_prompt_template_hides_parent():
    _, hops, _ = sheet.convert(_book())
    h2 = next(h for h in hops if h["row_id"] == "A_001_h2")
    assert h2["prompt_template"].endswith("{parent_text}")
    assert next(h for h in hops if h["row_id"] == "A_001_h1")["prompt_template"] == ""


def test_parent_mismatch_detected():
    book = _book()
    book["Chain Log"][3][10] = "something else entirely"  # A_001_h3 parent_text
    _, _, report = sheet.convert(book)
    assert ("parent_mismatch", "A_001_h3") in {(w["kind"], w["where"]) for w in report["warnings"]}


def test_number_check_and_diff():
    c = number_check("Rate rose to 4.9 per cent, 44,000 fewer jobs.", "Rate hit 4.9%, with 50,000 fewer jobs.")
    assert c["kept"] == ["4.9%"] and c["dropped"] == ["44000"] and c["new"] == ["50000"]
    segs = word_diff("the cat sat", "the dog sat")
    assert {"op": "insert", "text": "dog"} in segs and {"op": "delete", "text": "cat"} in segs


def test_api_endpoints(client):
    meta = client.get("/api/meta").json()
    assert meta["report"]["hops"] == 8 and meta["scorers"]
    seeds = client.get("/api/seeds").json()
    assert [s["seed_id"] for s in seeds] == ["seed_001"]
    assert seeds[0]["chains"]["A"]["hops"] == 5
    detail = client.get("/api/seeds/seed_001").json()
    assert len(detail["chains"]["A"]) == 5 and len(detail["chains"]["B"]) == 3
    g = client.get("/api/chains/A_001/graph").json()
    assert len(g["nodes"]) == 6 and len(g["edges"]) == 5
    hop = client.get("/api/hops/A_001_h5").json()
    assert "20" in hop["numbers_vs_root"]["new"]
    stats = client.get("/api/stats").json()
    assert {r["chain_label"] for r in stats["by_hop"]} == {"A", "B"}
    lines = client.get("/api/export/standard.jsonl").text.strip().splitlines()
    assert set(json.loads(lines[0])) == {"seed_id", "chain_id", "hop", "root_text", "parent_text",
                                         "child_text", "chain_type"}
    s = client.get("/api/hops/A_001_h5/score").json()
    assert s["root"]["unsupported_addition"] == 1.0
    assert client.get("/api/hops/nope").status_code == 404


def test_fact_tracker_kept_changed_dropped_new():
    from rumor_tracer.api.facts import compare, extract
    ref = ("Total employment rose by 11,400 in 2Q 2026, up from 9,400 in 1Q 2026. "
           "Growth was led by Health & Social Services, according to the Ministry of Manpower.")
    tgt = ("Jobs grew by 11,400 in the second quarter of 2026, up from 9,400 in the second quarter in 2026. "
           "Growth was led by health and social sciences, and by 3,000 new hires.")
    keys = {(f["kind"], f["key"]) for f in extract(ref)}
    assert {("number", "11400"), ("time", "Q2 2026"), ("time", "Q1 2026"),
            ("name", "health and social services"), ("name", "ministry of manpower")} <= keys
    c = compare(ref, tgt)
    status = {f["ref"]["key"]: f["status"] for f in c["facts"]}
    assert status["11400"] == "kept" and status["Q2 2026"] == "kept"
    assert status["Q1 2026"] == "changed"          # 1Q 2026 retold as a second Q2 2026
    assert status["health and social services"] == "changed"
    assert status["ministry of manpower"] == "dropped"
    assert [n["tgt"]["text"] for n in c["new"]] == ["3,000"]
    changed = next(f for f in c["facts"] if f["ref"]["key"] == "Q1 2026")
    assert tgt[changed["tgt"]["start"]:changed["tgt"]["end"]] == changed["tgt"]["text"]


def test_fact_matrix_endpoint(client):
    m = client.get("/api/seeds/seed_001/facts").json()
    keys = [r["key"] for r in m["rows"]]
    assert "4.9m" in keys and "12" in keys and "2026" in keys
    a = m["chains"]["A"]
    assert len(a) == 5 and all(len(col["cells"]) == len(keys) for col in a)
    twelve = keys.index("12")
    assert a[0]["cells"][twelve]["status"] == "kept"
    assert a[4]["cells"][twelve]["status"] != "kept"   # "20 new parks" by hop 5
    hop = client.get("/api/hops/A_001_h5").json()
    c = hop["facts_vs_root"]["counts"]
    assert c["kept"] + c["changed"] + c["dropped"] == len(keys) and c["changed"] >= 1  # $4.9m -> $5m
    assert hop["facts_vs_parent"]["counts"]["new"] >= 1                                 # "20" new vs hop 4
