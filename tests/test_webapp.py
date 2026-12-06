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


def test_change_status_from_flags():
    from rumor_tracer.api.app import change_status
    flags = lambda p, r: {**{f"parent_{k}": p[i] for i, k in enumerate(("contradiction", "addition", "omission"))},  # noqa: E731
                          **{f"root_{k}": r[i] for i, k in enumerate(("contradiction", "addition", "omission"))}}
    c = change_status(flags((0, 1, 0), (1, 1, 0)))
    assert c["by_kind"] == {"contradiction": "inherited", "addition": "new", "omission": "faithful"}
    assert c["overall"] == "new"                       # new wins over inherited
    assert change_status(flags((1, 0, 0), (0, 0, 0)))["overall"] == "corrected"
    assert change_status(flags((0, 0, 0), (0, 0, 1)))["overall"] == "inherited"
    assert change_status(flags((0, 0, 0), (0, 0, 0)))["overall"] == "faithful"
    assert change_status(flags((None, 0, 0), (0, 0, 0)))["overall"] is None    # not fully flagged


@pytest.fixture()
def client_with_run(tmp_path, monkeypatch):
    """The synthetic sheet plus a one-hop baseline run, so no real model or run is touched."""
    from rumor_tracer.api import baselines_view
    sheet_dir, runs_dir = tmp_path / "sheet", tmp_path / "runs"
    s, h, r = sheet.convert(_book())
    sheet.write(s, h, r, sheet_dir)
    run = runs_dir / "test-run"
    run.mkdir(parents=True)
    rec = {"seed_id": "seed_001", "chain_id": "A_001", "hop": 3, "model": "tfidf_lr", "model_version": "v1",
           "context": "both", "decision_thresholds": {"root_addition": 0.4},
           "claims": [{"claim_id": "c1", "child_claim": "x", "parent": {"contradiction": 0.1, "unsupported_addition": 0.2},
                       "root": {"contradiction": 0.3, "unsupported_addition": 0.9}},
                      {"claim_id": "c2", "child_claim": "y", "parent": {"contradiction": 0.6, "unsupported_addition": 0.1},
                       "root": {"contradiction": 0.2, "unsupported_addition": 0.5}}],
           "omissions": [{"reference_type": "root", "reference_claim_id": "r1", "reference_claim": "z", "omitted": 0.7}]}
    (run / "preds.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps({"metrics": [
        {"model": "tfidf_lr", "context": "both", "mean_auroc": 0.66, "mean_auroc_ci95": [0.62, 0.7], "macro_f1": 0.4}]}),
        encoding="utf-8")
    monkeypatch.delenv("RT_BASELINE_RUN", raising=False)
    monkeypatch.setattr(api_app, "store", api_app.Store(sheet_dir))
    monkeypatch.setattr(api_app, "runs", baselines_view.RunStore(runs_dir))
    monkeypatch.setattr(baselines_view, "score_chain", lambda root, hops: {})  # no model loading in tests
    return TestClient(api_app.app)


def test_hop_carries_change_status_and_baselines(client_with_run):
    c = client_with_run
    hop = c.get("/api/hops/A_001_h3").json()
    assert hop["change"]["overall"] == "new"
    assert hop["change"]["by_kind"] == {"contradiction": "faithful", "addition": "new", "omission": "new"}
    both = hop["baselines"]["tfidf_lr"]["both"]
    assert both["scores"]["root_addition"] == 0.9 and both["scores"]["parent_contradiction"] == 0.6  # max over claims
    assert both["scores"]["root_omission"] == 0.7 and both["scores"]["parent_omission"] is None
    assert both["thresholds"]["root_addition"] == 0.4
    assert c.get("/api/hops/A_001_h1").json()["baselines"] is None                        # not in the run
    meta = c.get("/api/meta").json()
    assert meta["baselines"]["run"] == "test-run" and meta["baselines"]["models"][0]["name"] == "TF-IDF + LR"
    assert meta["baselines"]["auroc"][0]["mean_auroc"] == 0.66
    stats = c.get("/api/stats").json()
    row = next(r for r in stats["by_hop"] if r["chain_label"] == "A" and r["hop"] == 3)
    assert row["change_counts"]["new"] == 1


def test_analyze_submitted_chain(client_with_run):
    c = client_with_run
    r = c.post("/api/analyze", json={"root_text": ROOT, "hops": HOPS_A[:3], "labels": ["Ana", "", "GPT"]})
    assert r.status_code == 200
    j = r.json()
    hops = j["chains"]["U"]
    assert [h["row_id"] for h in hops] == ["U_h1", "U_h2", "U_h3"] and hops[0]["model"] == "Ana"
    assert hops[1]["model"] == ""                       # no "written by" given
    d = j["hops"]["U_h2"]
    assert d["parent_text"] == HOPS_A[0] and d["root_text"] == " ".join(ROOT.split())
    assert d["facts_vs_root"]["counts"]["kept"] >= 1
    assert len(j["facts"]["chains"]["U"]) == 3 and j["facts"]["rows"]
    assert c.post("/api/analyze", json={"root_text": "  ", "hops": ["x"]}).status_code == 422
    assert c.post("/api/analyze", json={"root_text": "x", "hops": ["ok", " "]}).status_code == 422
    assert c.post("/api/analyze", json={"root_text": "x", "hops": ["a"] * 11}).status_code == 422


# ---------------------------------------------------------------- Ko Ko's fixed-split work, from the committed files

FINAL_FILES = ("data/review/annotation_corrections.json", "data/splits/family_splits.json",
               "data/claims/aligned_test.jsonl", "report/results/review-workload/test_scores.jsonl")


@pytest.fixture()
def real_client(monkeypatch):
    from rumor_tracer import paths
    if not all((paths.ROOT / f).exists() for f in FINAL_FILES):
        pytest.skip("fixed-split results not in this checkout")
    monkeypatch.setattr(api_app, "store", api_app.Store())          # the committed, corrected data/sheet
    return TestClient(api_app.app)


def test_hop_has_split_corrections_claims_and_v7(real_client):
    h = real_client.get("/api/hops/A_001_h1").json()
    assert h["split"] == "train" and h["v7"] is None                  # V7 is published for dev/test only
    assert {(c["field"], c["new"]) for c in h["corrections"]} >= {("parent_contradiction", 1), ("root_contradiction", 1)}
    assert h["corrected"] is True and h["claims"]
    c = h["claims"][0]
    assert c["root_matches"] and 0 <= c["root_matches"][0]["similarity"] <= 1
    assert set(c["root_mismatch"]) <= {"numbers", "dates", "negation", "hedging"}
    v = real_client.get("/api/hops/B_004_h4").json()["v7"]
    assert v["split"] == "test" and v["queue_position"] == 4 and v["queue_slots"] == 30 and v["in_queue"]
    assert set(v["ranks"]) == {"parent_contradiction", "parent_addition", "root_contradiction", "root_addition"}


def test_key_claims_and_results_match_the_report(real_client):
    k = real_client.get("/api/seeds/seed_004/keyclaims").json()
    assert k["rows"] and len(k["cols"]) == 10 and all(len(c["cells"]) == len(k["rows"]) for c in k["cols"])
    r = real_client.get("/api/results").json()
    assert r["available"] and r["split"] == {"train": 25, "dev": 10, "test": 15}
    assert r["corrections"] == {"messages": 7, "flags": 13}
    w = r["workload"]
    assert (w["n"], w["positives"], w["V7"][30], w["V6"][30]) == (150, 64, 24, 20)   # report: 24 vs 20 at 30 reviews
    v7 = next(v for v in r["versions"] if v.get("primary"))
    assert round(v7["test_f1"], 4) == 0.3965
    assert any(p["group"] == "ClaimDriftNet" for p in r["paired"])
    seeds = real_client.get("/api/seeds").json()
    assert sum(s["split"] == "test" for s in seeds) == 15
