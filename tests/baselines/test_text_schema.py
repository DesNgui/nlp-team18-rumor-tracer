import json

import pytest

from rt_baselines.schema import item_from_dict, load_gold, load_items, read_records
from rt_baselines.text import find_span, novelty, split_sentences


def test_split_sentences_keeps_numbers_abbreviations_and_initials():
    text = ("Mr. Smith said the £8.9bn plan helps 1,200 people. It starts on 1 May 2026! "
            "The U.K. government agreed. J. Doe disagreed? Yes.\n- bullet one\n- bullet two")
    assert split_sentences(text) == [
        "Mr. Smith said the £8.9bn plan helps 1,200 people.", "It starts on 1 May 2026!",
        "The U.K. government agreed.", "J. Doe disagreed?", "Yes.", "bullet one", "bullet two"]


def test_split_sentences_handles_quotes_and_empty():
    assert split_sentences("") == []
    assert split_sentences('He said "It works." Then he left.') == ['He said "It works."', "Then he left."]


def test_novelty_and_span():
    assert novelty("The plan helps 500 people", "The plan helps 500 people today") == 0.0
    assert novelty("The plan helps 900 people", "The plan helps 500 people") == pytest.approx(0.25)
    text = "Officials said the  plan works."
    start, end = find_span(text, "the plan works")
    assert text[start:end] == "the  plan works"
    assert find_span("abc", "xyz") is None


BASE = {"seed_id": "C001", "chain_id": "chain_A_C001", "hop": 2, "root_text": "A happened. B happened.",
        "parent_text": "A happened.", "child_text": "A happened. C happened.", "chain_type": "human_ai"}


def test_item_claim_ids_fall_back_to_sentences():
    it = item_from_dict(BASE)
    assert [c.text for c in it.child_claims] == ["A happened.", "C happened."]
    assert [c.claim_id for c in it.child_claims] == ["chain_A_C001-h2-c01", "chain_A_C001-h2-c02"]
    assert it.parent_claims[0].claim_id == "chain_A_C001-h1-c01"     # = the child claim ids of hop 1
    assert it.root_claims[1].claim_id == "C001-root-c02"


def test_hop1_parent_claims_are_root_claims():
    it = item_from_dict({**BASE, "hop": 1, "parent_text": BASE["root_text"]})
    assert [c.claim_id for c in it.parent_claims] == [c.claim_id for c in it.root_claims]


def test_given_claims_are_used():
    it = item_from_dict({**BASE, "child_claims": ["A happened", {"claim_id": "x9", "text": "C happened"}]})
    assert [(c.claim_id, c.text) for c in it.child_claims] == [("chain_A_C001-h2-c01", "A happened"), ("x9", "C happened")]


@pytest.mark.parametrize("bad, msg", [({"hop": 0}, "hop"), ({"chain_type": "human"}, "chain_type")])
def test_bad_inputs_are_explained(bad, msg):
    with pytest.raises(ValueError, match=msg):
        item_from_dict({**BASE, **bad})
    d = dict(BASE)
    del d["root_text"]
    with pytest.raises(ValueError, match="root_text"):
        item_from_dict(d)


def test_read_records_accepts_jsonl_list_and_bom(tmp_path):
    (tmp_path / "a.jsonl").write_text("﻿" + json.dumps(BASE) + "\n" + json.dumps({**BASE, "hop": 3}) + "\n",
                                      encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps([{**BASE, "hop": 4}]), encoding="utf-8")
    assert len(read_records(str(tmp_path))) == 3
    assert len(load_items(str(tmp_path / "*.json*"))) == 3


def test_duplicate_hops_rejected(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps(BASE) + "\n" + json.dumps(BASE) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_items(str(tmp_path / "a.jsonl"))


def test_gold_reader_skips_flagged_and_reads_omissions(tmp_path):
    labels = {"parent_contradiction": 0, "parent_addition": 1, "root_contradiction": 0, "root_addition": 1}
    rows = [{"chain_id": "c", "hop": 3, "claim_id": "k1", "labels": labels, "review_status": "adjudicated"},
            {"chain_id": "c", "hop": 3, "claim_id": "k2", "labels": labels, "review_status": "flagged"},
            {"row_type": "reference_claim", "chain_id": "c", "hop": 3, "reference_type": "root",
             "reference_claim_id": "r1", "labels": {"omitted": 1}}]
    (tmp_path / "g.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    claims, om = load_gold(str(tmp_path / "g.jsonl"))
    assert claims == {("c", 3, "k1"): labels}
    assert om == {("c", 3, "root", "r1"): 1}
