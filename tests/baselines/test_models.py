import os

import pytest

from rt_baselines.base import Baseline
from rt_baselines.evaluate import evaluate
from rt_baselines.schema import CONTEXTS, LABELS
from rt_baselines.tfidf_lr import TfidfLR


def _check_records(records, items, model, contexts=CONTEXTS):
    assert len(records) == len(items) * len(contexts)
    for r in records:
        assert r["model"] == model and r["context"] in contexts
        assert {"chain_id", "hop", "model_version", "claims", "omissions", "decision_thresholds"} <= set(r)
        for c in r["claims"]:
            assert {"claim_id", "child_claim", "parent", "root", "source_span"} <= set(c)
            for ref in ("parent", "root"):
                for kind in ("contradiction", "unsupported_addition"):
                    v = c[ref][kind]
                    assert v is None or 0.0 <= v <= 1.0


def _macro(records, gold, ctx):
    return next(m for m in evaluate(records, gold, n_boot=0) if m["context"] == ctx)["macro_f1"]


def test_tfidf_trains_predicts_saves(small_data, tmp_path):
    tr_items, tr_gold, tr_om = small_data["train"]
    ev_items, ev_gold, _ = small_data["eval"]
    model = TfidfLR().fit(tr_items, tr_gold, tr_om)
    records = model.predict_all(ev_items)
    _check_records(records, ev_items, "tfidf_lr")
    assert _macro(records, ev_gold, "parent") > 0.5          # well above chance on held-out seeds
    path = tmp_path / "tfidf.pkl"
    model.save(str(path))
    again = Baseline.load(str(path)).predict(ev_items[:3], "both")
    assert again == model.predict(ev_items[:3], "both")


def test_tfidf_sees_words_it_never_trained_on(small_data):
    from rt_baselines.schema import item_from_dict
    tr_items, tr_gold, tr_om = small_data["train"]
    model = TfidfLR().fit(tr_items, tr_gold, tr_om)
    it = item_from_dict({"seed_id": "s", "chain_id": "toy", "hop": 2, "chain_type": "human_ai",
                         "root_text": "The study found 60% improved.", "parent_text": "The treatment helped most patients.",
                         "child_text": "The treatment cured most patients."})
    rec = model.predict([it], "parent")[0]
    parent_om = [o["omitted"] for o in rec["omissions"] if o["reference_type"] == "parent"][0]
    assert parent_om > 0.05      # "cured" vs "helped" differ even though neither word is in the training vocabulary


def test_tfidf_needs_matching_gold(small_data):
    tr_items, _, _ = small_data["train"]
    with pytest.raises(ValueError, match="no gold labels"):
        TfidfLR().fit(tr_items, {}, {})


def test_sbert_cosine_logic_offline(small_data, offline_encoder):
    from rt_baselines.sbert import SbertCosine
    tr_items, tr_gold, tr_om = small_data["train"]
    ev_items, ev_gold, _ = small_data["eval"]
    model = SbertCosine().fit(tr_items, tr_gold, tr_om)
    records = model.predict_all(ev_items)
    _check_records(records, ev_items, "sbert_cosine")
    for r in records:
        for c in r["claims"]:
            assert c["parent"]["contradiction"] is None and c["root"]["contradiction"] is None
    # an exact copy of a reference sentence has zero addition score
    it = next(it for it in ev_items if any(c.text in {p.text for p in it.parent_claims} for c in it.child_claims))
    rec = model.predict([it], "parent")[0]
    copied = [c for c in rec["claims"] if c["child_claim"] in {p.text for p in it.parent_claims}]
    assert all(c["parent"]["unsupported_addition"] < 1e-3 for c in copied)


def test_sbert_lr_logic_offline(small_data, offline_encoder, tmp_path):
    from rt_baselines.sbert import SbertLR
    tr_items, tr_gold, tr_om = small_data["train"]
    ev_items, ev_gold, _ = small_data["eval"]
    model = SbertLR().fit(tr_items, tr_gold, tr_om)
    records = model.predict_all(ev_items)
    _check_records(records, ev_items, "sbert_lr")
    assert _macro(records, ev_gold, "both") > 0.4
    model.save(str(tmp_path / "s.pkl"))
    assert Baseline.load(str(tmp_path / "s.pkl")).encoder._model is None     # the network is never pickled


@pytest.mark.skipif(not os.environ.get("RT_TEST_SBERT"), reason="set RT_TEST_SBERT=1 to download all-MiniLM-L6-v2")
def test_real_sbert_model(small_data):
    from rt_baselines.sbert import SbertCosine
    ev_items, _, _ = small_data["eval"]
    rec = SbertCosine().predict(ev_items[:2], "both")
    assert rec[0]["claims"]


@pytest.mark.skipif(not os.environ.get("RT_TEST_NLI"), reason="set RT_TEST_NLI=<checkpoint> to download an NLI model")
def test_real_nli_model(small_data):
    from rt_baselines.nli import ZeroShotNLI
    model = ZeroShotNLI(os.environ["RT_TEST_NLI"])
    p = model.probs(["The plan helps 500 people."] * 3,
                    ["The plan helps 500 people.", "The plan helps 900 people.", "The plan was praised by teachers."])
    assert p[0, 0] > 0.5            # entailment
    assert p[1, 2] > p[1, 0]        # contradiction beats entailment
    if model.device == "cpu":       # float16 checkpoints must run as float32 on CPU (10x faster)
        import torch
        assert next(model._model.parameters()).dtype == torch.float32
    ev_items, _, _ = small_data["eval"]
    _check_records(model.predict_all(ev_items[:2]), ev_items[:2], "nli_zeroshot")
