"""Checks that the context comparison cannot accidentally expose the other reference."""
import numpy as np

from rumor_tracer.models.align_claims_v2 import (
    FLAGS, columns_for, fit_heads, score, summarize_claims,
)


def test_single_reference_scores_ignore_other_reference():
    rng = np.random.default_rng(18)
    features = rng.random((30, 8))
    rows = [{"labels": {flag: int(i % 3 == 0) for flag in FLAGS}} for i in range(30)]
    heads = {"single_reference": fit_heads(features, rows, "single_reference")}
    original = score("single_reference", features, heads, rows, "dev")
    changed_root = features.copy()
    changed_root[:, 4:] = 1 - changed_root[:, 4:]
    altered = score("single_reference", changed_root, heads, rows, "dev")
    np.testing.assert_array_equal(original[:, :2], altered[:, :2])
    changed_parent = features.copy()
    changed_parent[:, :4] = 1 - changed_parent[:, :4]
    altered = score("single_reference", changed_parent, heads, rows, "dev")
    np.testing.assert_array_equal(original[:, 3:5], altered[:, 3:5])
    assert np.isnan(original[:, [2, 5]]).all()
    assert columns_for("both_references", FLAGS[0]) == list(range(8))


def test_claim_aggregation_keeps_reference_and_warning_order():
    claims = []
    for i in range(2):
        claims.append({
            "claim_id": str(i), "child_claim": f"Fact {i}",
            "parent": {"contradiction": .1 + .4 * i, "unsupported_addition": .2},
            "root": {"contradiction": .3, "unsupported_addition": .4 + .2 * i},
        })
    features, highlights = summarize_claims(claims)
    np.testing.assert_allclose(features, [.5, .3, .2, .2, .3, .3, .6, .5])
    assert highlights["parent_contradiction"]["claim_id"] == "1"
    assert highlights["root_addition"]["claim_id"] == "1"
    scores = score("qwen_claims", np.array([features]), {}, [], "dev")
    np.testing.assert_allclose(scores[:, [0, 1, 3, 4]], [[.5, .2, .3, .6]])
