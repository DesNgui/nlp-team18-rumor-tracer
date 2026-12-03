"""ClaimDriftNet v1: factual features and the zero-shot two-head fusion, on toy hops (no model download)."""
from collections import defaultdict

import pytest

from rt_baselines.claimdriftnet import _noisy_or, _texts, factual, fusion_scores


def test_factual_sees_changed_number_and_lost_name():
    f = factual("A study found that nearly 40% of parents agree.", "UKHSA found that 36% of parents agree.")
    assert f["num_new"] == 1 and f["num_lost"] == 1           # 40 is new, 36 is lost
    assert f["ent_lost"] >= 1                                 # UKHSA dropped
    assert f["bound_diff"] >= 1                               # "nearly" added


def test_factual_identical_text_is_all_zero():
    t = "The Environment Agency will close 12 floodgates on Sunday."
    f = factual(t, t)
    assert all(v == 0 for v in f.values())


def _hop(seed, gold, scores, omission=(0.0, 0.0)):
    """scores: (parent_con, parent_add, root_con, root_add) for every verifier, one claim."""
    claims = defaultdict(dict)
    claims["c1"].update({t: scores for t in ("as", "nb", "nl")}, text="x")
    claims["c1"]["sb"] = (None, scores[1], None, scores[3])
    return {"seed_id": seed, "gold": gold, "claims": claims,
            "omission": {t: omission for t in ("as", "nb", "nl", "sb")}, "child": "x", "parent": "x", "root": "x"}


GOLD = {l: 0 for l in ("parent_contradiction", "parent_addition", "parent_omission",
                       "root_contradiction", "root_addition", "root_omission")}


def test_inherited_contradiction_raises_root_score_only_in_both_view():
    # hop 1 contradicts the root (caught); hop 2 copies it faithfully but the verifier misses it against the root
    hops = {("B_1", 1): _hop("s1", dict(GOLD), (0.9, 0.0, 0.9, 0.0)),
            ("B_1", 2): _hop("s1", dict(GOLD), (0.0, 0.0, 0.05, 0.0))}
    out = fusion_scores(hops)
    assert out["root"][("B_1", 2)]["root_contradiction"] == pytest.approx(0.05)
    assert out["both"][("B_1", 2)]["root_contradiction"] > 0.8          # inherited from the parent
    assert out["both"][("B_1", 2)]["parent_contradiction"] == pytest.approx(0.0, abs=1e-9)


def test_local_head_uses_the_parent_only():
    # A "corrected back" term would fire here (parent wrong about the root, child scored right about it), but this is
    # just as likely an inherited error the verifier missed, so the local head must not read it as a correction.
    hops = {("A_1", 1): _hop("s1", dict(GOLD), (0.9, 0.0, 0.9, 0.0)),
            ("A_1", 2): _hop("s1", dict(GOLD), (0.1, 0.0, 0.0, 0.0))}
    out = fusion_scores(hops)
    assert out["both"][("A_1", 2)]["parent_contradiction"] == pytest.approx(0.1)
    assert out["parent"][("A_1", 2)]["parent_contradiction"] == pytest.approx(0.1)


def test_noisy_or_bounds():
    assert _noisy_or(0.0, 0.0) == 0.0 and _noisy_or(1.0, 0.3) == 1.0 and 0.5 < _noisy_or(0.5, 0.2) < 0.7


def test_texts_from_sheet_dir(tmp_path):
    import json
    row = {"chain_id": "A_001", "hop": 2, "root_text": "R", "parent_text": "P", "child_text": "C"}
    (tmp_path / "hops.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert _texts(sheet_dir=str(tmp_path)) == {("A_001", 2): ("R", "P", "C")}
