"""AlignScore wrapper logic, offline: the network is replaced by a fake that returns known 3-way probabilities."""
import os

import numpy as np
import pytest

from rt_baselines.alignscore import AlignScoreBaseline, _chunks
from rt_baselines.schema import item_from_dict


class FakeAlign(AlignScoreBaseline):
    """P = [aligned, not stated, contradicted] decided by simple rules on the hypothesis text."""

    def _pair_probs(self, pairs):
        out = []
        for prem, hyp in pairs:
            if "CONTRA" in hyp:
                out.append([0.05, 0.15, 0.80])
            elif hyp.strip(" .") and hyp.strip(" .") in prem:
                out.append([0.90, 0.08, 0.02])
            else:
                out.append([0.10, 0.85, 0.05])
        return np.array(out)


def test_chunks_follow_alignscore():
    short = "One. Two. Three."
    assert _chunks(short) == [short]                       # under 350 words: one chunk
    long = " ".join(f"Sentence number {i} has five words." for i in range(150))   # 750 words
    chunks = _chunks(long)
    assert len(chunks) == 3 and all(len(c.split()) <= 350 for c in chunks)


def test_mapping_and_aggregation():
    m = FakeAlign(size="base")
    p = m.probs(["Alpha rose. Beta fell."], ["Alpha rose. CONTRA beta rose."])[0]
    # per hypothesis sentence: best chunk by P(aligned), then the mean over its 2 sentences
    assert np.allclose(p, np.mean([[0.90, 0.08, 0.02], [0.05, 0.15, 0.80]], axis=0))
    it = item_from_dict({"seed_id": "s", "chain_id": "c", "hop": 2, "chain_type": "ai_ai",
                         "root_text": "Alpha rose. Beta fell.", "parent_text": "Alpha rose. Beta fell.",
                         "child_text": "Alpha rose. CONTRA beta rose. Gamma joined."})
    rec = m.predict([it], "both")[0]
    c1, c2, c3 = rec["claims"]
    assert c1["parent"]["contradiction"] == 0.02 and c1["parent"]["support"] == 0.9
    assert c2["parent"]["contradiction"] == 0.8                   # P(contradicted)
    assert c3["root"]["unsupported_addition"] == 0.85             # P(not stated)
    om = {o["reference_claim"]: o["omitted"] for o in rec["omissions"] if o["reference_type"] == "root"}
    assert om["Alpha rose."] == pytest.approx(0.10) and om["Beta fell."] == pytest.approx(0.90)   # 1 - P(aligned)
    assert rec["decision_thresholds"]["parent_contradiction"] == 0.5


def test_bad_size():
    with pytest.raises(ValueError):
        AlignScoreBaseline(size="huge")


@pytest.mark.skipif(not os.environ.get("RT_TEST_ALIGNSCORE"), reason="set RT_TEST_ALIGNSCORE=base to download the 2 GB checkpoint")
def test_real_alignscore():
    m = AlignScoreBaseline(size=os.environ["RT_TEST_ALIGNSCORE"], batch_size=8)
    ref = "Taiwan is the UK's sixth-largest trading partner, with trade reaching £8.9 billion in 2025."
    p = m.probs([ref] * 3, [ref, ref.replace("£8.9 billion", "£3.2 billion"),
                            "Taiwan and the UK will sign a free trade deal in 2027."])
    assert p[0, 0] > 0.8                      # identical -> aligned
    assert p[1, 2] > p[1, 0]                  # changed number -> contradicted beats aligned
    assert p[2, 0] < 0.5                      # unsupported new fact -> not aligned
