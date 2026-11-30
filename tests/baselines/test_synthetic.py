import random

from rt_baselines import synthetic as S
from rt_baselines.schema import LABELS


def test_edits_change_the_text():
    rng = random.Random(3)
    t = "The scheme will cost £8.9bn by 2026 and help 1,200 people in March."
    for fn in (S.edit_number, S.edit_month, S.edit_negation):
        new = fn(t, rng)
        assert new and new != t
    assert S.edit_negation("It will not open.", rng) == "It will open."
    assert S.edit_number("COVID-19 rules ended on the 1st.", rng) is None   # no editable number


def test_year_edit_stays_a_year():
    rng = random.Random(0)
    for _ in range(20):
        new = S.edit_number("It opened in 2026.", rng)
        year = int(new.split()[-1].rstrip("."))
        assert 2023 <= year <= 2029 and year != 2026


def test_entities_skip_sentence_starts():
    ents = S.entities("Officials met in Leeds. The Department for Education agreed with Lord Sarwar.")
    assert "Leeds" in ents and "Department for Education" in ents and "Lord Sarwar" in ents
    assert "Officials" not in ents


def test_antonym_and_rewording_rules():
    rng = random.Random(1)
    assert S.edit_antonym("Applications increased by 20%.", rng) == "Applications decreased by 20%."
    assert S.edit_antonym("Rose sharply.", rng) == "Fell sharply."
    assert S.edit_antonym("No opposite word here.", rng) is None
    # "around" -> "about" only before a number, never "around the world" -> "about the world"
    for _ in range(20):
        assert "about the world" not in S.paraphrase("Teams around the world helped around 500 people.", rng)


def test_entity_pool_drops_one_off_single_words(seeds):
    pool = S.entity_pool(seeds)
    assert "Taiwan" in pool and "Reactor" not in pool


def test_added_text_comes_from_donors_not_templates(seeds):
    donors = S.load_donors(part="train")
    eval_donors = S.load_donors(part="eval")
    assert donors and eval_donors and not set(donors) & set(eval_donors)
    items, gold = S.make_dataset(seeds[:15], chains_per_seed=3, seed=4, donors=donors)
    template_bits = ("new jobs expected", "first move of its kind", "A further review is planned",
                     "people are expected to benefit", "following a review that began")
    added = [g["child_claim"] for g in gold if g["row_type"] == "child_claim" and g["labels"]["parent_addition"]]
    assert added
    assert not any(bit in text for text in added for bit in template_bits)
    stems = [d.rstrip(".!? ")[1:] for d in donors]          # ignore the first letter (it may be lower-cased)
    assert all(any(stem in text for stem in stems) for text in added)


def test_deterministic(seeds):
    a = S.make_dataset(seeds[:3], chains_per_seed=2, seed=7)
    b = S.make_dataset(seeds[:3], chains_per_seed=2, seed=7)
    assert [it.child_text for it in a[0]] == [it.child_text for it in b[0]]
    assert a[1] == b[1]


def test_label_invariants(seeds):
    items, gold = S.make_dataset(seeds[:20], chains_per_seed=3, seed=11, donors=S.load_donors(part="train"))
    claims = [g for g in gold if g["row_type"] == "child_claim"]
    assert all(set(g["labels"]) == set(LABELS) for g in claims)
    # Hop 1: the parent IS the root, so every parent label equals its root label.
    for g in claims:
        if g["hop"] == 1:
            lab = g["labels"]
            assert lab["parent_contradiction"] == lab["root_contradiction"], g
            assert lab["parent_addition"] == lab["root_addition"], g
    # Later hops must contain both kinds of disagreement, or the root reference would add nothing.
    later = [g["labels"] for g in claims if g["hop"] > 1]
    inherited = sum(l["root_contradiction"] and not l["parent_contradiction"] for l in later)
    reverted = sum(l["parent_contradiction"] and not l["root_contradiction"] for l in later)
    assert inherited > 0 and reverted > 0
    # Every label occurs.
    for k in LABELS:
        assert sum(g["labels"][k] for g in claims) > 0


def test_reverted_claims_match_the_root(seeds):
    items, gold = S.make_dataset(seeds[:20], chains_per_seed=3, seed=11)
    root_texts = {it.chain_id: {c.text for c in it.root_claims} for it in items}
    for g in gold:
        if g["row_type"] == "child_claim" and g["labels"]["parent_contradiction"] and not g["labels"]["root_contradiction"] \
                and not g["labels"]["root_addition"]:
            assert g["child_claim"] in root_texts[g["chain_id"]]


def test_omission_rows(seeds):
    items, gold = S.make_dataset(seeds[:10], chains_per_seed=2, seed=5)
    by_hop = {(it.chain_id, it.hop): it for it in items}
    for g in gold:
        if g["row_type"] == "reference_claim" and g["reference_type"] == "parent" and g["labels"]["omitted"]:
            it = by_hop[(g["chain_id"], g["hop"])]
            assert g["reference_claim"] not in [c.text for c in it.child_claims]
