"""Leakage and metric checks for the new fixed-split protocol, without model downloads."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

from rumor_tracer.eval.fixed_split import (LABELS, decisions, evaluate, fit_thresholds,
                                           load_fixed_data, targets, paired_context_comparison)
from rumor_tracer.models.message_baselines import MessageLogReg, input_pair

ROOT = Path(__file__).resolve().parents[1]


def test_exported_label_change_is_rejected(tmp_path):
    shutil.copytree(ROOT / "data/sheet", tmp_path / "data/sheet")
    shutil.copytree(ROOT / "data/splits", tmp_path / "data/splits")
    path = tmp_path / "data/splits/dev.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["labels"][LABELS[0]] ^= 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from"):
        load_fixed_data(tmp_path)


def test_thresholds_are_frozen_when_test_labels_change():
    dev_y = np.tile([[0] * 6, [1] * 6], (5, 1))
    dev_scores = dev_y * .6 + .2
    thresholds = fit_thresholds(dev_scores, dev_y)
    test_scores = np.array([[.1, .9, .1, .9, .1, .9], [.9, .1, .9, .1, .9, .1]])
    before = decisions(test_scores, thresholds)
    for y in (np.zeros((2, 6)), np.ones((2, 6))):
        rows = [{"seed_id": "one", "labels": dict(zip(LABELS, row.astype(int)))} for row in y]
        evaluate(rows, test_scores, thresholds, bootstrap=0)
        np.testing.assert_array_equal(decisions(test_scores, thresholds), before)
    assert thresholds == fit_thresholds(dev_scores, dev_y)


def test_missing_contradictions_do_not_get_fake_six_flag_scores():
    data, _ = load_fixed_data(ROOT)
    rows = data["dev"]
    y = targets(rows)
    scores = y * .8 + .1
    scores[:, [0, 3]] = np.nan
    thresholds = fit_thresholds(scores, y)
    result = evaluate(rows, scores, thresholds, bootstrap=50)
    assert result["macro_f1_six"] is None
    assert result["macro_f1_common_four"] == 1.
    assert not result["per_flag"]["parent_contradiction"]["supported"]
    assert result["per_flag"]["parent_contradiction"]["f1"] is None


def test_metrics_match_independent_sklearn_f1():
    data, _ = load_fixed_data(ROOT)
    rows = data["dev"]
    scores = np.random.default_rng(3).uniform(size=(len(rows), 6))
    result = evaluate(rows, scores, [.5] * 6, bootstrap=0)
    assert result["macro_f1_six"] == pytest.approx(f1_score(targets(rows), scores >= .5, average="macro", zero_division=0))


def test_input_conditions_cannot_see_hidden_reference():
    row = {"child_text": "CURRENT", "parent_text": "PREVIOUS", "root_text": "ORIGINAL"}
    assert "ORIGINAL" not in str(input_pair(row, "parent"))
    assert "PREVIOUS" not in str(input_pair(row, "root"))
    assert all(word in str(input_pair(row, "both")) for word in row.values())


def test_message_classifier_vocabulary_fits_train_only():
    data, _ = load_fixed_data(ROOT)
    train = data["train"]
    model = MessageLogReg("tfidf", 13).fit(train, targets(train), "parent")
    assert model.predict(data["dev"]).shape == (100, 6)
    before = dict(model.vectorizer.vocabulary_)
    sentinel = {**data["dev"][0], "child_text": "uniquedevtokenxyz", "parent_text": "uniquedevtokenxyz"}
    model.predict([sentinel])
    assert before == model.vectorizer.vocabulary_
    assert "uniquedevtokenxyz" not in before


def test_paired_comparison_of_identical_predictions_is_exactly_zero():
    data, _ = load_fixed_data(ROOT)
    rows = [r for r in data["dev"] if r["hop"] > 1]
    pred = np.random.default_rng(7).integers(0, 2, size=(len(rows), 6))
    result = paired_context_comparison(rows, [pred, pred], [pred, pred], (0, 1, 2), bootstrap=100)
    assert result["difference"] == 0
    assert result["difference_ci95"] == [0, 0]
    assert result["passages"] == 10


def test_test_stage_is_blocked_until_every_model_has_fixed_settings(tmp_path, monkeypatch):
    from rumor_tracer.models import fixed_split as runner
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    def fake_fit(model, context, seed, config, data, folder):
        runner.write_json(folder / "fit_complete.json", {"placeholder": True})
    monkeypatch.setattr(runner, "fit_one", fake_fit)
    runner.main(["fit", "--run", "guard", "--only-model", "tfidf_message_lr"])
    with pytest.raises(ValueError, match="All configured fits/settings"):
        runner.main(["test", "--run", "guard", "--only-model", "tfidf_message_lr"])
    assert not (tmp_path / "guard/test_started.json").exists()
    assert not list((tmp_path / "guard").rglob("preds_test.jsonl"))
