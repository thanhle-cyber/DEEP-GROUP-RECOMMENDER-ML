"""Tests for the GUI's pure-logic helpers (no Tk window is created)."""

from __future__ import annotations

import numpy as np
import pytest

from predict_gui import GroupPredictor, parse_user_ids, report_text
from src import pipeline
from src.models.checkpoint import save_checkpoint


def test_parse_user_ids_accepts_commas_spaces_semicolons():
    assert parse_user_ids("1, 2 3;4") == [1, 2, 3, 4]
    assert parse_user_ids("7") == [7]
    assert parse_user_ids("5 5 6") == [5, 6]  # duplicates collapse


@pytest.mark.parametrize("text", ["", "abc", "0", "-3"])
def test_parse_user_ids_rejects_bad_input(text):
    with pytest.raises(ValueError):
        parse_user_ids(text)


@pytest.fixture
def group_ckpt(tiny_config, tiny_data, tmp_path):
    model = pipeline.new_group_model(tiny_config, tiny_data, "gmf")
    return save_checkpoint(
        tmp_path / "ggmf_mean.pt", model, model_type="ggmf", stage="group",
        arch=pipeline.arch_dict(tiny_config, tiny_data, group=True),
        data_meta=pipeline.data_meta(tiny_config, tiny_data),
        train_meta={"target": "mean"},
    )


def test_predictor_maps_one_based_ids(group_ckpt, tiny_data):
    pred = GroupPredictor(group_ckpt, device="cpu")
    assert pred.user_indices([1, 2, 3]) == [0, 1, 2]
    assert pred.item_index(1) == 0
    with pytest.raises(ValueError):
        pred.user_indices([tiny_data.n_users + 1])
    with pytest.raises(ValueError):
        pred.item_index(0)


def test_predictor_item_and_top_n(group_ckpt):
    pred = GroupPredictor(group_ckpt, device="cpu")
    value = pred.predict_item([1, 2, 3], 4)
    assert np.isfinite(value)
    indiv = pred.individual_predictions([1, 2, 3], 4)
    assert len(indiv) == 3 and all(np.isfinite(v) for v in indiv)
    top = pred.top_n([1, 2, 3], 5)
    assert len(top) == 5
    assert all(1 <= iid <= pred.n_items for iid, _ in top)
    scores = [s for _, s in top]
    assert scores == sorted(scores, reverse=True)


def test_report_text_contains_expected_sections(group_ckpt):
    pred = GroupPredictor(group_ckpt, device="cpu")
    text = report_text(pred, [1, 2], item_id=3, top_n=3)
    assert "GROUP PREDICTION" in text
    assert "member predictions" in text
    assert "Top-3" in text
    assert "median" in text


def test_individual_checkpoint_becomes_a_baseline(tiny_config, tiny_data, tmp_path):
    model = pipeline.new_backbone(tiny_config, tiny_data, "ncf")
    ckpt = save_checkpoint(
        tmp_path / "ncf.pt", model, model_type="ncf", stage="individual",
        arch=pipeline.arch_dict(tiny_config, tiny_data),
        data_meta=pipeline.data_meta(tiny_config, tiny_data),
    )
    for variant in ("ipa", "mo_avg"):
        pred = GroupPredictor(ckpt, device="cpu", aggregation=variant)
        assert pred.is_individual
        assert pred.describe()["aggregation"] == variant
        assert np.isfinite(pred.predict_item([1, 2, 3], 2))
