import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from dlc_a1.data import normalise_label, parse_timestamps
from dlc_a1.errors import nearest_train_neighbours
from dlc_a1.evaluate import evaluate, select_threshold, threshold_sweep
from dlc_a1.experiments import consistent_under_stretch, make_arrays, stretch_time
from dlc_a1.features import (
    DUPLICATES,
    FINGERPRINTS,
    RATE_FEATURES,
    TIME_FEATURES,
    make_preprocessor,
    to_model_matrix,
)
from dlc_a1.mlp import FlowMLP, MLPConfig, predict_proba, train_mlp


def test_timestamps_restore_afternoon_hours():
    parsed = parse_timestamps(pd.Series(["7/7/2017 3:30", "03/07/2017 08:55:58", "5/7/2017 12:10"]))
    assert parsed.tolist() == [
        pd.Timestamp("2017-07-07 15:30"),
        pd.Timestamp("2017-07-03 08:55:58"),
        pd.Timestamp("2017-07-05 12:10"),
    ]


def test_web_attack_label_is_repaired():
    labels = normalise_label(pd.Series(["Web Attack \x96 XSS", "Web Attack \ufffd Brute Force", " BENIGN "]))
    assert labels.astype(str).tolist() == ["Web Attack - XSS", "Web Attack - Brute Force", "BENIGN"]


def test_impossible_values_become_nan():
    frame = pd.DataFrame({"a": [1.0, np.inf, -np.inf], "b": [-1.0, 0.0, np.nan]})
    assert np.isnan(to_model_matrix(frame, ["a", "b"])).tolist() == [
        [False, True],
        [True, False],
        [True, True],
    ]


def test_preprocessing_is_fitted_on_train_only():
    rng = np.random.default_rng(0)
    x = rng.exponential(size=(300, 4)).astype(np.float32)
    x[5, 0] = np.nan
    y = np.arange(300) % 2
    train, val = np.arange(200), np.arange(200, 300)
    before = make_arrays(x, y, train, val).x_train
    x[val] *= 1000  # a change outside Train must not move the Train statistics
    after = make_arrays(x, y, train, val).x_train
    np.testing.assert_array_equal(before, after)
    np.testing.assert_allclose(after.mean(axis=0), 0, atol=1e-4)


def test_preprocessor_imputes_with_train_median():
    fitted = make_preprocessor(1).fit(np.array([[1.0], [3.0], [100.0]]))
    assert fitted.named_transformers_["columns_0"].named_steps["impute"].statistics_ == [3.0]


def test_block_preprocessing_equals_one_pipeline():
    x = np.random.default_rng(5).exponential(size=(50, 19))
    expected = make_pipeline(FunctionTransformer(np.log1p), StandardScaler()).fit_transform(x)
    np.testing.assert_allclose(make_preprocessor(19).fit_transform(x), expected)


def test_threshold_respects_fpr_budget_and_is_best():
    rng = np.random.default_rng(1)
    y = (rng.random(20_000) < 0.2).astype(int)
    score = 1 / (1 + np.exp(-(rng.normal(size=y.size) + 2.5 * y)))
    for budget in (0.001, 0.01, 0.05):
        threshold = select_threshold(y, score, budget)
        result = evaluate(y, score, threshold)
        assert result["FPR"] <= budget
        rivals = [
            t for t in np.quantile(score, np.linspace(0.5, 1, 60)) if evaluate(y, score, t)["FPR"] <= budget
        ]
        assert f1_score(y, score >= threshold) >= max(f1_score(y, score >= t) for t in rivals) - 1e-3


def test_sweep_matches_direct_evaluation():
    rng = np.random.default_rng(2)
    y, score = rng.integers(0, 2, 500), rng.random(500).round(2)
    row = threshold_sweep(y, score, 50).iloc[20]
    direct = evaluate(y, score, row["threshold"])
    assert row["recall"] == pytest.approx(direct["Recall"])
    assert row["fpr"] == pytest.approx(direct["FPR"])


def test_time_stretch_keeps_rate_times_duration():
    names = [*TIME_FEATURES, *RATE_FEATURES, "Total Fwd Packets"]
    x = np.random.default_rng(3).random((5, len(names)), dtype=np.float32)
    out = stretch_time(x, names, 4.0)
    duration, rate = names.index("Flow Duration"), names.index("Flow Bytes/s")
    np.testing.assert_allclose(out[:, duration] * out[:, rate], x[:, duration] * x[:, rate], rtol=1e-5)
    np.testing.assert_array_equal(out[:, -1], x[:, -1])


def test_feature_groups_do_not_conflict():
    kept_groups = {*TIME_FEATURES, *RATE_FEATURES}
    assert not kept_groups & set(DUPLICATES)
    assert not kept_groups & set(FINGERPRINTS)


@pytest.mark.parametrize("loss", ["weighted_bce", "focal"])
def test_mlp_learns_and_restores_best_epoch(loss):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(4000, 6)).astype(np.float32)
    y = (x[:, 0] * x[:, 1] > 0.8).astype(np.int8)
    config = MLPConfig(
        width=32, bottleneck=8, blocks=2, loss=loss, lr=1e-2, batch_size=256, max_epochs=8, patience=3
    )
    model, log = train_mlp(x[:3000], y[:3000], x[3000:], y[3000:], config, 0, torch.device("cpu"))
    score = predict_proba(model, x[3000:])
    assert evaluate(y[3000:], score, 0.5)["PR-AUC"] == pytest.approx(log["val_pr_auc"], abs=1e-6)
    assert log["val_pr_auc"] == max(e["val_pr_auc"] for e in log["history"]) > 0.8


def test_residual_flag_changes_the_forward_pass_only():
    plain = FlowMLP(5, MLPConfig(residual=False))
    skip = FlowMLP(5, MLPConfig(residual=True))
    assert sum(p.numel() for p in plain.parameters()) == sum(p.numel() for p in skip.parameters())


def test_stretchable_flows_stay_below_exporter_limits():
    names = ["Flow IAT Max", "Flow Duration"]
    x = np.array([[1e6, 20e6], [2e6, 20e6], [1e6, 40e6], [np.nan, 1e6]], dtype=np.float32)
    assert consistent_under_stretch(x, names, 4.0).tolist() == [True, False, False, False]


def test_confident_scores_keep_their_order():
    model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False), torch.nn.Flatten(0))
    torch.nn.init.constant_(model[0].weight, 1.0)
    score = predict_proba(model, np.array([[18.0], [20.0], [25.0]], dtype=np.float32))
    assert np.all(np.diff(score) > 0)


def test_nearest_neighbour_distance_is_zero_for_a_copy():
    x = np.random.default_rng(6).normal(size=(500, 55)).astype(np.float32)
    labels = np.array(["BENIGN"] * 250 + ["Bot"] * 250)
    found = nearest_train_neighbours(x[[3, 400]], x, labels, k=1)
    assert found["nearest distance"].tolist() == [0.0, 0.0]
    assert found["top label"].tolist() == ["BENIGN", "Bot"]
