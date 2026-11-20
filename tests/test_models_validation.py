"""Model, nested tuning, walk-forward, and forecast metric tests."""

import numpy as np
import pandas as pd
import pytest

from srp.config import ModelConfig, ValidationConfig
from srp.events.bus import EventBus, EventEmitter
from srp.models.base import BaseModel
from srp.models.factory import make_model
from srp.validation.metrics import classification_metrics, prediction_metrics
from srp.validation.tuning import tune_random_forest
from srp.validation.walk_forward import iter_walk_forward_folds, walk_forward_predict


def _dataset(n: int = 100, seed: int = 7) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-02", periods=n)
    x = pd.DataFrame(
        {"ret_lag_1": rng.normal(size=n), "feature_x": rng.normal(size=n)}, index=index
    )
    returns = pd.Series(0.001 * x["ret_lag_1"].to_numpy() + rng.normal(0, 0.01, n), index=index)
    labels = (returns > 0).astype(int)
    return x, labels, returns


def test_zero_mean_and_momentum_baselines() -> None:
    x, y_class, returns = _dataset(60)
    regression = make_model(ModelConfig(name="zero", task="regression")).fit(
        x.iloc[:40], returns.iloc[:40]
    )
    assert np.all(regression.predict(x.iloc[40:]) == 0)
    mean_model = make_model(ModelConfig(name="mean", task="regression")).fit(
        x.iloc[:40], returns.iloc[:40]
    )
    assert np.allclose(mean_model.predict(x.iloc[40:]), returns.iloc[:40].mean())
    momentum = make_model(ModelConfig(name="momentum", task="classification"))
    momentum.fit(x.iloc[:40], y_class.iloc[:40])
    assert np.array_equal(
        momentum.predict(x.iloc[40:]), (x.iloc[40:]["ret_lag_1"].to_numpy() > 0).astype(int)
    )


def test_ridge_logistic_and_feature_importance() -> None:
    x, y_class, returns = _dataset(80)
    ridge = make_model(ModelConfig(name="ridge")).fit(x.iloc[:60], returns.iloc[:60])
    logistic = make_model(ModelConfig(name="logistic", task="classification")).fit(
        x.iloc[:60], y_class.iloc[:60]
    )
    assert len(ridge.predict(x.iloc[60:])) == 20
    assert logistic.predict_proba(x.iloc[60:]).shape == (20, 2)
    assert set(logistic.feature_importance().index) == set(x.columns)


def test_scaler_is_fit_on_training_window_only() -> None:
    x, _, returns = _dataset(70)
    train = x.iloc[:50]
    test = x.iloc[50:].copy()
    test.iloc[-1, 0] = 1e9
    model = make_model(ModelConfig(name="ridge")).fit(train, returns.iloc[:50])
    scaler = model.estimator.named_steps["standardscaler"]
    np.testing.assert_allclose(scaler.mean_, train.mean().to_numpy())
    assert scaler.mean_[0] < 1e6


def test_random_forest_regression_classification_importance_and_roundtrip(tmp_path) -> None:
    x, y_class, returns = _dataset(70)
    settings = ModelConfig(n_estimators=10, max_depth=3, min_samples_leaf=2)
    model = make_model(settings).fit(x.iloc[:50], returns.iloc[:50])
    prediction = model.predict(x.iloc[50:])
    assert prediction.shape == (20,)
    assert set(model.feature_importance().index) == set(x.columns)
    path = model.save(tmp_path / "forest.joblib")
    restored = BaseModel.load(path)
    np.testing.assert_array_equal(restored.predict(x.iloc[50:]), prediction)
    classifier = make_model(settings.model_copy(update={"task": "classification"})).fit(
        x.iloc[:50], y_class.iloc[:50]
    )
    assert classifier.predict_proba(x.iloc[50:]).shape == (20, 2)


def test_lstm_path_runs_with_train_only_transform_and_sequences() -> None:
    import pytest

    pytest.importorskip("torch", reason="install the lstm extra to exercise the LSTM model")
    x, y_class, _ = _dataset(80)
    config = ModelConfig(
        name="lstm",
        task="classification",
        lstm_window=5,
        lstm_hidden_size=4,
        lstm_epochs=2,
        lstm_batch_size=16,
        random_seed=9,
    )
    model = make_model(config).fit(x.iloc[:60], y_class.iloc[:60])
    context = x.iloc[55:60]
    probability = model.predict_proba(x.iloc[60:70], context)
    assert probability.shape == (10, 2)
    assert np.allclose(probability.sum(axis=1), 1)
    assert len(model.feature_importance()) == x.shape[1]


def test_expanding_and_rolling_splits_respect_gap_and_refit_frequency() -> None:
    expanding = iter_walk_forward_folds(
        40, initial_train_size=20, test_size=8, refit_frequency=4, embargo=2
    )
    assert len(expanding) == 5
    for fold in expanding:
        assert fold.train_indices.max() + 2 < fold.test_indices.min()
        assert len(fold.test_indices) <= 4
    rolling = iter_walk_forward_folds(
        40,
        initial_train_size=20,
        test_size=5,
        refit_frequency=5,
        embargo=1,
        mode="rolling",
        rolling_window=20,
    )
    assert all(len(fold.train_indices) <= 20 for fold in rolling)


def test_walk_forward_predictions_are_oos_and_emit_same_values() -> None:
    x, _, returns = _dataset(140)
    config = ModelConfig(name="ridge", task="regression")
    validation = ValidationConfig(initial_train_size=100, test_size=9, refit_frequency=9, embargo=2)
    labels = returns.copy()
    plain = walk_forward_predict(x, labels, returns, config, validation, ticker="AAPL")
    bus = EventBus()
    emitter = EventEmitter(bus, "same-run")
    observed = walk_forward_predict(
        x, labels, returns, config, validation, ticker="AAPL", events=emitter
    )
    bus.close()
    pd.testing.assert_frame_equal(plain.predictions, observed.predictions)
    assert plain.predictions.index.min() > x.index[validation.initial_train_size]
    assert len(plain.predictions) == 140 - 100 - 2
    assert plain.model_fits == len(plain.fold_metrics)
    assert plain.predictions["fold"].nunique() == plain.model_fits
    assert plain.predictions["benchmark_mean"].iloc[0] == pytest.approx(returns.iloc[:102].mean())
    assert plain.predictions["benchmark_mean"].iloc[1] == pytest.approx(returns.iloc[:103].mean())


def test_classification_walk_forward_and_inner_tuning() -> None:
    x, labels, returns = _dataset(160)
    config = ModelConfig(name="logistic", task="classification")
    validation = ValidationConfig(
        initial_train_size=100, test_size=10, refit_frequency=10, embargo=1
    )
    result = walk_forward_predict(x, labels, returns, config, validation)
    assert result.predictions["probability_up"].between(0, 1).all()
    assert all("classification_accuracy" in row for row in result.fold_metrics)
    assert all("log_loss" in row for row in result.fold_metrics)
    tuning_x, tuning_y, _ = _dataset(80)
    best, candidates = tune_random_forest(
        tuning_x.iloc[:65], tuning_y.iloc[:65], task="classification", inner_splits=2, embargo=2
    )
    assert candidates == 16
    assert set(best) == {"n_estimators", "max_depth", "min_samples_leaf", "max_features"}


def test_prediction_metrics_against_hand_computed_values() -> None:
    actual = np.array([1.0, -1.0, 1.0, -1.0])
    predictions = np.array([0.5, -0.5, -0.5, -0.5])
    benchmark = np.zeros(4)
    result = prediction_metrics(actual, predictions, benchmark)
    assert result["n"] == 4
    assert result["directional_accuracy"] == pytest.approx(0.75)
    assert result["rmse"] == pytest.approx(np.sqrt(0.75))
    assert result["zero_baseline_rmse"] == pytest.approx(1.0)
    assert result["r2_oos_ct"] == pytest.approx(0.25)


def test_classification_metrics_use_probabilities_and_binary_labels() -> None:
    result = classification_metrics([1, 0, 1, 0], [0.8, 0.3, 0.6, 0.7])
    assert result["classification_accuracy"] == pytest.approx(0.75)
    assert result["balanced_accuracy"] == pytest.approx(0.75)
    assert result["brier_score"] == pytest.approx((0.2**2 + 0.3**2 + 0.4**2 + 0.7**2) / 4)
    assert result["roc_auc"] == pytest.approx(0.75)
