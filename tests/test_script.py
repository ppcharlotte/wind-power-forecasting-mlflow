"""Tests for the Orkney wind power forecasting pipeline in script.py.

Run from the project root:
    pytest -q

The tests import script.py without running training (it is guarded by
``if __name__ == "__main__"``), so the suite is fast and needs no MLflow server.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import script  # noqa: E402
from script import (  # noqa: E402
    FEATURE_MODES,
    WindFeatureTransformer,
    WindMissingValueTransformer,
    WindPredictionPipeline,
    build_experiments,
    make_pipeline,
    read_csv_with_time_index,
)

DATA_DIR = PROJECT_ROOT / "data"
COMPASS = set(WindFeatureTransformer.directions)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def training_frame():
    """Small, fully observed training set on a 3-hour UTC grid."""
    index = pd.date_range("2022-01-01", periods=8, freq="3h", tz="UTC")
    return pd.DataFrame(
        {
            "Speed": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
            "Direction": ["N", "N", "E", "E", "S", "W", "W", "W"],
        },
        index=index,
    )


@pytest.fixture
def fitted_missing(training_frame):
    return WindMissingValueTransformer().fit(training_frame)


@pytest.fixture
def fitted_pipeline():
    """Linear pipeline fitted on synthetic data where power rises with speed."""
    rng = np.random.default_rng(0)
    n = 200
    index = pd.date_range("2022-01-01", periods=n, freq="3h", tz="UTC")
    X = pd.DataFrame(
        {
            "Speed": rng.uniform(0, 20, n),
            "Direction": rng.choice(sorted(COMPASS), n),
        },
        index=index,
    )
    y = 2.0 * X["Speed"] + rng.normal(0, 0.1, n)
    return make_pipeline(LinearRegression(), "speed_only", scale=True).fit(X, y)


def ts(text):
    return pd.Timestamp(text, tz="UTC")


def one_row(stamp, speed, direction):
    return pd.DataFrame(
        {"Speed": [speed], "Direction": [direction]}, index=[ts(stamp)]
    )


# --------------------------------------------------------------------------- #
# Data loading and data contracts
# --------------------------------------------------------------------------- #
def test_read_csv_with_time_index_sorts_and_parses(tmp_path):
    path = tmp_path / "unsorted.csv"
    path.write_text(
        "time,Speed\n"
        "2022-01-01 06:00:00+00:00,3\n"
        "2022-01-01 00:00:00+00:00,1\n"
        "2022-01-01 03:00:00+00:00,2\n"
    )
    df = read_csv_with_time_index(path)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert str(df.index.tz) == "UTC"
    assert df["Speed"].tolist() == [1, 2, 3]


requires_data = pytest.mark.skipif(
    not (DATA_DIR / "power.csv").exists(), reason="data/ folder not present"
)


@requires_data
@pytest.mark.parametrize("name", ["weather.csv", "future.csv"])
def test_weather_files_match_expected_schema(name):
    df = read_csv_with_time_index(DATA_DIR / name)
    assert {"Speed", "Direction"} <= set(df.columns)
    assert df.index.is_unique, "duplicate forecast timestamps"
    assert (df["Speed"].dropna() >= 0).all(), "negative wind speed"
    unknown = set(df["Direction"].dropna()) - COMPASS
    assert not unknown, f"unexpected direction labels: {unknown}"


@requires_data
def test_power_file_has_total_column():
    df = read_csv_with_time_index(DATA_DIR / "power.csv")
    assert "Total" in df.columns
    assert pd.api.types.is_numeric_dtype(df["Total"])


@requires_data
def test_future_forecasts_start_after_training_weather():
    weather = read_csv_with_time_index(DATA_DIR / "weather.csv")
    future = read_csv_with_time_index(DATA_DIR / "future.csv")
    assert future.index.min() > weather.index.max(), (
        "future.csv overlaps the training period"
    )


# --------------------------------------------------------------------------- #
# WindFeatureTransformer
# --------------------------------------------------------------------------- #
EXPECTED_COLUMNS = {
    "speed_only": ["Speed"],
    "speed_direction": ["Speed", "Direction_sin", "Direction_cos"],
    "wind_vector": ["Wind_x", "Wind_y"],
    "speed_and_wind_vector": ["Speed", "Wind_x", "Wind_y"],
}


def test_every_feature_mode_has_expected_columns(training_frame):
    assert set(EXPECTED_COLUMNS) == set(FEATURE_MODES)
    for mode, columns in EXPECTED_COLUMNS.items():
        out = WindFeatureTransformer(mode=mode).fit_transform(training_frame)
        assert list(out.columns) == columns
        assert out.index.equals(training_frame.index)
        assert not out.isna().any().any()


def test_compass_points_map_to_correct_angles():
    X = pd.DataFrame({"Speed": [1.0] * 4, "Direction": ["N", "E", "S", "W"]})
    out = WindFeatureTransformer(mode="speed_direction").transform(X)
    np.testing.assert_allclose(out["Direction_cos"], [1, 0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(out["Direction_sin"], [0, 1, 0, -1], atol=1e-12)


def test_wind_vector_magnitude_equals_speed(training_frame):
    out = WindFeatureTransformer(mode="wind_vector").transform(training_frame)
    np.testing.assert_allclose(
        np.hypot(out["Wind_x"], out["Wind_y"]), training_frame["Speed"]
    )


def test_direction_encoding_is_continuous_across_north():
    # NNW and NNE are 45 degrees apart; the encoding must place them close.
    X = pd.DataFrame({"Speed": [1.0, 1.0], "Direction": ["NNW", "NNE"]})
    out = WindFeatureTransformer(mode="wind_vector").transform(X)
    distance = np.hypot(*(out.iloc[0] - out.iloc[1]))
    assert distance == pytest.approx(2 * np.sin(np.deg2rad(22.5)))


# --------------------------------------------------------------------------- #
# WindMissingValueTransformer: training-statistic fallback
# --------------------------------------------------------------------------- #
def test_fit_learns_median_speed_and_modal_direction(fitted_missing):
    assert fitted_missing.speed_median_ == 9.0
    assert fitted_missing.direction_mode_ == "W"


def test_transform_fills_gaps_without_mutating_input(fitted_missing):
    X = pd.DataFrame({"Speed": [np.nan, 5.0], "Direction": ["N", np.nan]})
    original = X.copy()
    out = fitted_missing.transform(X)
    assert out["Speed"].tolist() == [9.0, 5.0]
    assert out["Direction"].tolist() == ["N", "W"]
    pd.testing.assert_frame_equal(X, original)


def test_fit_rejects_training_data_without_observations():
    X = pd.DataFrame({"Speed": [np.nan, np.nan], "Direction": [np.nan, np.nan]})
    with pytest.raises(ValueError):
        WindMissingValueTransformer().fit(X)


# --------------------------------------------------------------------------- #
# WindMissingValueTransformer: temporal filling with context
# --------------------------------------------------------------------------- #
def test_context_exact_timestamp_is_used(fitted_missing):
    X = one_row("2022-02-01 03:00", np.nan, "N")
    context = one_row("2022-02-01 03:00", 7.5, "N")
    out = fitted_missing.transform_with_context(X, context)
    assert out["Speed"].iloc[0] == 7.5


def test_speed_is_linearly_interpolated_within_12_hours(fitted_missing):
    X = one_row("2022-02-01 03:00", np.nan, "N")
    context = pd.concat([
        one_row("2022-02-01 00:00", 10.0, "N"),
        one_row("2022-02-01 06:00", 16.0, "N"),
    ])
    out = fitted_missing.transform_with_context(X, context)
    assert out["Speed"].iloc[0] == pytest.approx(13.0)


def batch_with_missing_direction():
    """Missing direction at 03:00 plus an observed row, as in a real batch."""
    return pd.concat([
        one_row("2022-02-01 03:00", 10.0, np.nan),
        one_row("2022-02-01 12:00", 10.0, "E"),
    ])


def test_direction_is_interpolated_the_short_way_round(fitted_missing):
    # NNW (337.5) -> NNE (22.5): halfway is N, not S.
    context = pd.concat([
        one_row("2022-02-01 00:00", 10.0, "NNW"),
        one_row("2022-02-01 06:00", 10.0, "NNE"),
    ])
    out = fitted_missing.transform_with_context(batch_with_missing_direction(), context)
    assert out["Direction"].iloc[0] == "N"


def test_opposite_directions_are_not_interpolated(fitted_missing):
    # N -> S is ambiguous, so the last observation is carried forward instead.
    context = pd.concat([
        one_row("2022-02-01 00:00", 10.0, "N"),
        one_row("2022-02-01 06:00", 10.0, "S"),
    ])
    out = fitted_missing.transform_with_context(batch_with_missing_direction(), context)
    assert out["Direction"].iloc[0] == "N"


def test_batch_where_every_direction_is_missing(fitted_missing):
    X = one_row("2022-02-01 03:00", 10.0, np.nan)
    context = one_row("2022-02-01 00:00", 10.0, "N")
    out = fitted_missing.transform_with_context(X, context)
    assert out["Direction"].iloc[0] == "N"


def test_gap_over_12_hours_uses_forward_fill_within_6_hours(fitted_missing):
    X = one_row("2022-02-01 03:00", np.nan, "N")
    context = pd.concat([
        one_row("2022-02-01 00:00", 10.0, "N"),
        one_row("2022-02-01 15:00", 20.0, "N"),
    ])
    out = fitted_missing.transform_with_context(X, context)
    assert out["Speed"].iloc[0] == 10.0


def test_stale_context_falls_back_to_training_median(fitted_missing):
    # Gap > 12 h and last observation > 6 h old: neither temporal rule applies.
    X = one_row("2022-02-01 09:00", np.nan, "N")
    context = pd.concat([
        one_row("2022-02-01 00:00", 10.0, "N"),
        one_row("2022-02-01 15:00", 20.0, "N"),
    ])
    out = fitted_missing.transform_with_context(X, context)
    assert out["Speed"].iloc[0] == fitted_missing.speed_median_


def test_later_observation_alone_is_never_backfilled(fitted_missing):
    # Only a donor after the timestamp exists: no backward fill (no lookahead).
    X = one_row("2022-02-01 00:00", np.nan, "N")
    context = one_row("2022-02-01 03:00", 99.0, "N")
    out = fitted_missing.transform_with_context(X, context)
    assert out["Speed"].iloc[0] == fitted_missing.speed_median_


def test_context_with_mismatched_timezone_is_rejected(fitted_missing):
    X = one_row("2022-02-01 03:00", np.nan, "N")
    naive_context = pd.DataFrame(
        {"Speed": [10.0], "Direction": ["N"]},
        index=[pd.Timestamp("2022-02-01 03:00")],
    )
    with pytest.raises(ValueError):
        fitted_missing.transform_with_context(X, naive_context)


def test_context_with_duplicate_timestamps_is_rejected(fitted_missing):
    X = one_row("2022-02-01 03:00", np.nan, "N")
    context = pd.concat([
        one_row("2022-02-01 00:00", 10.0, "N"),
        one_row("2022-02-01 00:00", 11.0, "N"),
    ])
    with pytest.raises(ValueError):
        fitted_missing.transform_with_context(X, context)


def test_non_datetime_index_uses_training_fallback(fitted_missing):
    X = pd.DataFrame({"Speed": [np.nan], "Direction": ["N"]})
    out = fitted_missing.transform_with_context(X, X)
    assert out["Speed"].iloc[0] == fitted_missing.speed_median_


# --------------------------------------------------------------------------- #
# WindPredictionPipeline
# --------------------------------------------------------------------------- #
def test_make_pipeline_adds_optional_steps():
    plain = make_pipeline(LinearRegression(), "speed_only")
    full = make_pipeline(LinearRegression(), "speed_only", polynomial=True, scale=True)
    assert list(plain.named_steps) == ["missing", "features", "model"]
    assert list(full.named_steps) == ["missing", "features", "poly", "scaler", "model"]
    assert isinstance(full, WindPredictionPipeline)


def test_prediction_keeps_row_order_and_returns_nan_when_both_missing(fitted_pipeline):
    X = pd.DataFrame({
        "Speed": [5.0, np.nan, 10.0, np.nan],
        "Direction": ["N", "E", np.nan, np.nan],
    })
    predictions = fitted_pipeline.predict(X)
    assert predictions.shape == (4,)
    assert np.isfinite(predictions[:3]).all()
    assert np.isnan(predictions[3])
    assert predictions[0] == pytest.approx(10.0, abs=0.5)
    assert predictions[2] == pytest.approx(20.0, abs=0.5)


def test_all_missing_batch_returns_all_nan(fitted_pipeline):
    X = pd.DataFrame({"Speed": [np.nan, np.nan], "Direction": [np.nan, np.nan]})
    assert np.isnan(fitted_pipeline.predict(X)).all()


def test_prediction_with_context_uses_temporal_filling(fitted_pipeline):
    X = one_row("2022-03-01 03:00", np.nan, "N")
    context = pd.concat([
        one_row("2022-03-01 00:00", 4.0, "N"),
        one_row("2022-03-01 06:00", 8.0, "N"),
    ])
    with_context = fitted_pipeline.predict(X, available_context=context)
    assert with_context[0] == pytest.approx(2.0 * 6.0, abs=0.5)


def test_pipeline_survives_clone_and_refit(fitted_pipeline, training_frame):
    # GridSearchCV clones the pipeline, so custom steps must clone cleanly.
    refit = clone(fitted_pipeline).fit(training_frame, training_frame["Speed"])
    assert isinstance(refit, WindPredictionPipeline)
    assert refit.predict(training_frame).shape == (len(training_frame),)


# --------------------------------------------------------------------------- #
# Experiment configuration
# --------------------------------------------------------------------------- #
def test_build_experiments_defines_five_models():
    experiments = build_experiments()
    assert set(experiments) == {
        "linear_regression",
        "polynomial_ridge",
        "random_forest",
        "svr_rbf",
        "gradient_boosting",
    }
    names = [e["experiment_name"] for e in experiments.values()]
    assert len(set(names)) == len(names), "experiment names must be unique"


@pytest.mark.parametrize("model_name", list(build_experiments()))
def test_search_grid_only_uses_valid_parameters(model_name):
    experiment = build_experiments()[model_name]
    valid = experiment["pipeline"].get_params()
    for key in experiment["grid"]:
        assert key in valid, f"{model_name}: unknown grid parameter {key!r}"
    assert experiment["grid"]["features__mode"] == FEATURE_MODES


def test_experiments_use_independent_model_objects():
    first, second = build_experiments(), build_experiments()
    for name in first:
        assert first[name]["pipeline"].named_steps["model"] is not (
            second[name]["pipeline"].named_steps["model"]
        )


# --------------------------------------------------------------------------- #
# Serving behaviour (MLflow pyfunc round trip)
# --------------------------------------------------------------------------- #
def test_saved_model_matches_in_memory_predictions(fitted_pipeline, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    import mlflow.sklearn

    model_path = tmp_path / "model"
    mlflow.sklearn.save_model(
        fitted_pipeline, str(model_path), serialization_format="cloudpickle"
    )
    loaded = mlflow.pyfunc.load_model(str(model_path))

    X = pd.DataFrame({
        "Speed": [15.2, np.nan, 15.2, np.nan],
        "Direction": ["SE", "SE", np.nan, np.nan],
    })
    expected = fitted_pipeline.predict(X)
    served = np.asarray(loaded.predict(X), dtype=float)
    np.testing.assert_allclose(served, expected, equal_nan=True)
    assert np.isnan(served[3])
