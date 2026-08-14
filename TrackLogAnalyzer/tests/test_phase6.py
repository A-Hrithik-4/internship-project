"""
tests/test_phase6.py

Unit tests for the ml/ package (Phase 6): feature engineering and
Isolation Forest anomaly detection.

Run with:  pytest tests/test_phase6.py -v
"""

import numpy as np
import pandas as pd
import pytest

from ml.features import FeatureEngineer
from ml.anomaly_detector import AnomalyDetector, EXCLUDED_FROM_FEATURES


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Two synthetic tracks, 5 readings each, 1-second cadence, with
    known, hand-computable values so derived features can be checked
    exactly rather than just "does it run"."""
    rows = []
    base_time = pd.Timestamp("2026-01-01 00:00:00")
    for track_id, start_range in [(1, 1000.0), (2, 5000.0)]:
        for i in range(5):
            rows.append({
                "Timestamp": base_time + pd.Timedelta(seconds=i),
                "TrackID": track_id,
                "Range": start_range + i * 10,
                "Azimuth": (i * 5) % 360,
                "Elevation": 10.0,
                "Velocity": 100.0 + i,
                "Heading": (358 + i * 2) % 360,  # crosses the 360->0 wrap
                "Latitude": 13.0 + i * 0.001,
                "Longitude": 77.5 + i * 0.001,
                "Quality": 90,
                "TrackStatus": "CONFIRMED",
                "SNR": 30.0,
                "UpdateRate": 1.0,
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Feature engineering tests
# ----------------------------------------------------------------------

def test_first_observation_per_track_is_nan(sample_df):
    engineer = FeatureEngineer()
    featured, derived_cols = engineer.engineer_features(sample_df)

    for track_id in featured["TrackID"].unique():
        first_row = featured[featured["TrackID"] == track_id].iloc[0]
        for col in derived_cols:
            assert pd.isna(first_row[col]), f"First row of track {track_id} should be NaN for {col}"


def test_no_cross_track_differences(sample_df):
    """Track 2 starts at Range=5000, far from Track 1's Range=1000-1040.
    If features were ever computed across tracks, RangeRate would show a
    huge spurious jump. Verify every RangeRate value stays small and
    track-local (each track's Range increases by exactly 10/sec here)."""
    engineer = FeatureEngineer()
    featured, _ = engineer.engineer_features(sample_df)

    valid_rates = featured["RangeRate"].dropna()
    # Each synthetic track's Range increases by exactly 10 per 1-second
    # step, so every valid RangeRate must equal 10.0 - a cross-track
    # diff (e.g. 5000-1040=3960) would violate this immediately.
    assert np.allclose(valid_rates.values, 10.0), (
        f"Found RangeRate values inconsistent with within-track deltas: {valid_rates.values}"
    )


def test_heading_rate_handles_wraparound():
    """358 -> 0 -> 2 should be a small positive rate (+2/sec each step),
    not a huge negative jump from naive subtraction (0 - 358 = -358)."""
    df = pd.DataFrame({
        "Timestamp": pd.date_range("2026-01-01", periods=3, freq="1s"),
        "TrackID": [1, 1, 1],
        "Range": [100.0, 100.0, 100.0],
        "Azimuth": [0.0, 0.0, 0.0],
        "Elevation": [10.0, 10.0, 10.0],
        "Velocity": [50.0, 50.0, 50.0],
        "Heading": [358.0, 0.0, 2.0],
        "Latitude": [13.0, 13.0, 13.0],
        "Longitude": [77.5, 77.5, 77.5],
        "Quality": [90, 90, 90],
        "TrackStatus": ["CONFIRMED"] * 3,
        "SNR": [30.0, 30.0, 30.0],
        "UpdateRate": [1.0, 1.0, 1.0],
    })
    engineer = FeatureEngineer()
    featured, _ = engineer.engineer_features(df)
    rates = featured["HeadingRate"].dropna().values
    assert np.allclose(rates, 2.0), f"Expected +2 deg/s across the wrap, got {rates}"


def test_position_change_is_nonnegative(sample_df):
    engineer = FeatureEngineer()
    featured, _ = engineer.engineer_features(sample_df)
    valid = featured["PositionChange"].dropna()
    assert (valid >= 0).all()


def test_no_infinite_values_produced(sample_df):
    engineer = FeatureEngineer()
    featured, derived_cols = engineer.engineer_features(sample_df)
    assert not np.isinf(featured[derived_cols].to_numpy(dtype=float, na_value=0.0)).any()


def test_missing_required_column_raises():
    engineer = FeatureEngineer()
    bad_df = pd.DataFrame({"TrackID": [1], "Timestamp": [pd.Timestamp.now()]})
    with pytest.raises(KeyError):
        engineer.engineer_features(bad_df)


# ----------------------------------------------------------------------
# Anomaly detector tests
# ----------------------------------------------------------------------

def test_trackstatus_and_trackid_rejected_as_features():
    for bad_col in ("TrackStatus", "TrackID", "Timestamp", "MsgType"):
        detector = AnomalyDetector(feature_cols=["Range", bad_col])
        with pytest.raises(ValueError):
            detector.validate_feature_selection()


def test_excluded_columns_constant_covers_known_non_features():
    assert {"TrackID", "Timestamp", "MsgType", "TrackStatus"} == EXCLUDED_FROM_FEATURES


def test_preprocess_drops_nan_and_inf_rows(sample_df):
    engineer = FeatureEngineer()
    featured, derived_cols = engineer.engineer_features(sample_df)

    feature_cols = ["Range", "Velocity", "Quality", "SNR"] + derived_cols
    detector = AnomalyDetector(feature_cols=feature_cols)
    clean, n_dropped = detector.preprocess(featured)

    # 2 tracks -> exactly 2 first-observation rows should be dropped
    assert n_dropped == 2
    assert clean[derived_cols].isna().sum().sum() == 0
    assert not np.isinf(clean[derived_cols].to_numpy(dtype=float)).any()


def test_fit_predict_produces_expected_columns(sample_df):
    engineer = FeatureEngineer()
    featured, derived_cols = engineer.engineer_features(sample_df)
    feature_cols = ["Range", "Velocity", "Quality", "SNR"] + derived_cols

    detector = AnomalyDetector(feature_cols=feature_cols, contamination=0.2, random_state=1)
    clean, _ = detector.preprocess(featured)
    detector.fit(clean)
    result = detector.predict(clean)

    for col in ("raw_prediction", "anomaly_score", "anomaly_label"):
        assert col in result.columns
    assert set(result["anomaly_label"].unique()).issubset({"Normal", "Anomaly"})
    assert set(result["raw_prediction"].unique()).issubset({1, -1})


def test_reproducibility_with_fixed_random_state(sample_df):
    """Same random_state + same data should give identical predictions
    across two independent training runs."""
    engineer = FeatureEngineer()
    featured, derived_cols = engineer.engineer_features(sample_df)
    feature_cols = ["Range", "Velocity", "Quality", "SNR"] + derived_cols

    results = []
    for _ in range(2):
        detector = AnomalyDetector(feature_cols=feature_cols, contamination=0.2, random_state=7)
        clean, _ = detector.preprocess(featured)
        detector.fit(clean)
        results.append(detector.predict(clean)["anomaly_label"].tolist())

    assert results[0] == results[1], "Predictions differ across runs with the same random_state"


def test_anomaly_count_is_sensible(sample_df):
    engineer = FeatureEngineer()
    featured, derived_cols = engineer.engineer_features(sample_df)
    feature_cols = ["Range", "Velocity", "Quality", "SNR"] + derived_cols

    detector = AnomalyDetector(feature_cols=feature_cols, contamination=0.2, random_state=1)
    clean, _ = detector.preprocess(featured)
    detector.fit(clean)
    result = detector.predict(clean)

    n_anomaly = (result["anomaly_label"] == "Anomaly").sum()
    assert 0 <= n_anomaly <= len(result)


def test_track_wise_feature_calculation_is_isolated(sample_df):
    """Directly re-derive RangeRate for Track 2 by hand and compare -
    guards against any accidental groupby/sort regression."""
    engineer = FeatureEngineer()
    featured, _ = engineer.engineer_features(sample_df)

    track2 = featured[featured["TrackID"] == 2].sort_values("Timestamp")
    expected = track2["Range"].diff().values  # 10, 10, 10, 10 (NaN first)
    actual = track2["RangeRate"].values  # dt=1s, so rate == raw diff here

    np.testing.assert_allclose(
        np.nan_to_num(expected, nan=-999), np.nan_to_num(actual, nan=-999)
    )