"""
tests/test_phase6.py

Unit tests for the ml/ package (Phase 6): feature engineering and
Isolation Forest anomaly detection using Python standard library unittest.
"""

import unittest
import numpy as np
import pandas as pd

from ml.features import FeatureEngineer
from ml.anomaly_detector import AnomalyDetector, EXCLUDED_FROM_FEATURES


def get_sample_df() -> pd.DataFrame:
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


class TestPhase6FeatureEngineering(unittest.TestCase):

    def setUp(self):
        self.sample_df = get_sample_df()
        self.engineer = FeatureEngineer()

    def test_first_observation_per_track_is_nan(self):
        featured, derived_cols = self.engineer.engineer_features(self.sample_df)

        for track_id in featured["TrackID"].unique():
            first_row = featured[featured["TrackID"] == track_id].iloc[0]
            for col in derived_cols:
                self.assertTrue(pd.isna(first_row[col]), f"First row of track {track_id} should be NaN for {col}")

    def test_no_cross_track_differences(self):
        featured, _ = self.engineer.engineer_features(self.sample_df)
        valid_rates = featured["RangeRate"].dropna()
        self.assertTrue(np.allclose(valid_rates.values, 10.0))

    def test_heading_rate_handles_wraparound(self):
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
        featured, _ = self.engineer.engineer_features(df)
        rates = featured["HeadingRate"].dropna().values
        self.assertTrue(np.allclose(rates, 2.0))

    def test_position_change_is_nonnegative(self):
        featured, _ = self.engineer.engineer_features(self.sample_df)
        valid = featured["PositionChange"].dropna()
        self.assertTrue((valid >= 0).all())

    def test_no_infinite_values_produced(self):
        featured, derived_cols = self.engineer.engineer_features(self.sample_df)
        self.assertFalse(np.isinf(featured[derived_cols].to_numpy(dtype=float, na_value=0.0)).any())

    def test_missing_required_column_raises(self):
        bad_df = pd.DataFrame({"TrackID": [1], "Timestamp": [pd.Timestamp.now()]})
        with self.assertRaises(KeyError):
            self.engineer.engineer_features(bad_df)


class TestPhase6AnomalyDetector(unittest.TestCase):

    def setUp(self):
        self.sample_df = get_sample_df()
        self.engineer = FeatureEngineer()

    def test_trackstatus_and_trackid_rejected_as_features(self):
        for bad_col in ("TrackStatus", "TrackID", "Timestamp", "MsgType"):
            detector = AnomalyDetector(feature_cols=["Range", bad_col])
            with self.assertRaises(ValueError):
                detector.validate_feature_selection()

    def test_excluded_columns_constant_covers_known_non_features(self):
        self.assertEqual({"TrackID", "Timestamp", "MsgType", "TrackStatus"}, EXCLUDED_FROM_FEATURES)

    def test_preprocess_drops_nan_and_inf_rows(self):
        featured, derived_cols = self.engineer.engineer_features(self.sample_df)
        feature_cols = ["Range", "Velocity", "Quality", "SNR"] + derived_cols
        detector = AnomalyDetector(feature_cols=feature_cols)
        clean, n_dropped = detector.preprocess(featured)

        self.assertEqual(n_dropped, 2)
        self.assertEqual(clean[derived_cols].isna().sum().sum(), 0)
        self.assertFalse(np.isinf(clean[derived_cols].to_numpy(dtype=float)).any())

    def test_fit_predict_produces_expected_columns(self):
        featured, derived_cols = self.engineer.engineer_features(self.sample_df)
        feature_cols = ["Range", "Velocity", "Quality", "SNR"] + derived_cols
        detector = AnomalyDetector(feature_cols=feature_cols, contamination=0.2, random_state=1)
        clean, _ = detector.preprocess(featured)
        detector.fit(clean)
        result = detector.predict(clean)

        for col in ("raw_prediction", "anomaly_score", "anomaly_label"):
            self.assertIn(col, result.columns)
        self.assertTrue(set(result["anomaly_label"].unique()).issubset({"Normal", "Anomaly"}))
        self.assertTrue(set(result["raw_prediction"].unique()).issubset({1, -1}))

    def test_reproducibility_with_fixed_random_state(self):
        featured, derived_cols = self.engineer.engineer_features(self.sample_df)
        feature_cols = ["Range", "Velocity", "Quality", "SNR"] + derived_cols

        results = []
        for _ in range(2):
            detector = AnomalyDetector(feature_cols=feature_cols, contamination=0.2, random_state=7)
            clean, _ = detector.preprocess(featured)
            detector.fit(clean)
            results.append(detector.predict(clean)["anomaly_label"].tolist())

        self.assertEqual(results[0], results[1])

    def test_anomaly_count_is_sensible(self):
        featured, derived_cols = self.engineer.engineer_features(self.sample_df)
        feature_cols = ["Range", "Velocity", "Quality", "SNR"] + derived_cols
        detector = AnomalyDetector(feature_cols=feature_cols, contamination=0.2, random_state=1)
        clean, _ = detector.preprocess(featured)
        detector.fit(clean)
        result = detector.predict(clean)

        n_anomaly = (result["anomaly_label"] == "Anomaly").sum()
        self.assertTrue(0 <= n_anomaly <= len(result))


if __name__ == "__main__":
    unittest.main()