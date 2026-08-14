"""
ml/features.py

Derives ML-ready behavioural features from the cleaned track-log
DataFrame. All temporal/derived features are computed STRICTLY within
each TrackID group, sorted chronologically first, so no value is ever
computed as a difference between two different tracks.

Derived features (formulas documented explicitly, matching what was
agreed with the project owner before this phase began):

    RangeRate               = (Range_t - Range_t-1) / dt_seconds
    HeadingRate              = circular_diff(Heading_t, Heading_t-1) / dt_seconds
    VelocityChange            = Velocity_t - Velocity_t-1
    UpdateRateIrregularity    = |actual_dt_seconds - reported_UpdateRate|
    PositionChange            = haversine_distance(lat_t-1, lon_t-1, lat_t, lon_t)  [meters]

Where:
    - dt_seconds is the actual elapsed time between consecutive readings
      of the SAME track (Timestamp_t - Timestamp_t-1).
    - circular_diff() handles the 359 deg -> 1 deg wraparound correctly
      (((delta + 180) % 360) - 180), unlike naive subtraction.
    - The first observation of every track has no predecessor, so all
      five derived features are NaN for that row by construction. This
      is expected (one NaN row per TrackID, e.g. 50 rows total here) and
      is handled explicitly downstream, not silently masked.

This module has no dependency on parser/, analysis/, visualization/, or
scikit-learn - it only depends on pandas/numpy, so it can be reused or
tested in isolation from the anomaly-detection model itself.
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EARTH_RADIUS_METERS = 6_371_000.0


def _haversine_distance_m(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Vectorized haversine great-circle distance in meters between two
    sets of (lat, lon) points, given in decimal degrees."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return pd.Series(EARTH_RADIUS_METERS * c, index=lat1.index)


class FeatureEngineer:
    """Computes track-wise derived features for anomaly detection.

    Usage:
        engineer = FeatureEngineer()
        featured_df, derived_cols = engineer.engineer_features(cleaned_df)
    """

    def __init__(
        self,
        id_col: str = "TrackID",
        timestamp_col: str = "Timestamp",
        range_col: str = "Range",
        heading_col: str = "Heading",
        velocity_col: str = "Velocity",
        lat_col: str = "Latitude",
        lon_col: str = "Longitude",
        update_rate_col: str = "UpdateRate",
    ) -> None:
        self.id_col = id_col
        self.timestamp_col = timestamp_col
        self.range_col = range_col
        self.heading_col = heading_col
        self.velocity_col = velocity_col
        self.lat_col = lat_col
        self.lon_col = lon_col
        self.update_rate_col = update_rate_col

    def engineer_features(self, df: pd.DataFrame) -> "tuple[pd.DataFrame, List[str]]":
        """Sort by (TrackID, Timestamp) and compute all derived features.

        Args:
            df: cleaned track-log DataFrame. Not modified in place - a
                new DataFrame is returned.

        Returns:
            (df_with_features, list_of_derived_column_names)
        """
        required = [
            self.id_col, self.timestamp_col, self.range_col, self.heading_col,
            self.velocity_col, self.lat_col, self.lon_col, self.update_rate_col,
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise KeyError(
                f"Cannot engineer features - missing required column(s): {missing}"
            )

        df = df.copy()
        if not pd.api.types.is_datetime64_any_dtype(df[self.timestamp_col]):
            df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col])

        # CRITICAL: sort by track, then time, BEFORE any diff/shift - this
        # is what guarantees every derived value is computed within a
        # single track's own history, never across two different tracks.
        df = df.sort_values([self.id_col, self.timestamp_col]).reset_index(drop=True)
        grouped = df.groupby(self.id_col, sort=False)

        dt_seconds = grouped[self.timestamp_col].diff().dt.total_seconds()

        # 1. Range Rate (m/s)
        df["RangeRate"] = grouped[self.range_col].diff() / dt_seconds

        # 2. Heading Rate (deg/s), using circular difference to handle
        #    the 359 deg -> 1 deg wraparound correctly.
        heading_prev = grouped[self.heading_col].shift(1)
        heading_diff = ((df[self.heading_col] - heading_prev + 180) % 360) - 180
        df["HeadingRate"] = heading_diff / dt_seconds

        # 3. Velocity Change (m/s) - raw delta between consecutive readings.
        df["VelocityChange"] = grouped[self.velocity_col].diff()

        # 4. Update Rate Irregularity - how far the ACTUAL observed gap
        #    between readings deviates from the REPORTED nominal
        #    UpdateRate field. Large values suggest a sensor/logging
        #    hiccup rather than a genuine physical anomaly.
        df["UpdateRateIrregularity"] = (dt_seconds - df[self.update_rate_col]).abs()

        # 5. Position Change (meters) - great-circle distance moved
        #    between consecutive readings of the same track.
        lat_prev = grouped[self.lat_col].shift(1)
        lon_prev = grouped[self.lon_col].shift(1)
        valid_prev = lat_prev.notna() & lon_prev.notna()
        position_change = pd.Series(np.nan, index=df.index)
        position_change[valid_prev] = _haversine_distance_m(
            lat_prev[valid_prev], lon_prev[valid_prev],
            df.loc[valid_prev, self.lat_col], df.loc[valid_prev, self.lon_col],
        )
        df["PositionChange"] = position_change

        derived_cols = [
            "RangeRate", "HeadingRate", "VelocityChange",
            "UpdateRateIrregularity", "PositionChange",
        ]

        n_first_obs_rows = df["RangeRate"].isna().sum()
        n_tracks = df[self.id_col].nunique()
        logger.info(
            f"Derived {len(derived_cols)} feature(s): {derived_cols}. "
            f"{n_first_obs_rows} row(s) have NaN derived features "
            f"(expected: exactly 1 per track = {n_tracks} track(s) if every "
            f"track has zero internal timestamp gaps beyond the first row)."
        )

        return df, derived_cols