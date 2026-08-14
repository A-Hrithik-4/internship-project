"""
ml/anomaly_detector.py

Trains an unsupervised Isolation Forest model on engineered track-log
features and produces anomaly predictions/scores.

WHY ISOLATION FOREST (documented per project requirement):
    - The dataset has no reliable, hand-labelled ground-truth anomaly
      column. TrackStatus (CONFIRMED/COASTING/LOST) reflects the radar
      TRACKER's own internal confidence, not a verified "this reading is
      anomalous" label - so supervised learning is not appropriate here.
    - Isolation Forest is unsupervised: it learns structure purely from
      the feature distribution, requiring no labels at all.
    - It isolates points by recursively partitioning the feature space
      with random splits. Anomalies - being few and different - tend to
      require FEWER random splits to isolate than normal points, which
      is the core signal the algorithm exploits.
    - It operates directly on numerical features (exactly what this
      dataset provides: Range, Azimuth, Velocity, SNR, the derived
      rates, etc.) with no distributional assumptions (e.g. no assumed
      Gaussian shape, unlike some statistical outlier methods).
    - It is computationally efficient - O(n log n) - and scales well to
      tens of thousands of rows, which matches this project's ~50,000
      records.
    - It produces both a binary prediction (normal/anomaly) and a
      continuous anomaly score, which supports the deeper analysis
      requested in later sections of this phase.

    This does not mean Isolation Forest is claimed to be "the best"
    algorithm in some absolute sense. It is the PRIMARY selected
    algorithm because it fits the available (unlabelled) data and the
    project's stated requirements. Two brief alternatives, for context:
        - One-Class SVM: also unsupervised, but distance/kernel-based -
          it is sensitive to feature scaling and slower on larger
          datasets (roughly quadratic in the number of samples), which
          matters more as this dataset grows.
        - Local Outlier Factor (LOF): density-based, good at finding
          LOCAL anomalies within otherwise dense clusters, but is a
          transductive method by default (harder to apply to genuinely
          new/unseen data without retraining) and is more sensitive to
          the choice of neighborhood size (n_neighbors).
    Isolation Forest was chosen as a reasonable, well-documented default
    for this project's unlabelled, moderately-sized, purely-numerical
    feature set - not because the alternatives are unsuitable in general.

TrackStatus is intentionally EXCLUDED from the model's input features
throughout this module - it is only reintroduced later, in evaluation.py,
purely as a soft validation signal (see that module for details and
limitations).
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)

# Columns that must NEVER be used as behavioural ML input features,
# regardless of what else is auto-detected as numeric. TrackID is an
# identifier (not a measurement), Timestamp is raw datetime (not a
# feature in this form), and TrackStatus is explicitly excluded per the
# project's unsupervised-learning requirement.
EXCLUDED_FROM_FEATURES = {"TrackID", "Timestamp", "MsgType", "TrackStatus"}


class AnomalyDetector:
    """Trains and applies an Isolation Forest anomaly-detection model.

    Usage:
        detector = AnomalyDetector(feature_cols=[...], contamination=0.02)
        clean_features_df, dropped = detector.preprocess(featured_df)
        detector.fit(clean_features_df)
        results_df = detector.predict(clean_features_df)
    """

    def __init__(
        self,
        feature_cols: List[str],
        n_estimators: int = 200,
        contamination: Union[float, str] = 0.02,
        random_state: int = 42,
        max_samples: Union[int, float, Literal["auto"]] = "auto",
    ) -> None:
        """
        Args:
            feature_cols: explicit list of columns to use as model input.
                Validated against EXCLUDED_FROM_FEATURES at fit time.
            n_estimators: number of isolation trees in the ensemble.
                200 is used here (above sklearn's default of 100) for a
                more stable anomaly score on a dataset of this size,
                at a modest extra compute cost.
            contamination: expected proportion of anomalies in the data.
                MODELLING ASSUMPTION, documented explicitly: this dataset
                provides no verified ground-truth anomaly rate (TrackStatus
                is a soft signal, not a label - see module docstring), so
                0.02 (2%) is used as a reasonable, configurable default
                rather than a value derived from TrackStatus counts. This
                value directly controls how many points get flagged as
                "Anomaly" and should be revisited if domain experts (e.g.
                BEL's radar engineers) provide a better estimate.
            random_state: fixed seed for reproducible results across runs.
            max_samples: number of samples drawn to train each base tree.
                'auto' uses min(256, n_samples), sklearn's recommended
                default for Isolation Forest.
        """
        self.feature_cols = feature_cols
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state
        self.max_samples = max_samples
        self.model: Optional[IsolationForest] = None
        self._n_dropped_rows = 0

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def validate_feature_selection(self) -> None:
        """Guard against accidentally training on excluded columns."""
        bad = EXCLUDED_FROM_FEATURES.intersection(self.feature_cols)
        if bad:
            raise ValueError(
                f"The following columns must NOT be used as ML features: "
                f"{bad}. Remove them from feature_cols."
            )
        logger.info(f"Final ML feature set ({len(self.feature_cols)}): {self.feature_cols}")

    def preprocess(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        """Build the ML-ready feature matrix: select feature_cols, replace
        infinities with NaN, then drop rows with any remaining NaN.

        Scaling note: Isolation Forest partitions the feature space with
        axis-aligned random splits on raw values - it is NOT a
        distance-based method, so monotonic per-feature scale differences
        do not bias which points get isolated fastest. Unlike One-Class
        SVM or LOF, no StandardScaler/MinMaxScaler is applied here; this
        is a deliberate choice, not an oversight.

        Args:
            df: DataFrame containing at least self.feature_cols.

        Returns:
            (clean_feature_df, n_rows_dropped)
        """
        self.validate_feature_selection()

        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise KeyError(f"Feature column(s) not found in DataFrame: {missing}")

        features = df[self.feature_cols].copy()
        features = features.replace([np.inf, -np.inf], np.nan)

        before = len(features)
        valid_mask = features.notna().all(axis=1)
        n_dropped = int((~valid_mask).sum())
        self._n_dropped_rows = n_dropped

        if n_dropped:
            logger.warning(
                f"Dropping {n_dropped} row(s) with NaN/infinite feature values "
                f"(expected: ~1 per track from the first-observation rows "
                f"that have no derived-feature history)."
            )

        clean_features = features[valid_mask].reset_index(drop=True)
        logger.info(
            f"ML-ready feature matrix: {before} -> {len(clean_features)} rows "
            f"after dropping invalid rows."
        )
        return clean_features, n_dropped

    # ------------------------------------------------------------------
    # Training / prediction
    # ------------------------------------------------------------------

    def fit(self, feature_df: pd.DataFrame) -> "AnomalyDetector":
        """Train the Isolation Forest on a preprocessed feature matrix
        (output of preprocess())."""
        logger.info(
            f"Isolation Forest training started "
            f"(n_estimators={self.n_estimators}, contamination={self.contamination}, "
            f"random_state={self.random_state}, max_samples={self.max_samples}) "
            f"on {len(feature_df)} rows, {len(self.feature_cols)} features."
        )
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            max_samples=self.max_samples,
            n_jobs=-1,
        )
        self.model.fit(feature_df[self.feature_cols])
        logger.info("Isolation Forest training completed.")
        return self

    def predict(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """Run inference on a preprocessed feature matrix.

        Returns a DataFrame with three new columns appended:
            - raw_prediction: sklearn's native output, 1 (normal) or
              -1 (anomaly). Kept as a separate technical field.
            - anomaly_score: output of score_samples() - HIGHER values
              mean MORE NORMAL, more negative values mean MORE ANOMALOUS.
              This sign convention is a scikit-learn convention and is
              documented here explicitly to avoid misinterpretation.
            - anomaly_label: human-readable 'Normal' / 'Anomaly', derived
              from raw_prediction (not re-thresholded from the score).
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained yet - call fit() first.")

        X = feature_df[self.feature_cols]
        result = feature_df.copy()
        result["raw_prediction"] = self.model.predict(X)
        result["anomaly_score"] = self.model.score_samples(X)
        result["anomaly_label"] = np.where(
            result["raw_prediction"] == -1, "Anomaly", "Normal"
        )

        n_anomalies = int((result["anomaly_label"] == "Anomaly").sum())
        n_total = len(result)
        logger.info(
            f"Normal records: {n_total - n_anomalies}. "
            f"Anomalous records: {n_anomalies}. "
            f"Anomaly percentage: {n_anomalies / n_total * 100:.2f}%."
        )
        return result

    # ------------------------------------------------------------------
    # Persistence / reproducibility
    # ------------------------------------------------------------------

    def save_model(self, path: Union[str, Path]) -> Path:
        """Serialize the trained model with joblib."""
        if self.model is None:
            raise RuntimeError("Model has not been trained yet - call fit() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info(f"Trained model saved to '{path}'.")
        return path

    def save_config(
        self,
        path: Union[str, Path],
        training_dataset: str,
        n_training_records: int,
        n_dropped_records: int,
    ) -> Path:
        """Save model configuration for full experiment reproducibility."""
        config = {
            "algorithm": "IsolationForest",
            "n_estimators": self.n_estimators,
            "contamination": self.contamination,
            "random_state": self.random_state,
            "max_samples": self.max_samples,
            "feature_names": self.feature_cols,
            "training_dataset": str(training_dataset),
            "n_training_records": n_training_records,
            "n_dropped_records_before_training": n_dropped_records,
            "executed_at": datetime.now().isoformat(timespec="seconds"),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        logger.info(f"Model configuration saved to '{path}'.")
        return path


if __name__ == "__main__":
    # Full Phase 6 pipeline: load cleaned data -> engineer features ->
    # preprocess -> train -> predict -> evaluate -> save everything.
    # This coupling (importing FeatureEngineer/AnomalyEvaluator) exists
    # ONLY in this CLI entry point - AnomalyDetector itself only depends
    # on a DataFrame + a feature column list, and can be reused standalone.
    import sys

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    from ml.features import FeatureEngineer
    from ml.evaluation import AnomalyEvaluator

    input_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/track_log_cleaned.csv"
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/processed/ml")
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Section 3: inspect the actual data first ---------------------
    df = pd.read_csv(input_path, parse_dates=["Timestamp"])
    for cat_col in ("MsgType", "TrackStatus"):
        if cat_col in df.columns:
            df[cat_col] = df[cat_col].astype("category")

    logger.info(f"Dataset loaded: {len(df)} rows")
    logger.info(f"Columns: {list(df.columns)}")
    logger.info(f"Dtypes:\n{df.dtypes}")
    logger.info(f"Missing values:\n{df.isna().sum()[df.isna().sum() > 0]}")
    logger.info(f"TrackStatus unique values: {sorted(df['TrackStatus'].unique().tolist())}")
    logger.info(f"Tracks detected: {df['TrackID'].nunique()}")

    # --- Section 4: feature engineering --------------------------------
    engineer = FeatureEngineer()
    featured_df, derived_cols = engineer.engineer_features(df)
    featured_df.to_csv(output_dir / "ml_features.csv", index=False)
    logger.info(f"ML feature dataset saved to '{output_dir / 'ml_features.csv'}' "
                f"(original cleaned dataset at '{input_path}' left untouched).")

    # --- Section 5: final feature list (base + derived, TrackStatus/
    #     TrackID/MsgType/Timestamp excluded) --------------------------
    base_features = [
        "Range", "Azimuth", "Elevation", "Velocity", "Heading",
        "Latitude", "Longitude", "Quality", "SNR", "UpdateRate",
    ]
    final_feature_cols = [c for c in base_features if c in featured_df.columns] + derived_cols
    logger.info(f"ML features selected ({len(final_feature_cols)}): {final_feature_cols}")

    # --- Section 6/7: preprocessing + model -----------------------------
    detector = AnomalyDetector(
        feature_cols=final_feature_cols,
        n_estimators=200,
        contamination=0.02,
        random_state=42,
        max_samples="auto",
    )
    clean_features, n_dropped = detector.preprocess(featured_df)

    detector.fit(clean_features)

    # --- Section 8: predictions, re-attached to full context columns ---
    context_cols = [c for c in ("Timestamp", "TrackID", "TrackStatus") if c in featured_df.columns]
    valid_mask = featured_df[final_feature_cols].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    context_df = featured_df.loc[valid_mask, context_cols].reset_index(drop=True)

    predictions = detector.predict(clean_features)
    results_df = pd.concat([context_df, predictions], axis=1)
    results_df.to_csv(output_dir / "anomaly_results.csv", index=False)
    logger.info(f"Anomaly results saved to '{output_dir / 'anomaly_results.csv'}'.")

    # --- Section 12/13: model + config persistence ----------------------
    detector.save_model(output_dir / "model" / "isolation_forest.joblib")
    detector.save_config(
        output_dir / "model_config.json",
        training_dataset=input_path,
        n_training_records=len(clean_features),
        n_dropped_records=n_dropped,
    )

    # --- Section 9/10: soft validation + anomaly analysis ---------------
    evaluator = AnomalyEvaluator()
    report = evaluator.build_full_report(results_df)
    evaluator.save_summary(report, output_dir / "anomaly_summary.json")
    evaluator.save_tables(results_df, output_dir)

    # --- Section 11: ML-specific visualizations --------------------------
    evaluator.generate_visualizations(results_df, output_dir)

    print(f"\nDataset loaded: {len(df)} rows")
    print(f"Tracks detected: {df['TrackID'].nunique()}")
    print(f"\nML features selected:\n{final_feature_cols}")
    print(f"\nML-ready dataset: {len(clean_features)} rows, {len(final_feature_cols)} features")
    print("\nIsolation Forest training started...")
    print("Isolation Forest training completed.")
    print(f"\nNormal records: {report['normal_records']}")
    print(f"Anomalous records: {report['anomalous_records']}")
    print(f"Anomaly percentage: {report['anomaly_percentage']}%")
    print(f"\nResults saved to:\n{output_dir}/")