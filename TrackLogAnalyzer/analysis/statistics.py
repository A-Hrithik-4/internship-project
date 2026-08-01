"""
analysis/statistics.py

Computes descriptive statistics, per-track statistics, per-status
statistics, and a correlation analysis over a cleaned track-log
DataFrame (as produced by parser.cleaner.DataCleaner).

Design goals (per project requirements):
    1. No hardcoded column names: numeric columns are auto-detected via
       pandas dtypes (df.select_dtypes), so this module works unchanged
       if future log versions add or remove numeric fields.
    2. Fully independent and reusable: StatisticsAnalyzer works on any
       properly-typed DataFrame handed to it - it has no dependency on
       the parser or cleaner modules (that coupling exists only in the
       optional CLI entry point at the bottom of this file).
    3. Uses the `logging` module throughout instead of print().
"""

import json
import logging
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)

# The full set of descriptive statistics required by the project spec.
STAT_FUNCS = ["count", "mean", "median", "min", "max", "std", "var"]


class StatisticsAnalyzer:
    """Computes overall, track-wise, and status-wise descriptive
    statistics, plus a correlation analysis, over a cleaned track-log
    DataFrame.

    Usage:
        analyzer = StatisticsAnalyzer(id_col="TrackID", status_col="TrackStatus")
        results = analyzer.analyze(cleaned_df)
        analyzer.save_all(results, output_dir="data/processed/statistics")
    """

    def __init__(
        self,
        id_col: Optional[str] = "TrackID",
        status_col: Optional[str] = "TrackStatus",
        correlation_threshold: float = 0.7,
    ) -> None:
        """
        Args:
            id_col: column identifying each track/entity, used for
                track-wise grouping. Pass None to skip track-wise stats
                if the dataset has no such column.
            status_col: categorical column used for status-wise grouping
                (e.g. TrackStatus). Pass None to skip this grouping.
            correlation_threshold: absolute correlation value at/above
                which a feature pair is reported as "highly correlated".
        """
        self.id_col = id_col
        self.status_col = status_col
        self.correlation_threshold = correlation_threshold

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _numeric_columns(df: pd.DataFrame) -> List[str]:
        """Auto-detect numeric columns via dtype - no hardcoded names."""
        cols = df.select_dtypes(include="number").columns.tolist()
        logger.info(f"Auto-detected numeric columns: {cols}")
        return cols

    # ------------------------------------------------------------------
    # Core statistics
    # ------------------------------------------------------------------

    def overall_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Descriptive statistics (count, mean, median, min, max, std,
        var) for every numeric column across the whole dataset."""
        numeric_cols = self._numeric_columns(df)
        if not numeric_cols:
            logger.warning("No numeric columns found for overall statistics.")
            return pd.DataFrame()

        stats = df[numeric_cols].agg(STAT_FUNCS).T
        stats.index.name = "column"
        logger.info(f"Computed overall statistics for {len(numeric_cols)} column(s).")
        return stats

    def trackwise_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Descriptive statistics per TrackID (or whichever id_col was
        configured). Returns a flat DataFrame indexed by id_col, with
        columns named '<field>_<stat>'."""
        if not self.id_col or self.id_col not in df.columns:
            logger.warning(
                f"id_col '{self.id_col}' not available - skipping track-wise statistics."
            )
            return pd.DataFrame()

        numeric_cols = [c for c in self._numeric_columns(df) if c != self.id_col]
        if not numeric_cols:
            logger.warning("No numeric columns found for track-wise statistics.")
            return pd.DataFrame()

        grouped = df.groupby(self.id_col)[numeric_cols].agg(STAT_FUNCS)
        grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
        logger.info(
            f"Computed track-wise statistics for {grouped.shape[0]} track(s)."
        )
        return grouped

    def status_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Descriptive statistics grouped by status_col (e.g. TrackStatus).
        Returns a flat DataFrame indexed by status, columns '<field>_<stat>'."""
        if not self.status_col or self.status_col not in df.columns:
            logger.warning(
                f"status_col '{self.status_col}' not available - skipping "
                f"status-wise statistics."
            )
            return pd.DataFrame()

        numeric_cols = self._numeric_columns(df)
        if not numeric_cols:
            logger.warning("No numeric columns found for status-wise statistics.")
            return pd.DataFrame()

        grouped = df.groupby(self.status_col, observed=True)[numeric_cols].agg(STAT_FUNCS)
        grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
        logger.info(
            f"Computed status-wise statistics for {grouped.shape[0]} status group(s)."
        )
        return grouped

    def correlation_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """Pearson correlation matrix across all numeric columns."""
        numeric_cols = self._numeric_columns(df)
        if len(numeric_cols) < 2:
            logger.warning("Fewer than 2 numeric columns - cannot compute correlations.")
            return pd.DataFrame()

        corr = df[numeric_cols].corr()
        logger.info(f"Computed correlation matrix for {len(numeric_cols)} column(s).")
        return corr

    def highly_correlated_pairs(self, corr_matrix: pd.DataFrame) -> pd.DataFrame:
        """From a correlation matrix, return feature pairs whose absolute
        correlation is >= self.correlation_threshold, sorted by strength."""
        if corr_matrix.empty:
            return pd.DataFrame(columns=["feature_1", "feature_2", "correlation"])

        pairs = []
        for col_a, col_b in combinations(corr_matrix.columns, 2):
            value = corr_matrix.loc[col_a, col_b]
            if pd.notna(value) and abs(value) >= self.correlation_threshold:
                pairs.append(
                    {"feature_1": col_a, "feature_2": col_b, "correlation": round(float(value), 4)}
                )

        if not pairs:
            result = pd.DataFrame(columns=["feature_1", "feature_2", "correlation"])
        else:
            result = pd.DataFrame(pairs).sort_values(
                "correlation", key=lambda s: s.abs(), ascending=False
            ).reset_index(drop=True)

        logger.info(
            f"Found {len(result)} highly correlated feature pair(s) "
            f"(threshold={self.correlation_threshold})."
        )
        return result

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def analyze(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Run the full statistical analysis and return every result as
        a dict of DataFrames, keyed by result name. Does not save
        anything to disk - see save_all() for that."""
        results: Dict[str, pd.DataFrame] = {}

        results["overall_statistics"] = self.overall_statistics(df)
        results["trackwise_statistics"] = self.trackwise_statistics(df)
        results["status_statistics"] = self.status_statistics(df)

        corr = self.correlation_matrix(df)
        results["correlation_matrix"] = corr
        results["highly_correlated_pairs"] = self.highly_correlated_pairs(corr)

        logger.info("Full statistical analysis complete.")
        return results

    # ------------------------------------------------------------------
    # Saving outputs
    # ------------------------------------------------------------------

    @staticmethod
    def _save_dataframe(df: pd.DataFrame, base_path: Path) -> None:
        """Save one DataFrame in CSV, JSON, and TXT formats, all sharing
        the same base filename."""
        base_path.parent.mkdir(parents=True, exist_ok=True)

        csv_path = base_path.with_suffix(".csv")
        df.to_csv(csv_path, index=True)
        logger.info(f"Saved '{csv_path}'.")

        json_path = base_path.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json.loads(df.to_json(orient="index")), f, indent=2)
        logger.info(f"Saved '{json_path}'.")

        txt_path = base_path.with_suffix(".txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(df.to_string())
        logger.info(f"Saved '{txt_path}'.")

    def save_all(
        self, results: Dict[str, pd.DataFrame], output_dir: Union[str, Path]
    ) -> None:
        """Save every result from analyze() to output_dir, each as a
        matching set of .csv / .json / .txt files."""
        output_dir = Path(output_dir)
        for name, df in results.items():
            if df is None or df.empty:
                logger.warning(f"Skipping save for '{name}' - result is empty.")
                continue
            self._save_dataframe(df, output_dir / name)
        logger.info(f"All statistical summaries saved to '{output_dir}'.")


if __name__ == "__main__":
    # Optional CLI: loads the cleaned CSV produced in Phase 3, runs the
    # full analysis, and saves every summary. This coupling to a specific
    # file path exists ONLY here in the script entry point - the
    # StatisticsAnalyzer class itself works on any DataFrame.
    import sys

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    input_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/track_log_cleaned.csv"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "data/processed/statistics"

    cleaned_df = pd.read_csv(input_path, parse_dates=["Timestamp"])
    # Re-apply category dtype for status/id-adjacent text columns so
    # groupby behaves consistently (CSV round-trips lose dtype info).
    for cat_col in ("MsgType", "TrackStatus"):
        if cat_col in cleaned_df.columns:
            cleaned_df[cat_col] = cleaned_df[cat_col].astype("category")

    analyzer = StatisticsAnalyzer()
    analysis_results = analyzer.analyze(cleaned_df)
    analyzer.save_all(analysis_results, output_dir)

    print("\nOverall statistics:\n", analysis_results["overall_statistics"])
    print("\nHighly correlated pairs:\n", analysis_results["highly_correlated_pairs"])