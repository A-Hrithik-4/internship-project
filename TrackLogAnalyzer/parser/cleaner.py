"""
parser/cleaner.py

Cleans a raw, freshly-parsed track log DataFrame (as produced by
parser.parser.TrackLogParser) into an analysis-ready DataFrame with
correct dtypes, no duplicates, and valid timestamps.

Design goals (per project requirements):
    1. No hardcoded column names for dtype conversion: each column is
       auto-tested for "numeric-ness" and converted only if it actually
       looks numeric. This means new numeric fields in future log
       versions (e.g. a hypothetical "SignalPower=...") are converted
       automatically with zero code changes.
    2. The original raw dataset is never modified in place and never
       overwritten - this module only ever *reads* a raw DataFrame and
       *writes* a new cleaned copy to data/processed/.
    3. Fully independent and reusable: DataCleaner works on any
       pandas DataFrame handed to it - it has no hard dependency on
       TrackLogParser (that coupling exists only in the optional CLI
       entry point at the bottom of this file).
    4. Uses the `logging` module throughout instead of print(), so this
       module's output can be captured, redirected, or silenced by
       whatever application embeds it.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)


class DataCleaner:
    """Cleans a raw track-log DataFrame: reports data-quality issues,
    fixes timestamps, infers correct dtypes, and removes duplicates.

    Usage:
        cleaner = DataCleaner(timestamp_col="Timestamp")
        cleaned_df, summary = cleaner.clean(raw_df)
        cleaner.save_cleaned(cleaned_df, "data/processed/track_log_cleaned.csv")
        cleaner.save_summary(summary, "data/processed/cleaning_summary.json")
    """

    def __init__(
        self,
        timestamp_col: str = "Timestamp",
        id_col: Optional[str] = "TrackID",
        force_categorical_cols: Optional[List[str]] = None,
        numeric_detection_threshold: float = 0.95,
        drop_invalid_timestamps: bool = True,
        drop_full_duplicates: bool = True,
    ) -> None:
        """
        Args:
            timestamp_col: name of the column holding timestamps.
            id_col: name of the column that identifies a track/entity
                (used for duplicate-detection subset checks). Optional -
                pass None if the dataset has no such column.
            force_categorical_cols: column names that should NEVER be
                auto-converted to numeric, even if they happen to look
                numeric (e.g. a status code that should stay a string).
                Auto-detection already keeps genuinely non-numeric columns
                (like MsgType, TrackStatus) as strings, so this is only
                needed for edge cases.
            numeric_detection_threshold: fraction (0-1) of non-null values
                in a column that must successfully convert to numeric for
                that column to be treated as numeric overall.
            drop_invalid_timestamps: if True, rows with unparseable
                timestamps are dropped after being logged/counted. If
                False, they are kept with NaT (caller decides what to do).
            drop_full_duplicates: if True, exact duplicate rows are
                removed, keeping the first occurrence.
        """
        self.timestamp_col = timestamp_col
        self.id_col = id_col
        self.force_categorical_cols = set(force_categorical_cols or [])
        self.numeric_detection_threshold = numeric_detection_threshold
        self.drop_invalid_timestamps = drop_invalid_timestamps
        self.drop_full_duplicates = drop_full_duplicates

    # ------------------------------------------------------------------
    # Individual, independently-callable cleaning steps
    # ------------------------------------------------------------------

    def report_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame reporting missing-value count and percentage
        per column. Does not modify the input."""
        missing_count = df.isnull().sum()
        missing_pct = (missing_count / len(df) * 100).round(2) if len(df) else missing_count
        report = pd.DataFrame(
            {"missing_count": missing_count, "missing_pct": missing_pct}
        )
        report = report[report["missing_count"] > 0].sort_values(
            "missing_count", ascending=False
        )
        if report.empty:
            logger.info("No missing values detected in any column.")
        else:
            logger.warning(f"Missing values detected:\n{report}")
        return report

    def report_duplicates(self, df: pd.DataFrame) -> Dict[str, int]:
        """Return counts of full-row duplicates and, if id_col + timestamp_col
        both exist, (id_col, timestamp_col) duplicates. Does not modify input."""
        result = {"full_row_duplicates": int(df.duplicated().sum())}
        logger.info(f"Full-row duplicate records found: {result['full_row_duplicates']}")

        if self.id_col and self.id_col in df.columns and self.timestamp_col in df.columns:
            key_dupes = int(df.duplicated(subset=[self.id_col, self.timestamp_col]).sum())
            result[f"({self.id_col}, {self.timestamp_col})_duplicates"] = key_dupes
            logger.info(
                f"Duplicate ({self.id_col}, {self.timestamp_col}) pairs found: {key_dupes}"
            )
        return result

    def fix_timestamps(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        """Parse the timestamp column to real datetimes. Unparseable values
        become NaT and are optionally dropped. Returns (df, n_invalid).
        Does not modify the input DataFrame in place."""
        df = df.copy()
        if self.timestamp_col not in df.columns:
            logger.warning(
                f"Timestamp column '{self.timestamp_col}' not found - skipping."
            )
            return df, 0

        original = df[self.timestamp_col]
        parsed = pd.to_datetime(original, errors="coerce")
        n_invalid = int(parsed.isna().sum() - original.isna().sum())
        n_invalid = max(n_invalid, 0)

        if n_invalid:
            logger.warning(
                f"Found {n_invalid} invalid/unparseable timestamp(s) in "
                f"'{self.timestamp_col}'."
            )

        df[self.timestamp_col] = parsed

        if self.drop_invalid_timestamps and n_invalid:
            before = len(df)
            df = df[df[self.timestamp_col].notna()].reset_index(drop=True)
            logger.info(
                f"Dropped {before - len(df)} row(s) with invalid timestamps."
            )

        return df, n_invalid

    def infer_and_convert_dtypes(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """Auto-detect which columns are numeric vs categorical/text and
        convert accordingly. The timestamp column is left untouched here
        (handled separately by fix_timestamps). Returns (df, conversions)
        where conversions maps column -> chosen dtype label.
        Does not modify the input DataFrame in place."""
        df = df.copy()
        conversions: Dict[str, str] = {}

        for col in df.columns:
            if col == self.timestamp_col:
                continue
            if col in self.force_categorical_cols:
                conversions[col] = "category (forced)"
                df[col] = df[col].astype("category")
                continue

            non_null = df[col].dropna()
            if non_null.empty:
                conversions[col] = "category (all-null)"
                continue

            numeric_attempt = pd.to_numeric(non_null, errors="coerce")
            success_rate = numeric_attempt.notna().sum() / len(non_null)

            if success_rate >= self.numeric_detection_threshold:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                # If every value is a whole number, prefer a nullable
                # integer dtype for readability (e.g. TrackID).
                if df[col].dropna().mod(1).eq(0).all():
                    df[col] = df[col].astype("Int64")
                    conversions[col] = "integer"
                else:
                    conversions[col] = "float"
            else:
                df[col] = df[col].astype("category")
                conversions[col] = "category"

        logger.info(f"Dtype conversions applied: {conversions}")
        return df, conversions

    def remove_duplicates(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        """Remove exact duplicate rows, keeping the first occurrence.
        Returns (df, n_removed). Does not modify the input in place."""
        before = len(df)
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
        n_removed = before - len(df)
        if n_removed:
            logger.info(f"Removed {n_removed} exact duplicate row(s).")
        return df, n_removed

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def clean(self, raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Run the full cleaning pipeline on a raw DataFrame.

        The input DataFrame is never modified - a cleaned copy is
        returned alongside a summary dict describing every issue found
        and every action taken, suitable for saving as a report and for
        later use in the PDF report-generation phase.

        Args:
            raw_df: DataFrame as produced by TrackLogParser.parse_file()
                (or any DataFrame with a comparable shape).

        Returns:
            (cleaned_df, summary_dict)
        """
        summary: Dict = {"rows_before": int(len(raw_df))}

        missing_report = self.report_missing_values(raw_df)
        summary["missing_values"] = missing_report["missing_count"].to_dict()

        summary["duplicates_found"] = self.report_duplicates(raw_df)

        df, n_invalid_ts = self.fix_timestamps(raw_df)
        summary["invalid_timestamps_found"] = n_invalid_ts
        summary["rows_after_timestamp_fix"] = int(len(df))

        df, n_dupes_removed = self.remove_duplicates(df)
        summary["duplicate_rows_removed"] = n_dupes_removed

        df, conversions = self.infer_and_convert_dtypes(df)
        summary["dtype_conversions"] = conversions

        summary["rows_after"] = int(len(df))
        summary["columns_after"] = list(df.columns)

        logger.info(
            f"Cleaning complete: {summary['rows_before']} -> "
            f"{summary['rows_after']} rows."
        )
        return df, summary

    # ------------------------------------------------------------------
    # Saving outputs
    # ------------------------------------------------------------------

    @staticmethod
    def save_cleaned(df: pd.DataFrame, output_path: Union[str, Path]) -> Path:
        """Save the cleaned DataFrame to data/processed/ (or wherever
        output_path points). The original raw file is never touched by
        this method - it only ever writes a new file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Cleaned dataset saved to '{output_path}'.")
        return output_path

    @staticmethod
    def save_summary(summary: Dict, output_path: Union[str, Path]) -> Path:
        """Save the cleaning summary as JSON (machine-readable, reusable
        by the later PDF report-generation phase) and as a companion
        human-readable .txt file alongside it."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info(f"Cleaning summary (JSON) saved to '{output_path}'.")

        txt_path = output_path.with_suffix(".txt")
        lines = ["TRACK LOG - DATA CLEANING SUMMARY", "=" * 40]
        lines.append(f"Rows before cleaning : {summary.get('rows_before')}")
        lines.append(f"Rows after cleaning  : {summary.get('rows_after')}")
        lines.append(f"Duplicate rows removed: {summary.get('duplicate_rows_removed')}")
        lines.append(f"Invalid timestamps found: {summary.get('invalid_timestamps_found')}")
        lines.append("")
        lines.append("Missing values per column (before cleaning):")
        missing = summary.get("missing_values", {})
        if missing:
            for col, cnt in missing.items():
                lines.append(f"  - {col}: {cnt}")
        else:
            lines.append("  (none)")
        lines.append("")
        lines.append("Dtype conversions applied:")
        for col, dtype in summary.get("dtype_conversions", {}).items():
            lines.append(f"  - {col}: {dtype}")

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        logger.info(f"Cleaning summary (text) saved to '{txt_path}'.")

        return output_path


if __name__ == "__main__":
    # Optional CLI: parses a raw log file with TrackLogParser, then cleans
    # it. This coupling exists ONLY here, in the script entry point - the
    # DataCleaner class itself has no dependency on TrackLogParser and can
    # be reused with a DataFrame from any source.
    import sys

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    if len(sys.argv) < 2:
        print("Usage: python cleaner.py <path_to_raw_log_file>")
        sys.exit(1)

    from parser import TrackLogParser  # same package, parser/parser.py

    raw_path = sys.argv[1]
    parser = TrackLogParser()
    raw_dataframe = parser.parse_file(raw_path)

    cleaner = DataCleaner()
    cleaned_dataframe, cleaning_summary = cleaner.clean(raw_dataframe)

    cleaner.save_cleaned(cleaned_dataframe, "data/processed/track_log_cleaned.csv")
    cleaner.save_summary(cleaning_summary, "data/processed/cleaning_summary.json")

    print(cleaned_dataframe.dtypes)
    print(f"\nShape after cleaning: {cleaned_dataframe.shape}")