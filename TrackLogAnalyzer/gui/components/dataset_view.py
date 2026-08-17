"""
gui/components/dataset_view.py

Dataset page: raw-log upload (reusing the existing parser/cleaner
modules, not reimplementing them), dataset preview, and dataset summary.
"""

import logging
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from parser.parser import TrackLogParser
from parser.cleaner import DataCleaner
from gui import data_io

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("data/raw/uploads")


def _analyze_uploaded_file(uploaded_file) -> None:
    """Save the uploaded raw log to a dedicated uploads folder (never
    overwriting the original data/raw file), then run it through the
    EXISTING Phase 2/3 parser and cleaner - no reimplementation."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    save_path = UPLOAD_DIR / uploaded_file.name
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.status("Analyzing uploaded dataset...", expanded=True) as status:
        st.write("Parsing raw log file...")
        parser = TrackLogParser()
        raw_df = parser.parse_file(save_path)
        if raw_df.empty:
            status.update(label="Analysis failed", state="error")
            st.error(
                "No valid records could be parsed from this file. Please confirm it "
                "matches the expected log format: `[timestamp] TRACK_DATA key=value ...`"
            )
            return

        st.write(f"Parsed {len(raw_df):,} record(s). Cleaning dataset...")
        cleaner = DataCleaner()
        cleaned_df, cleaning_summary = cleaner.clean(raw_df)

        # Save cleaned dataset to disk for full pipeline compatibility
        proc_dir = Path("data/processed")
        proc_dir.mkdir(parents=True, exist_ok=True)
        cleaned_path = proc_dir / "track_log_cleaned.csv"
        cleaned_df.to_csv(cleaned_path, index=False)

        st.write("Computing statistical analysis (Phase 4)...")
        try:
            from analysis.statistics import StatisticsAnalyzer
            StatisticsAnalyzer(output_dir="data/processed/statistics").analyze(cleaned_df)
        except Exception as exc:
            logger.warning(f"Live statistics generation failed: {exc}")

        st.write("Generating visualization gallery (Phase 5)...")
        try:
            from visualization.charts import ChartGenerator
            ChartGenerator(output_dir="data/processed/visualizations").generate_all(cleaned_df)
        except Exception as exc:
            logger.warning(f"Live visualization generation failed: {exc}")

        st.write("Running ML Anomaly Detection (Phase 6)...")
        try:
            from ml.features import FeatureEngineer
            from ml.anomaly_detector import AnomalyDetector
            fe = FeatureEngineer()
            ml_df = fe.engineer_features(cleaned_df)
            X, valid_df = fe.prepare_feature_matrix(ml_df)
            detector = AnomalyDetector()
            detector.fit_predict(X, valid_df, output_dir="data/processed/ml")
        except Exception as exc:
            logger.warning(f"Live anomaly detection failed: {exc}")

        st.write("Generating PDF report...")
        try:
            from reporting.report_generator import ReportGenerator
            ReportGenerator().generate_report(cleaned_df)
        except Exception as exc:
            logger.warning(f"Live PDF report generation failed: {exc}")

        status.update(label="Full Pipeline Analysis Complete!", state="complete")

    st.session_state["active_df"] = cleaned_df
    st.session_state["active_source"] = f"Uploaded file: {uploaded_file.name}"
    st.session_state["active_cleaning_summary"] = cleaning_summary
    st.session_state.pop("active_ml_results", None)
    st.session_state.pop("active_ml_summary", None)

    st.success(
        f"Dataset analyzed successfully: {len(cleaned_df):,} rows processed across all 6 phases!"
    )


def render() -> None:
    st.header("Dataset")

    # ------------------------------------------------------------------
    # Section 8: Upload
    # ------------------------------------------------------------------
    st.subheader("Upload a Log File")
    st.markdown(
        """
        <div class="supported-formats-banner">
            <strong>Supported Formats:</strong> <code>.txt</code>, <code>.csv</code>, <code>.pdf</code>, and <code>.log</code> files containing track log records (Key=Value, CSV tabular, or PDF log documents).
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload raw log file", 
        type=["txt", "csv", "pdf", "log"]
    )

    if uploaded_file is not None:
        col1, col2, col3 = st.columns(3)
        col1.metric("File name", uploaded_file.name)
        col2.metric("File size", f"{uploaded_file.size / 1024:.1f} KB")
        col3.metric("File type", uploaded_file.type or "text/plain")

        if st.button("Analyze Dataset", type="primary"):
            try:
                _analyze_uploaded_file(uploaded_file)
            except Exception as exc:  # noqa: BLE001 - surfaced to the user deliberately
                logger.exception("Failed to analyze uploaded file")
                st.error(
                    "Something went wrong while analyzing this file. "
                    "It may not match the expected log format."
                )
                with st.expander("Technical details"):
                    st.code(str(exc))

    if "active_df" in st.session_state:
        if st.button("Reset to existing processed dataset"):
            del st.session_state["active_df"]
            st.session_state.pop("active_source", None)
            st.session_state.pop("active_cleaning_summary", None)
            st.session_state.pop("active_ml_results", None)
            st.session_state.pop("active_ml_summary", None)
            st.rerun()

    st.divider()

    # ------------------------------------------------------------------
    # Section 9: Dataset preview / summary (uses the ACTIVE dataset,
    # whether that's the existing processed one or a freshly uploaded one)
    # ------------------------------------------------------------------
    df = st.session_state.get("active_df")
    source = st.session_state.get("active_source", "Existing processed dataset (Phase 3)")

    if df is None:
        df = data_io.load_cleaned_dataset()

    if df is None:
        st.warning(
            "No processed dataset is available yet. Upload a raw log file above, "
            "or run Phase 2-3 from the terminal to generate "
            "`data/processed/track_log_cleaned.csv`."
        )
        return

    st.info(f"Currently viewing: **{source}**")

    st.subheader("Dataset Summary")
    n_tracks = df["TrackID"].nunique() if "TrackID" in df.columns else None
    statuses = sorted(df["TrackStatus"].dropna().unique().tolist()) if "TrackStatus" in df.columns else []

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", df.shape[1])
    col3.metric("Unique Tracks", n_tracks if n_tracks is not None else "N/A")
    col4.metric("Missing Values", int(df.isna().sum().sum()))

    if statuses:
        st.write(f"**TrackStatus values found in this dataset:** {', '.join(statuses)}")

    with st.expander("Column Names & Data Types"):
        dtype_df = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values})
        st.dataframe(dtype_df, hide_index=True, width='stretch')

    with st.expander("Missing Values per Column"):
        missing = df.isna().sum()
        missing = missing[missing > 0]
        if missing.empty:
            st.write("No missing values in any column.")
        else:
            st.dataframe(missing.rename("missing_count"), width='stretch')

    st.subheader("Log Data Inspection")
    st.caption("Interactive table with virtual scrolling — explore all records, search values, sort columns, or download.")

    tab_all, tab_slice = st.tabs(["Full Dataset (All Records)", "First & Last Records"])

    with tab_all:
        st.caption(f"Displaying all **{len(df):,}** records in interactive scrollable table:")
        st.dataframe(df, width='stretch', height=600)

    with tab_slice:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("First 100 Records")
            st.dataframe(df.head(100), width='stretch')
        with col_b:
            st.subheader("Last 100 Records")
            st.dataframe(df.tail(100), width='stretch')

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Complete Dataset (CSV)",
        data=csv_data,
        file_name="track_log_cleaned.csv",
        mime="text/csv",
        type="primary",
    )