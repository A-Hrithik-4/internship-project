"""
gui/app.py

Main Streamlit application for the AI-Based Track Parameter Log
Analysis and Visualization Tool.

This file is the orchestration/navigation layer only. It reuses the
existing Phase 1-6 modules (parser, cleaner, statistics, visualization,
ml) via gui/data_io.py and gui/components/*.py - it does not
reimplement any parsing, cleaning, statistics, charting, or ML logic.

Run from the project root:
    streamlit run gui/app.py
"""

import sys
import logging
import traceback
from pathlib import Path

# The project root must be on sys.path BEFORE any `from parser...`,
# `from analysis...`, `from visualization...`, `from ml...`, or
# `from gui...` import, because Streamlit only puts this script's own
# directory (gui/) on sys.path by default - not the project root.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402

from gui import data_io  # noqa: E402
from gui.components import dataset_view, statistics_view, visualization_view, anomaly_view, reports_view  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PAGES = {
    "Home": None,
    "Dataset": dataset_view,
    "Statistics": statistics_view,
    "Visualizations": visualization_view,
    "Anomaly Detection": anomaly_view,
    "Reports": reports_view,
}


def _render_home() -> None:
    st.title("Track Record Analysis and Classification Engine")
    st.caption("TRACE — BEL Internship Project")

    st.markdown(
        "This application analyzes radar/sensor target-tracking logs: parsing raw "
        "log files, cleaning and validating the data, computing descriptive statistics, "
        "generating interactive visualizations, and applying unsupervised anomaly "
        "detection (Isolation Forest) to flag unusual track behaviour."
    )

    st.subheader("Objective")
    st.write(
        "Provide an end-to-end, reusable pipeline that turns raw radar track logs "
        "into cleaned data, statistical summaries, visual insight, and model-based "
        "anomaly flags — accessible through a single interactive dashboard."
    )

    st.subheader("Technology Stack")
    st.write("Python · Pandas · NumPy · Plotly · Matplotlib · Scikit-learn · Streamlit")

    st.subheader("Pipeline Overview")
    stages = ["Raw Log", "Parser", "Cleaning", "Statistics", "Visualization", "Isolation Forest", "Anomaly Detection", "Report"]
    cols = st.columns(len(stages))
    for col, stage in zip(cols, stages):
        col.markdown(f"<div style='text-align:center; padding:8px; border:1px solid #444; border-radius:6px;'>{stage}</div>", unsafe_allow_html=True)

    st.divider()

    st.subheader("Current Dataset Snapshot")
    df = data_io.load_cleaned_dataset()
    if df is None:
        st.info("No processed dataset found yet. Visit the **Dataset** page to upload and analyze a log file.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Tracks", df["TrackID"].nunique() if "TrackID" in df.columns else "N/A")
    col3.metric("Average Quality", f"{df['Quality'].mean():.2f}" if "Quality" in df.columns else "N/A")
    col4.metric("Average SNR", f"{df['SNR'].mean():.2f}" if "SNR" in df.columns else "N/A")

    col5, col6 = st.columns(2)
    col5.metric("Average Velocity", f"{df['Velocity'].mean():.2f}" if "Velocity" in df.columns else "N/A")

    ml_summary = data_io.load_ml_summary()
    if ml_summary:
        col6.metric("Potential Anomalies", f"{ml_summary['anomalous_records']:,} ({ml_summary['anomaly_percentage']:.2f}%)")
    else:
        col6.metric("Potential Anomalies", "Run Phase 6")


def main() -> None:
    st.set_page_config(
        page_title="Track Log Analyzer",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.sidebar.title("Navigation")
    page_name = st.sidebar.radio("Go to", list(PAGES.keys()), label_visibility="collapsed")
    debug_mode = st.sidebar.checkbox("Show technical error details", value=False)

    st.sidebar.divider()
    st.sidebar.caption("AI-Based Track Parameter Log Analysis and Visualization Tool")
    st.sidebar.caption("BEL Internship Project · Phase 7 GUI")

    try:
        if page_name == "Home":
            _render_home()
        else:
            PAGES[page_name].render()
    except FileNotFoundError as exc:
        st.error(
            "A required file could not be found. This usually means an earlier "
            "phase hasn't been run yet for the current dataset."
        )
        if debug_mode:
            st.code(str(exc))
    except Exception as exc:  # noqa: BLE001 - deliberate top-level guard for a friendly UI
        logger.exception(f"Unexpected error while rendering page '{page_name}'")
        st.error("An unexpected error occurred while loading this page.")
        if debug_mode:
            st.code(traceback.format_exc())
        else:
            st.caption("Enable 'Show technical error details' in the sidebar for more information.")


if __name__ == "__main__":
    main()