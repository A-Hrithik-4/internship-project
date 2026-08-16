"""
gui/components/statistics_view.py

Statistics page: integrates the EXISTING Phase 4 analysis.statistics
module. If pre-generated CSVs exist under data/processed/statistics/,
they are shown directly (fast, no recomputation). If the active
dataset in this session is a freshly uploaded file (no matching
pre-generated statistics on disk for it), statistics are computed live
using the same StatisticsAnalyzer class from Phase 4 - not a
reimplementation.
"""

import pandas as pd
import streamlit as st

from analysis.statistics import StatisticsAnalyzer
from gui import data_io


@st.cache_data(show_spinner=False)
def _compute_live_statistics(df_json: str) -> dict:
    """Cached wrapper around StatisticsAnalyzer for a freshly uploaded
    dataset. Keyed on a JSON serialization of the dataframe so the cache
    is invalidated whenever the active dataset actually changes."""
    df = pd.read_json(df_json, orient="split")
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    analyzer = StatisticsAnalyzer()
    results = analyzer.analyze(df)
    return {k: v.reset_index() for k, v in results.items()}


def render() -> None:
    st.header("Statistical Analysis")

    df = st.session_state.get("active_df")
    using_uploaded = df is not None

    if using_uploaded:
        st.info(f"Showing statistics for: **{st.session_state.get('active_source')}** (computed live)")
        results = _compute_live_statistics(df.to_json(orient="split", date_format="iso"))
        overall = results.get("overall_statistics")
        trackwise = results.get("trackwise_statistics")
        status_wise = results.get("status_statistics")
        corr = results.get("correlation_matrix")
    else:
        df = data_io.load_cleaned_dataset()
        if df is None or not data_io.statistics_available():
            st.warning(
                "No statistics are available yet. Upload and analyze a dataset on the "
                "Dataset page, or run Phase 4 from the terminal:\n\n"
                "`python analysis/statistics.py data/processed/track_log_cleaned.csv "
                "data/processed/statistics`"
            )
            return
        st.info("Showing statistics for: **Existing processed dataset (Phase 4 output)**")
        overall = data_io.load_statistics_table("overall_statistics")
        trackwise = data_io.load_statistics_table("trackwise_statistics")
        status_wise = data_io.load_statistics_table("status_statistics")
        corr = data_io.load_statistics_table("correlation_matrix")

    # ------------------------------------------------------------------
    # KPI cards (read from the actual data, never hardcoded)
    # ------------------------------------------------------------------
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Number of Tracks", df["TrackID"].nunique() if "TrackID" in df.columns else "N/A")
    col3.metric("Mean Quality", f"{df['Quality'].mean():.2f}" if "Quality" in df.columns else "N/A")
    col4.metric("Mean SNR", f"{df['SNR'].mean():.2f}" if "SNR" in df.columns else "N/A")
    col5.metric("Mean Velocity", f"{df['Velocity'].mean():.2f}" if "Velocity" in df.columns else "N/A")

    st.divider()

    tab_overall, tab_track, tab_status, tab_corr = st.tabs(
        ["Overall", "Track-wise", "Status-wise", "Correlation"]
    )

    with tab_overall:
        if overall is not None and not overall.empty:
            st.dataframe(overall, width='stretch', hide_index=True)
        else:
            st.write("No overall statistics available.")

    with tab_track:
        if trackwise is not None and not trackwise.empty:
            st.dataframe(trackwise, width='stretch', hide_index=True)
        else:
            st.write("No track-wise statistics available.")

    with tab_status:
        if status_wise is not None and not status_wise.empty:
            st.dataframe(status_wise, width='stretch', hide_index=True)
        else:
            st.write("No status-wise statistics available.")

    with tab_corr:
        if corr is not None and not corr.empty:
            corr_display = corr.set_index(corr.columns[0]) if corr.columns[0] not in df.select_dtypes("number").columns else corr
            st.dataframe(
                corr_display.style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1),
                width='stretch',
            )
        else:
            st.write("No correlation matrix available.")
            