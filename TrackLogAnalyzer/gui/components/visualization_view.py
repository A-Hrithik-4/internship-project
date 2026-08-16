"""
gui/components/visualization_view.py

Visualizations page: a gallery of the pre-generated Phase 5 charts
(fast - no recomputation, no re-running kaleido/PNG export on every
click), plus an "Interactive Explorer" tab where TrackID / TrackStatus /
time-range filters drive lightweight, live Plotly figures.

Design note on why the Interactive Explorer builds its own figures
instead of calling visualization.charts.ChartGenerator directly:
ChartGenerator's plot_* methods always save a PNG via kaleido as a side
effect (by design, for Phase 5's batch-export use case). Calling that on
every filter change in the GUI would force a slow kaleido render each
time a user moves a slider - exactly the kind of "recreate every chart
on every interaction" cost the Phase 7 spec says to avoid. So this page
builds its own small, save-free Plotly figures for the interactive
tab, and reuses ChartGenerator's already-saved PNGs (via data_io) for
the static gallery. No existing Phase 5 code was modified.
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from gui import data_io

PLOTLY_TEMPLATE = "plotly_white"


@st.cache_data(show_spinner=False)
def _filter_df(
    df_json: str, track_ids: tuple, statuses: tuple, start: str, end: str
) -> pd.DataFrame:
    df = pd.read_json(df_json, orient="split")
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df = df[(df["Timestamp"] >= start) & (df["Timestamp"] <= end)]
    if track_ids and "TrackID" in df.columns:
        df = df[df["TrackID"].isin(track_ids)]
    if statuses and "TrackStatus" in df.columns:
        df = df[df["TrackStatus"].isin(statuses)]
    return df


def _render_gallery() -> None:
    groups = data_io.list_visualization_images()
    if not groups:
        st.warning(
            "No pre-generated visualizations found. Run Phase 5 from the terminal:\n\n"
            "`python visualization/charts.py data/processed/track_log_cleaned.csv "
            "data/processed/visualizations`"
        )
        return

    for group_name, paths in groups.items():
        with st.expander(f"{group_name} ({len(paths)})", expanded=(group_name == "Time Series")):
            cols = st.columns(2)
            for i, path in enumerate(paths):
                with cols[i % 2]:
                    st.image(str(path), caption=path.stem.replace("_", " ").title(), width='stretch')

    dashboard_path = data_io.VISUALIZATIONS_DIR / "dashboard.html"
    if dashboard_path.exists():
        with open(dashboard_path, "r", encoding="utf-8") as f:
            st.download_button(
                "Download Full Interactive Dashboard (HTML)",
                data=f.read(),
                file_name="dashboard.html",
                mime="text/html",
            )


def _render_interactive_explorer(df: pd.DataFrame) -> None:
    if "TrackID" not in df.columns or "Timestamp" not in df.columns:
        st.warning("This dataset is missing TrackID/Timestamp columns needed for the interactive explorer.")
        return

    col1, col2 = st.columns(2)
    with col1:
        track_options = sorted(df["TrackID"].unique().tolist())
        selected_tracks = st.multiselect("Filter by TrackID", track_options, default=[])
    with col2:
        status_options = sorted(df["TrackStatus"].dropna().unique().tolist()) if "TrackStatus" in df.columns else []
        selected_statuses = st.multiselect("Filter by TrackStatus", status_options, default=[])

    min_ts, max_ts = df["Timestamp"].min(), df["Timestamp"].max()
    time_range = st.slider(
        "Time range", min_value=min_ts.to_pydatetime(), max_value=max_ts.to_pydatetime(),
        value=(min_ts.to_pydatetime(), max_ts.to_pydatetime()),
    )

    filtered = _filter_df(
        df.to_json(orient="split", date_format="iso"),
        tuple(selected_tracks), tuple(selected_statuses),
        time_range[0].isoformat(), time_range[1].isoformat(),
    )

    st.caption(f"{len(filtered):,} of {len(df):,} rows match the current filters.")
    if filtered.empty:
        st.info("No records match the current filters.")
        return

    numeric_cols = [c for c in filtered.select_dtypes("number").columns if c != "TrackID"]

    metric = st.selectbox("Metric vs Time", numeric_cols, index=numeric_cols.index("Quality") if "Quality" in numeric_cols else 0)
    fig = px.line(
        filtered.sort_values("Timestamp"), x="Timestamp", y=metric, color=filtered["TrackID"].astype(str),
        template=PLOTLY_TEMPLATE, title=f"{metric} vs Time (filtered)",
    )
    fig.update_layout(legend_title="TrackID", xaxis=dict(showgrid=True), yaxis=dict(showgrid=True))
    st.plotly_chart(fig, width='stretch')

    if "Latitude" in filtered.columns and "Longitude" in filtered.columns:
        fig2 = px.line(
            filtered.sort_values("Timestamp"), x="Longitude", y="Latitude", color=filtered["TrackID"].astype(str),
            template=PLOTLY_TEMPLATE, title="Track Trajectory (filtered)",
        )
        st.plotly_chart(fig2, width='stretch')

    dist_col = st.selectbox("Feature Distribution", numeric_cols, index=0, key="dist_feature")
    fig3 = px.histogram(
        filtered, x=dist_col, nbins=40, template=PLOTLY_TEMPLATE,
        title=f"{dist_col} Distribution (filtered)", marginal="box",
    )
    st.plotly_chart(fig3, width='stretch')


def render() -> None:
    st.header("Visualizations")

    tab_gallery, tab_explore = st.tabs(["Gallery", "Interactive Explorer"])

    with tab_gallery:
        _render_gallery()

    with tab_explore:
        df = st.session_state.get("active_df")
        source = st.session_state.get("active_source", "Existing processed dataset")
        if df is None:
            df = data_io.load_cleaned_dataset()
            source = "Existing processed dataset"
        if df is None:
            st.warning("No dataset available for interactive exploration.")
        else:
            st.caption(f"Exploring: {source}")
            _render_interactive_explorer(df)