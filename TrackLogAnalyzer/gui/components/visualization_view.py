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
        df = st.session_state.get("active_df")
        if df is None:
            df = data_io.load_cleaned_dataset()
        if df is not None:
            with st.spinner("Generating visualization gallery images..."):
                try:
                    from visualization.charts import ChartGenerator
                    ChartGenerator().generate_all(df)
                    groups = data_io.list_visualization_images()
                except Exception as exc:
                    logger.warning(f"Auto-generating visualizations failed: {exc}")
        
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


DISTINCT_50_COLORS = [
    "#e11d48", "#2563eb", "#059669", "#d97706", "#7c3aed", 
    "#0891b2", "#ea580c", "#4f46e5", "#16a34a", "#db2777", 
    "#0284c7", "#ca8a04", "#65a30d", "#9333ea", "#c026d3",
    "#dc2626", "#1d4ed8", "#047857", "#b45309", "#6d28d9", 
    "#0369a1", "#c2410c", "#4338ca", "#15803d", "#be185d", 
    "#075985", "#a16207", "#4d7c0f", "#7e22ce", "#a21caf",
    "#ef4444", "#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", 
    "#06b6d4", "#f97316", "#6366f1", "#22c55e", "#ec4899", 
    "#38bdf8", "#eab308", "#84cc16", "#a855f7", "#d946ef",
    "#f87171", "#60a5fa", "#34d399", "#fbbf24", "#a78bfa"
]


def _render_interactive_explorer(df: pd.DataFrame) -> None:
    if "TrackID" not in df.columns or "Timestamp" not in df.columns:
        st.warning("This dataset is missing TrackID/Timestamp columns needed for the interactive explorer.")
        return

    track_options = sorted(df["TrackID"].unique().tolist())
    color_map = {
        f"Track {tid}": DISTINCT_50_COLORS[i % len(DISTINCT_50_COLORS)]
        for i, tid in enumerate(track_options)
    }
    
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        default_selected = [track_options[0]] if track_options else []
        selected_tracks = st.multiselect(
            "Filter by TrackID (Leave empty to view all)", 
            track_options, 
            default=default_selected
        )
    with col2:
        status_options = sorted(df["TrackStatus"].dropna().unique().tolist()) if "TrackStatus" in df.columns else []
        selected_statuses = st.multiselect("Filter by TrackStatus", status_options, default=[])
    with col3:
        show_all_toggle = st.checkbox("Show All Tracks", value=False)

    if show_all_toggle:
        selected_tracks = []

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

    # 1. Metric vs Time (Grouped cleanly per track with explicit rainbow color map)
    metric = st.selectbox("Metric vs Time", numeric_cols, index=numeric_cols.index("Quality") if "Quality" in numeric_cols else 0)
    sorted_df = filtered.sort_values(["TrackID", "Timestamp"]).copy()
    sorted_df["TrackID_label"] = sorted_df["TrackID"].apply(lambda tid: f"Track {tid}")

    fig = px.line(
        sorted_df, x="Timestamp", y=metric, color="TrackID_label", line_group="TrackID_label",
        color_discrete_map=color_map,
        template=PLOTLY_TEMPLATE, title=f"{metric} vs Time (filtered)",
    )
    fig.update_traces(line=dict(width=2.8))
    fig.update_layout(
        legend_title="TrackID", 
        xaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.06)"), 
        yaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.06)"),
        margin=dict(l=20, r=20, t=40, b=20)
    )
    if sorted_df["TrackID"].nunique() > 10:
        fig.update_layout(showlegend=False)

    st.plotly_chart(fig, width='stretch')

    # 2. Track Trajectory Map (Clean Lat vs Long with explicit rainbow color map)
    if "Latitude" in sorted_df.columns and "Longitude" in sorted_df.columns:
        fig2 = px.line(
            sorted_df, x="Longitude", y="Latitude", color="TrackID_label", line_group="TrackID_label",
            color_discrete_map=color_map,
            template=PLOTLY_TEMPLATE, title="Track Trajectory (Latitude vs Longitude)",
        )
        fig2.update_traces(line=dict(width=2.8))
        fig2.update_layout(
            legend_title="TrackID", 
            xaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.06)"), 
            yaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.06)"),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        if sorted_df["TrackID"].nunique() > 10:
            fig2.update_layout(showlegend=False)

        st.plotly_chart(fig2, width='stretch')

    # 3. Feature Distribution Plot (Multi-color breakdown)
    col_d1, col_d2 = st.columns([2, 1])
    with col_d1:
        dist_col = st.selectbox("Feature Distribution", numeric_cols, index=0, key="dist_feature")
    with col_d2:
        color_by_opt = st.selectbox("Color Distribution By", ["TrackStatus", "TrackID", "Vivid Purple"], index=0, key="dist_color_by")

    if color_by_opt == "TrackStatus" and "TrackStatus" in filtered.columns:
        fig3 = px.histogram(
            filtered, x=dist_col, color="TrackStatus", nbins=40, template=PLOTLY_TEMPLATE,
            color_discrete_map={"CONFIRMED": "#059669", "COASTING": "#d97706", "LOST": "#dc2626"},
            title=f"{dist_col} Distribution by TrackStatus", marginal="box",
            barmode="overlay",
        )
        fig3.update_traces(opacity=0.75)
    elif color_by_opt == "TrackID" and "TrackID_label" in sorted_df.columns:
        fig3 = px.histogram(
            sorted_df, x=dist_col, color="TrackID_label", nbins=40, template=PLOTLY_TEMPLATE,
            color_discrete_map=color_map,
            title=f"{dist_col} Distribution by TrackID", marginal="box",
        )
        if sorted_df["TrackID"].nunique() > 10:
            fig3.update_layout(showlegend=False)
    else:
        fig3 = px.histogram(
            filtered, x=dist_col, nbins=40, template=PLOTLY_TEMPLATE,
            color_discrete_sequence=["#7c3aed"],
            title=f"{dist_col} Distribution", marginal="box",
        )

    fig3.update_layout(margin=dict(l=20, r=20, t=40, b=20))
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