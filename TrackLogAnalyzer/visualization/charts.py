"""
visualization/charts.py

Generates every required chart for the track-log project and saves each
one as a PNG under data/processed/visualizations/.

Design goals (per project requirements):
    1. Reusable functions: a metric-vs-time plot and a distribution plot
       are each written ONCE and reused for every column that needs one
       (Quality/Velocity/SNR/UpdateRate vs time; Quality/SNR/Velocity
       distributions), rather than copy-pasted per column.
    2. Numeric columns for histograms/box plots/correlation heatmap are
       auto-detected via dtype - no hardcoded column lists there.
    3. Plotly is used for interactive charts (time series, trajectories,
       scatter, heatmap, distributions); Matplotlib is used for the bulk
       per-feature histogram/box-plot grid, where a lightweight static
       image is more appropriate than an interactive one.
    4. This module is independent of the ML modules (Phase 6+) - it only
       ever reads a cleaned DataFrame and writes image files. It has no
       knowledge of Isolation Forest, anomaly scores, or any future
       ml/ package.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib
matplotlib.use("Agg")  # headless backend - safe for scripts without a display
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

logger = logging.getLogger(__name__)

PLOTLY_TEMPLATE = "plotly_white"


class ChartGenerator:
    """Builds and saves every required visualization for a cleaned
    track-log DataFrame.

    Usage:
        gen = ChartGenerator(output_dir="data/processed/visualizations")
        saved_files = gen.generate_all(cleaned_df)
    """

    def __init__(
        self,
        output_dir: Union[str, Path] = "data/processed/visualizations",
        id_col: str = "TrackID",
        timestamp_col: str = "Timestamp",
        status_col: str = "TrackStatus",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.id_col = id_col
        self.timestamp_col = timestamp_col
        self.status_col = status_col

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _numeric_columns(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
        exclude = exclude or []
        return [c for c in df.select_dtypes(include="number").columns if c not in exclude]

    def _save_plotly(self, fig: go.Figure, filename: str) -> Path:
        path = self.output_dir / filename
        try:
            fig.write_image(str(path), scale=2)
            logger.info(f"Saved '{path}'.")
        except Exception as exc:  # pragma: no cover - depends on kaleido install
            logger.error(
                f"Could not save '{path}' as PNG (is 'kaleido' installed?): {exc}"
            )
        return path

    def _save_matplotlib(self, fig: Figure, filename: str) -> Path:
     path = self.output_dir / filename
     fig.savefig(path, dpi=150, bbox_inches="tight")
     plt.close(fig)
     logger.info(f"Saved '{path}'.")
     return path

    # ------------------------------------------------------------------
    # Reusable chart builders (each used for multiple columns)
    # ------------------------------------------------------------------

    def plot_metric_vs_time(self, df: pd.DataFrame, metric_col: str) -> go.Figure:
        """Reusable line chart: any numeric metric over time, one line
        per track. Used for Quality, Velocity, SNR, and UpdateRate."""
        df_sorted = df.sort_values([self.id_col, self.timestamp_col]).copy()
        df_sorted[self.id_col] = df_sorted[self.id_col].astype(str)
        fig = px.line(
            df_sorted,
            x=self.timestamp_col,
            y=metric_col,
            color=self.id_col,
            line_group=self.id_col,
            template=PLOTLY_TEMPLATE,
            title=f"{metric_col} vs Time (per Track)",
        )
        fig.update_layout(
            xaxis_title="Time",
            yaxis_title=metric_col,
            legend_title=self.id_col,
            xaxis=dict(showgrid=True),
            yaxis=dict(showgrid=True),
        )
        if df_sorted[self.id_col].nunique() > 10:
            fig.update_layout(showlegend=False)
        self._save_plotly(fig, f"{metric_col.lower()}_vs_time.png")
        return fig

    def plot_distribution(self, df: pd.DataFrame, col: str) -> go.Figure:
        """Reusable interactive distribution (histogram) chart. Used for
        Quality, SNR, and Velocity distributions specifically."""
        fig = px.histogram(
            df,
            x=col,
            nbins=40,
            template=PLOTLY_TEMPLATE,
            title=f"{col} Distribution",
            marginal="box",
        )
        fig.update_layout(
            xaxis_title=col,
            yaxis_title="Frequency",
            bargap=0.05,
            xaxis=dict(showgrid=True),
            yaxis=dict(showgrid=True),
        )
        self._save_plotly(fig, f"{col.lower()}_distribution.png")
        return fig

    # ------------------------------------------------------------------
    # Individual required charts
    # ------------------------------------------------------------------

    def plot_trackstatus_timeline(self, df: pd.DataFrame) -> go.Figure:
        """Event timeline: which track had which status at which time.
        Only tracks that ever leave CONFIRMED are visually distinct, but
        all tracks are shown on the y-axis for context."""
        df_sorted = df.sort_values(self.timestamp_col).copy()
        fig = px.scatter(
            df_sorted,
            x=self.timestamp_col,
            y=self.id_col,
            color=self.status_col,
            template=PLOTLY_TEMPLATE,
            title="TrackStatus Timeline",
            color_discrete_map={"CONFIRMED": "#2ca02c", "COASTING": "#ff7f0e", "LOST": "#d62728"},
        )
        fig.update_traces(marker=dict(size=4))
        fig.update_layout(
            xaxis_title="Time",
            yaxis_title=self.id_col,
            legend_title=self.status_col,
            xaxis=dict(showgrid=True),
            yaxis=dict(showgrid=True),
        )
        self._save_plotly(fig, "trackstatus_timeline.png")
        return fig

    def plot_track_trajectory(self, df: pd.DataFrame) -> go.Figure:
        """Latitude vs Longitude trajectory, one line per track."""
        df_sorted = df.sort_values([self.id_col, self.timestamp_col]).copy()
        df_sorted[self.id_col] = df_sorted[self.id_col].astype(str)
        fig = px.line(
            df_sorted,
            x="Longitude",
            y="Latitude",
            color=self.id_col,
            line_group=self.id_col,
            template=PLOTLY_TEMPLATE,
            title="Track Trajectory (Latitude vs Longitude)",
        )
        fig.update_layout(
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            legend_title=self.id_col,
            xaxis=dict(showgrid=True),
            yaxis=dict(showgrid=True),
        )
        if df_sorted[self.id_col].nunique() > 10:
            fig.update_layout(showlegend=False)
        self._save_plotly(fig, "track_trajectory.png")
        return fig

    def plot_range_azimuth_scatter(self, df: pd.DataFrame) -> go.Figure:
        """Range vs Azimuth scatter, colored by TrackStatus to make the
        rare COASTING/LOST points visible against the CONFIRMED bulk."""
        fig = px.scatter(
            df,
            x="Azimuth",
            y="Range",
            color=self.status_col,
            template=PLOTLY_TEMPLATE,
            title="Range vs Azimuth",
            opacity=0.6,
            color_discrete_map={"CONFIRMED": "#2ca02c", "COASTING": "#ff7f0e", "LOST": "#d62728"},
        )
        fig.update_layout(
            xaxis_title="Azimuth (degrees)",
            yaxis_title="Range (meters)",
            legend_title=self.status_col,
            xaxis=dict(showgrid=True),
            yaxis=dict(showgrid=True),
        )
        self._save_plotly(fig, "range_vs_azimuth.png")
        return fig

    def plot_correlation_heatmap(self, df: pd.DataFrame) -> go.Figure:
        """Correlation heatmap across all auto-detected numeric columns."""
        numeric_cols = self._numeric_columns(df)
        corr = df[numeric_cols].corr().round(2)
        fig = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            template=PLOTLY_TEMPLATE,
            title="Correlation Heatmap",
        )
        fig.update_layout(xaxis_title="Feature", yaxis_title="Feature")
        self._save_plotly(fig, "correlation_heatmap.png")
        return fig

    def plot_trackstatus_distribution(self, df: pd.DataFrame) -> go.Figure:
        """Bar chart of record counts per TrackStatus."""
        counts = df[self.status_col].value_counts().reset_index()
        counts.columns = [self.status_col, "count"]
        fig = px.bar(
            counts,
            x=self.status_col,
            y="count",
            color=self.status_col,
            template=PLOTLY_TEMPLATE,
            title="Track Status Distribution",
            text="count",
            color_discrete_map={"CONFIRMED": "#2ca02c", "COASTING": "#ff7f0e", "LOST": "#d62728"},
        )
        fig.update_layout(
            xaxis_title="Track Status",
            yaxis_title="Record Count",
            showlegend=False,
            xaxis=dict(showgrid=True),
            yaxis=dict(showgrid=True),
        )
        self._save_plotly(fig, "trackstatus_distribution.png")
        return fig

    def plot_all_histograms(self, df: pd.DataFrame) -> Dict[str, Path]:
        """Matplotlib histogram for every numeric column, one PNG each."""
        saved = {}
        for col in self._numeric_columns(df, exclude=[self.id_col]):
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df[col].dropna(), bins=40, color="#4C72B0", edgecolor="black")
            ax.set_title(f"Histogram of {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")
            ax.grid(True, alpha=0.3)
            saved[col] = self._save_matplotlib(fig, f"histogram_{col.lower()}.png")
        return saved

    def plot_all_boxplots(self, df: pd.DataFrame) -> Dict[str, Path]:
        """Matplotlib box plot for every numeric column, one PNG each."""
        saved = {}
        for col in self._numeric_columns(df, exclude=[self.id_col]):
            fig, ax = plt.subplots(figsize=(4, 5))
            ax.boxplot(df[col].dropna(), vert=True, patch_artist=True,
                       boxprops=dict(facecolor="#4C72B0", alpha=0.7))
            ax.set_title(f"Box Plot of {col}")
            ax.set_ylabel(col)
            ax.grid(True, alpha=0.3)
            saved[col] = self._save_matplotlib(fig, f"boxplot_{col.lower()}.png")
        return saved

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def generate_all(self, df: pd.DataFrame) -> Dict[str, Union[Path, Dict[str, Path]]]:
        """Generate and save every required visualization. Returns a dict
        mapping chart name -> saved file path (or dict of paths for the
        per-feature histogram/box-plot groups)."""
        saved: Dict[str, Union[Path, Dict[str, Path]]] = {}

        for metric in ("Quality", "Velocity", "SNR", "UpdateRate"):
            self.plot_metric_vs_time(df, metric)
            saved[f"{metric.lower()}_vs_time"] = self.output_dir / f"{metric.lower()}_vs_time.png"

        self.plot_trackstatus_timeline(df)
        saved["trackstatus_timeline"] = self.output_dir / "trackstatus_timeline.png"

        self.plot_track_trajectory(df)
        saved["track_trajectory"] = self.output_dir / "track_trajectory.png"

        self.plot_range_azimuth_scatter(df)
        saved["range_vs_azimuth"] = self.output_dir / "range_vs_azimuth.png"

        self.plot_correlation_heatmap(df)
        saved["correlation_heatmap"] = self.output_dir / "correlation_heatmap.png"

        self.plot_trackstatus_distribution(df)
        saved["trackstatus_distribution"] = self.output_dir / "trackstatus_distribution.png"

        for col in ("Quality", "SNR", "Velocity"):
            self.plot_distribution(df, col)
            saved[f"{col.lower()}_distribution"] = self.output_dir / f"{col.lower()}_distribution.png"

        saved["histograms"] = self.plot_all_histograms(df)
        saved["boxplots"] = self.plot_all_boxplots(df)

        logger.info(f"All visualizations generated and saved to '{self.output_dir}'.")
        return saved


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    input_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/track_log_cleaned.csv"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "data/processed/visualizations"

    cleaned_df = pd.read_csv(input_path, parse_dates=["Timestamp"])
    if "TrackStatus" in cleaned_df.columns:
        cleaned_df["TrackStatus"] = cleaned_df["TrackStatus"].astype("category")

    generator = ChartGenerator(output_dir=output_dir)
    results = generator.generate_all(cleaned_df)

    print(f"\nGenerated {len(results)} chart group(s) in '{output_dir}'.")