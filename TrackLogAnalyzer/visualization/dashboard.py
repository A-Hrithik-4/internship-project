"""
visualization/dashboard.py

Combines every INTERACTIVE chart from visualization.charts.ChartGenerator
into a single self-contained HTML dashboard the user can open in a
browser and explore (zoom, pan, toggle legend entries, hover tooltips).

Static, per-feature Matplotlib charts (the histogram/box-plot grid) are
intentionally excluded here - they are not interactive, and are already
saved individually as PNGs by ChartGenerator. This module only concerns
itself with assembling the interactive Plotly figures.

Design goals:
    - Independent of any future ML module: this file only imports
      visualization.charts and pandas. It has no knowledge of Isolation
      Forest, anomaly scores, or the ml/ package, and will not need to
      change when that package is built.
    - Reuses ChartGenerator's figure-building methods rather than
      duplicating chart logic - this module is purely an assembly step.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Union

import pandas as pd
import plotly.graph_objects as go

from visualization.charts import ChartGenerator

logger = logging.getLogger(__name__)


class DashboardBuilder:
    """Assembles all interactive Plotly charts into one combined HTML
    dashboard file.

    Usage:
        builder = DashboardBuilder(chart_generator)
        builder.build(cleaned_df, output_path="data/processed/visualizations/dashboard.html")
    """

    def __init__(self, chart_generator: ChartGenerator) -> None:
        """
        Args:
            chart_generator: a ChartGenerator instance, reused here so the
                dashboard's figures are built with the exact same styling,
                column names, and logic as the individually-saved PNGs.
        """
        self.chart_generator = chart_generator

    def _collect_figures(self, df: pd.DataFrame) -> List[Tuple[str, go.Figure]]:
        """Build every interactive figure and pair it with a section title."""
        gen = self.chart_generator
        figures: List[Tuple[str, go.Figure]] = [
            ("Quality vs Time", gen.plot_metric_vs_time(df, "Quality")),
            ("Velocity vs Time", gen.plot_metric_vs_time(df, "Velocity")),
            ("SNR vs Time", gen.plot_metric_vs_time(df, "SNR")),
            ("UpdateRate vs Time", gen.plot_metric_vs_time(df, "UpdateRate")),
            ("TrackStatus Timeline", gen.plot_trackstatus_timeline(df)),
            ("Track Trajectory", gen.plot_track_trajectory(df)),
            ("Range vs Azimuth", gen.plot_range_azimuth_scatter(df)),
            ("Correlation Heatmap", gen.plot_correlation_heatmap(df)),
            ("Track Status Distribution", gen.plot_trackstatus_distribution(df)),
            ("Quality Distribution", gen.plot_distribution(df, "Quality")),
            ("SNR Distribution", gen.plot_distribution(df, "SNR")),
            ("Velocity Distribution", gen.plot_distribution(df, "Velocity")),
        ]
        return figures

    def build(
        self, df: pd.DataFrame, output_path: Union[str, Path] = "data/processed/visualizations/dashboard.html"
    ) -> Path:
        """Build the combined dashboard and save it as a single HTML file.

        Args:
            df: cleaned track-log DataFrame.
            output_path: where to save the combined dashboard HTML file.

        Returns:
            The path the dashboard was saved to.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        figures = self._collect_figures(df)

        html_parts = [
            "<html><head>",
            "<title>Track Log Analysis Dashboard</title>",
            "<style>",
            "body { font-family: Arial, sans-serif; background:#fafafa; margin:0; padding:20px; }",
            "h1 { text-align:center; color:#222; }",
            "h2 { color:#333; border-bottom:1px solid #ddd; padding-bottom:6px; }",
            ".chart-block { background:#fff; border-radius:8px; padding:16px; margin-bottom:24px; "
            "box-shadow:0 1px 3px rgba(0,0,0,0.1); }",
            "</style>",
            "</head><body>",
            "<h1>Track Log Analysis Dashboard</h1>",
        ]

        for i, (title, fig) in enumerate(figures):
            include_js = "cdn" if i == 0 else False
            fig_html = fig.to_html(full_html=False, include_plotlyjs=include_js)
            html_parts.append(
                f'<div class="chart-block"><h2>{title}</h2>{fig_html}</div>'
            )

        html_parts.append("</body></html>")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(html_parts))

        logger.info(f"Dashboard with {len(figures)} interactive chart(s) saved to '{output_path}'.")
        return output_path


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    input_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/track_log_cleaned.csv"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "data/processed/visualizations/dashboard.html"

    cleaned_df = pd.read_csv(input_path, parse_dates=["Timestamp"])
    if "TrackStatus" in cleaned_df.columns:
        cleaned_df["TrackStatus"] = cleaned_df["TrackStatus"].astype("category")

    chart_gen = ChartGenerator(output_dir="data/processed/visualizations")
    dashboard = DashboardBuilder(chart_gen)
    saved_path = dashboard.build(cleaned_df, output_path)

    print(f"\nDashboard saved to: {saved_path}")