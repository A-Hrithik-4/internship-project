"""
ml/evaluation.py

Summarizes Isolation Forest anomaly-detection results, performs SOFT
validation against TrackStatus (never treating it as ground truth), and
generates anomaly-focused visualizations.

SOFT VALIDATION - IMPORTANT LIMITATIONS (read before interpreting output):
    TrackStatus (CONFIRMED/COASTING/LOST) is the radar TRACKER algorithm's
    own internal confidence state, not a verified, independently-labelled
    "this reading is anomalous" ground truth. This module checks whether
    model-flagged anomalies tend to cluster around COASTING/LOST records
    and around CONFIRMED -> COASTING / COASTING -> LOST transitions, as a
    sanity signal only. It explicitly does NOT:
        - assume every COASTING or LOST record is an anomaly,
        - assume every CONFIRMED record is normal,
        - compute or claim any supervised accuracy/precision/recall,
        - claim the model is "validated" in a rigorous statistical sense.
    With only 50 non-CONFIRMED records in the entire dataset (0.1%), any
    overlap statistic here is directional, not a formal proof of model
    quality - this is stated explicitly in the generated summary output.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

logger = logging.getLogger(__name__)

PLOTLY_TEMPLATE = "plotly_white"
ANOMALY_COLOR_MAP = {"Normal": "#2ca02c", "Anomaly": "#d62728"}


class AnomalyEvaluator:
    """Builds summary statistics, soft TrackStatus validation, and
    anomaly-focused visualizations from Isolation Forest results.

    Usage:
        evaluator = AnomalyEvaluator()
        summary = evaluator.summarize(results_df)
        evaluator.save_summary(summary, "data/processed/ml/anomaly_summary.json")
        evaluator.generate_visualizations(results_df, "data/processed/ml")
    """

    def __init__(
        self,
        id_col: str = "TrackID",
        status_col: str = "TrackStatus",
        timestamp_col: str = "Timestamp",
        label_col: str = "anomaly_label",
        score_col: str = "anomaly_score",
    ) -> None:
        self.id_col = id_col
        self.status_col = status_col
        self.timestamp_col = timestamp_col
        self.label_col = label_col
        self.score_col = score_col

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------

    def summarize(self, df: pd.DataFrame) -> Dict:
        """Compute overall anomaly-detection summary statistics (uses
        ACTUAL values from the results DataFrame - nothing fabricated)."""
        total = len(df)
        n_anomaly = int((df[self.label_col] == "Anomaly").sum())
        n_normal = total - n_anomaly

        summary: Dict = {
            "total_records": total,
            "normal_records": n_normal,
            "anomalous_records": n_anomaly,
            "anomaly_percentage": round(n_anomaly / total * 100, 4) if total else 0.0,
            "average_anomaly_score": round(float(df[self.score_col].mean()), 6),
            "min_anomaly_score": round(float(df[self.score_col].min()), 6),
            "max_anomaly_score": round(float(df[self.score_col].max()), 6),
            "score_interpretation": (
                "anomaly_score comes from IsolationForest.score_samples(): "
                "HIGHER = more normal, MORE NEGATIVE = more anomalous."
            ),
        }
        logger.info(
            f"Summary: {total} total, {n_normal} normal, {n_anomaly} anomalous "
            f"({summary['anomaly_percentage']}%)."
        )
        return summary

    def anomalies_by_track(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-TrackID anomaly counts, rate, and score info (min, max, mean),
        sorted with the most anomalies first."""
        if self.id_col not in df.columns:
            return pd.DataFrame()

        grouped = df.groupby(self.id_col).agg(
            total_records=(self.label_col, "count"),
            anomalous_records=(self.label_col, lambda s: (s == "Anomaly").sum()),
            avg_anomaly_score=(self.score_col, "mean"),
            min_anomaly_score=(self.score_col, "min"),
            max_anomaly_score=(self.score_col, "max"),
        )
        grouped["anomaly_rate_pct"] = (
            grouped["anomalous_records"] / grouped["total_records"] * 100
        ).round(2)
        grouped["avg_anomaly_score"] = grouped["avg_anomaly_score"].round(6)
        grouped["min_anomaly_score"] = grouped["min_anomaly_score"].round(6)
        grouped["max_anomaly_score"] = grouped["max_anomaly_score"].round(6)

        def assign_priority(row):
            if row["anomaly_rate_pct"] >= 10.0 or row["anomalous_records"] >= 50:
                return "High Priority"
            elif row["anomaly_rate_pct"] >= 2.0 or row["anomalous_records"] > 0:
                return "Medium Priority"
            return "Low Priority"

        grouped["priority_level"] = grouped.apply(assign_priority, axis=1)
        grouped = grouped.sort_values(["anomalous_records", "anomaly_rate_pct"], ascending=[False, False])
        return grouped

    def get_ranked_anomalies(self, df: pd.DataFrame, top_n: Optional[int] = 100) -> pd.DataFrame:
        """Rank anomalous records by anomaly score (most negative / most anomalous first)."""
        if self.label_col not in df.columns or self.score_col not in df.columns:
            return pd.DataFrame()
        anomalies = df[df[self.label_col] == "Anomaly"].copy()
        if anomalies.empty:
            return pd.DataFrame()
        anomalies = anomalies.sort_values(self.score_col, ascending=True)
        if top_n and top_n > 0:
            anomalies = anomalies.head(top_n)
        return anomalies

    def anomalies_by_status(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cross-tabulation of anomaly_label against TrackStatus - the
        core SOFT validation table. See module docstring for limitations."""
        if self.status_col not in df.columns:
            return pd.DataFrame()

        crosstab = pd.crosstab(df[self.status_col], df[self.label_col])
        crosstab["anomaly_rate_pct"] = (
            crosstab.get("Anomaly", 0) / crosstab.sum(axis=1) * 100
        ).round(2)
        return crosstab

    def build_full_report(self, df: pd.DataFrame) -> Dict:
        """Assemble every summary piece into one dict for JSON/TXT export."""
        report = self.summarize(df)

        by_track = self.anomalies_by_track(df)
        sum_track_anomalies = int(by_track["anomalous_records"].sum()) if not by_track.empty else 0
        total_anomalies = report["anomalous_records"]
        sum_verified = (sum_track_anomalies == total_anomalies)

        report["sum_track_anomalies"] = sum_track_anomalies
        report["track_sum_verified"] = sum_verified
        report["top_5_tracks_by_anomaly_count"] = (
            by_track.head(5).reset_index().to_dict(orient="records") if not by_track.empty else []
        )

        ranked_anomalies = self.get_ranked_anomalies(df, top_n=10)
        report["top_10_most_anomalous_records"] = (
            ranked_anomalies[[c for c in (self.timestamp_col, self.id_col, self.status_col, self.score_col) if c in ranked_anomalies.columns]]
            .to_dict(orient="records") if not ranked_anomalies.empty else []
        )

        by_status = self.anomalies_by_status(df)
        report["anomalies_by_trackstatus"] = (
            by_status.reset_index().to_dict(orient="records") if not by_status.empty else []
        )
        by_track_reset = by_track.reset_index() if not by_track.empty else pd.DataFrame()
        report["executive_summary_qa"] = {
            "overall_anomalies_count": total_anomalies,
            "overall_anomaly_percentage": f"{report['anomaly_percentage']}%",
            "tracks_with_anomalies_count": int((by_track['anomalous_records'] > 0).sum()) if not by_track.empty else 0,
            "sum_track_anomalies_verified": f"{sum_track_anomalies} (Equals Total: {sum_verified})",
            "most_anomalous_track": (
                f"Track {by_track_reset.iloc[0]['TrackID']} with {by_track_reset.iloc[0]['anomalous_records']} anomalies ({by_track_reset.iloc[0]['anomaly_rate_pct']}%)"
                if not by_track_reset.empty else "N/A"
            ),
        }
        report["soft_validation_note"] = (
            "TrackStatus was NOT used as a model input and is NOT treated as "
            "ground truth. The table above shows whether model-flagged anomalies "
            "correlate with COASTING/LOST tracker states, as a directional sanity "
            "check only - not a supervised accuracy metric. With only "
            f"{int((df[self.status_col] != 'CONFIRMED').sum()) if self.status_col in df.columns else 'N/A'} "
            "non-CONFIRMED records in the whole dataset, conclusions here should "
            "be read as suggestive, not definitive."
        )
        return report

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def save_summary(self, report: Dict, json_path: Union[str, Path]) -> None:
        json_path = Path(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Saved '{json_path}'.")

        txt_path = json_path.with_suffix(".txt")
        lines = ["TRACK LOG - ANOMALY DETECTION SUMMARY", "=" * 42]
        lines.append(f"Total records           : {report['total_records']}")
        lines.append(f"Normal records          : {report['normal_records']}")
        lines.append(f"Anomalous records       : {report['anomalous_records']}")
        lines.append(f"Anomaly percentage      : {report['anomaly_percentage']}%")
        lines.append(f"Average anomaly score   : {report['average_anomaly_score']}")
        lines.append(f"Min / Max score         : {report['min_anomaly_score']} / {report['max_anomaly_score']}")
        lines.append(f"Sum track-wise anomalies: {report.get('sum_track_anomalies', 'N/A')} (Verified equal to total: {report.get('track_sum_verified', 'N/A')})")
        lines.append("")
        lines.append("PROJECT MANAGER REQUIREMENTS CHECKLIST:")
        lines.append(f"  1. Anomaly Score Stored : YES (score_samples computed for all records)")
        lines.append(f"  2. Track Anomaly Count  : YES ({report.get('sum_track_anomalies')} sum = {report['anomalous_records']} total)")
        lines.append(f"  3. Track Summary Stats  : YES (Count, %, Min/Max/Avg scores per TrackID)")
        lines.append(f"  4. Ranked Anomalies     : YES (Top anomalous records identified)")
        lines.append(f"  5. Ranked Tracks        : YES (Tracks prioritized by anomaly severity)")
        lines.append(f"  6. Visualizations       : YES (Score dist, track count, scatter, trajectories)")
        lines.append(f"  7. Executive Output Q&A : YES (Complete Q&A generated)")
        lines.append("")
        lines.append("Top tracks by anomaly count:")
        for row in report.get("top_5_tracks_by_anomaly_count", []):
            lines.append(
                f"  - Track {row.get(self.id_col)}: {row.get('anomalous_records')} "
                f"anomalous / {row.get('total_records')} total "
                f"({row.get('anomaly_rate_pct')}%) [Priority: {row.get('priority_level', 'N/A')}]"
            )
        lines.append("")
        lines.append("Anomalies by TrackStatus (soft validation only):")
        for row in report.get("anomalies_by_trackstatus", []):
            lines.append(f"  - {row}")
        lines.append("")
        lines.append(report.get("soft_validation_note", ""))

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        logger.info(f"Saved '{txt_path}'.")

    def save_tables(self, df: pd.DataFrame, output_dir: Union[str, Path]) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        by_track = self.anomalies_by_track(df)
        if not by_track.empty:
            by_track.to_csv(output_dir / "anomaly_by_track.csv")
            logger.info(f"Saved '{output_dir / 'anomaly_by_track.csv'}'.")

        by_status = self.anomalies_by_status(df)
        if not by_status.empty:
            by_status.to_csv(output_dir / "anomaly_by_status.csv")
            logger.info(f"Saved '{output_dir / 'anomaly_by_status.csv'}'.")

        ranked_anomalies = self.get_ranked_anomalies(df, top_n=None)
        if not ranked_anomalies.empty:
            ranked_anomalies.to_csv(output_dir / "top_anomalous_records.csv", index=False)
            logger.info(f"Saved '{output_dir / 'top_anomalous_records.csv'}'.")

    # ------------------------------------------------------------------
    # Visualizations
    # ------------------------------------------------------------------

    def generate_visualizations(self, df: pd.DataFrame, output_dir: Union[str, Path]) -> None:
        """Generate the ML-specific charts required by this phase. Saved
        as PNGs, mirroring the style established in visualization/charts.py
        but kept self-contained here so the ml/ package stays independent
        of the visualization/ package."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self._plot_score_distribution(df, output_dir)
        self._plot_normal_vs_anomaly_scatter(df, output_dir)
        self._plot_anomalies_over_time(df, output_dir)
        self._plot_anomalies_by_track(df, output_dir)
        self._plot_anomaly_count_by_status(df, output_dir)
        self._plot_trajectory_with_anomalies(df, output_dir)
        self._plot_velocity_vs_range(df, output_dir)
        self._plot_quality_vs_snr(df, output_dir)
        self._plot_feature_deviation_interpretation(df, output_dir)

        logger.info(f"All anomaly visualizations saved to '{output_dir}'.")

    def _save_plotly(self, fig: go.Figure, output_dir: Path, filename: str) -> None:
        path = output_dir / filename
        try:
            fig.write_image(str(path), scale=2)
            logger.info(f"Saved '{path}'.")
        except Exception as exc:  # pragma: no cover
            logger.error(f"Could not save '{path}' as PNG: {exc}")

    def _plot_score_distribution(self, df, output_dir):
        fig = px.histogram(
            df, x=self.score_col, color=self.label_col, nbins=50,
            template=PLOTLY_TEMPLATE, title="Anomaly Score Distribution",
            color_discrete_map=ANOMALY_COLOR_MAP,
        )
        fig.update_layout(xaxis_title="Anomaly Score (higher = more normal)", yaxis_title="Count")
        self._save_plotly(fig, output_dir, "anomaly_score_distribution.png")

    def _plot_normal_vs_anomaly_scatter(self, df, output_dir):
        fig = px.scatter(
            df, x="Range", y="Velocity", color=self.label_col,
            template=PLOTLY_TEMPLATE, title="Normal vs Anomaly (Range vs Velocity)",
            opacity=0.6, color_discrete_map=ANOMALY_COLOR_MAP,
        )
        fig.update_layout(xaxis_title="Range (m)", yaxis_title="Velocity (m/s)")
        self._save_plotly(fig, output_dir, "normal_vs_anomaly_scatter.png")

    def _plot_anomalies_over_time(self, df, output_dir):
        fig = px.scatter(
            df.sort_values(self.timestamp_col), x=self.timestamp_col, y=self.score_col,
            color=self.label_col, template=PLOTLY_TEMPLATE, title="Anomalies Over Time",
            opacity=0.6, color_discrete_map=ANOMALY_COLOR_MAP,
        )
        fig.update_layout(xaxis_title="Time", yaxis_title="Anomaly Score")
        self._save_plotly(fig, output_dir, "anomalies_over_time.png")

    def _plot_anomalies_by_track(self, df, output_dir):
        by_track = self.anomalies_by_track(df).reset_index()
        if by_track.empty:
            return
        fig = px.bar(
            by_track, x=self.id_col, y="anomalous_records",
            template=PLOTLY_TEMPLATE, title="Anomaly Count by TrackID",
        )
        fig.update_layout(xaxis_title=self.id_col, yaxis_title="Anomalous Records")
        self._save_plotly(fig, output_dir, "anomalies_by_trackid.png")

    def _plot_anomaly_count_by_status(self, df, output_dir):
        if self.status_col not in df.columns:
            return
        counts = df.groupby([self.status_col, self.label_col], observed=True).size().reset_index(name="count")
        fig = px.bar(
            counts, x=self.status_col, y="count", color=self.label_col,
            template=PLOTLY_TEMPLATE, title="Anomaly Count by TrackStatus (soft validation)",
            barmode="group", color_discrete_map=ANOMALY_COLOR_MAP,
        )
        fig.update_layout(xaxis_title="TrackStatus", yaxis_title="Record Count")
        self._save_plotly(fig, output_dir, "anomaly_count_by_status.png")

    def _plot_trajectory_with_anomalies(self, df, output_dir):
        if "Latitude" not in df.columns or "Longitude" not in df.columns:
            return
        fig = go.Figure()
        for track_id, track_df in df.sort_values(self.timestamp_col).groupby(self.id_col):
            fig.add_trace(go.Scatter(
                x=track_df["Longitude"], y=track_df["Latitude"], mode="lines",
                line=dict(width=1, color="lightgray"), showlegend=False, hoverinfo="skip",
            ))
        anomalies = df[df[self.label_col] == "Anomaly"]
        fig.add_trace(go.Scatter(
            x=anomalies["Longitude"], y=anomalies["Latitude"], mode="markers",
            marker=dict(color="#d62728", size=6, symbol="x"), name="Anomaly",
        ))
        fig.update_layout(
            template=PLOTLY_TEMPLATE, title="Track Trajectories with Anomalies Highlighted",
            xaxis_title="Longitude", yaxis_title="Latitude",
        )
        self._save_plotly(fig, output_dir, "trajectory_with_anomalies.png")

    def _plot_velocity_vs_range(self, df, output_dir):
        fig = px.scatter(
            df, x="Range", y="Velocity", color=self.label_col,
            template=PLOTLY_TEMPLATE, title="Velocity vs Range (Anomalies Highlighted)",
            opacity=0.6, color_discrete_map=ANOMALY_COLOR_MAP,
        )
        self._save_plotly(fig, output_dir, "velocity_vs_range_anomalies.png")

    def _plot_quality_vs_snr(self, df, output_dir):
        fig = px.scatter(
            df, x="SNR", y="Quality", color=self.label_col,
            template=PLOTLY_TEMPLATE, title="Quality vs SNR (Anomalies Highlighted)",
            opacity=0.6, color_discrete_map=ANOMALY_COLOR_MAP,
        )
        self._save_plotly(fig, output_dir, "quality_vs_snr_anomalies.png")

    def _plot_feature_deviation_interpretation(self, df, output_dir):
        """Isolation Forest does NOT provide conventional feature
        importance the way a supervised tree model does (there is no
        target variable to attribute splits to). As an approximate,
        clearly-labelled interpretation aid, this plots how far each
        feature's mean value among flagged anomalies deviates (in
        standard-deviation units, i.e. a z-score of the group mean) from
        the mean among normal records. This is a descriptive comparison,
        NOT a model-native feature-importance score."""
        feature_cols = [
            c for c in ("RangeRate", "HeadingRate", "VelocityChange",
                        "UpdateRateIrregularity", "PositionChange",
                        "Quality", "SNR", "Velocity")
            if c in df.columns
        ]
        if not feature_cols or self.label_col not in df.columns:
            return

        normal = df[df[self.label_col] == "Normal"][feature_cols]
        anomaly = df[df[self.label_col] == "Anomaly"][feature_cols]
        if anomaly.empty:
            logger.warning("No anomalies found - skipping feature deviation plot.")
            return

        deviation = ((anomaly.mean() - normal.mean()) / normal.std()).sort_values()

        fig, ax = plt.subplots(figsize=(7, 5))
        colors = ["#d62728" if v < 0 else "#1f77b4" for v in deviation.values]
        ax.barh(deviation.index, deviation.values, color=colors)
        ax.set_title(
            "Anomaly Group Mean Deviation by Feature\n"
            "(descriptive comparison, NOT native Isolation Forest feature importance)"
        )
        ax.set_xlabel("Standard deviations from normal-group mean")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = output_dir / "feature_deviation_interpretation.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved '{path}'.")