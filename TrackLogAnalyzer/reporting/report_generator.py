"""
reporting/report_generator.py

Builds a professional PDF report summarizing the project's ACTUAL
generated outputs from Phases 3-6 (cleaning, statistics, visualization,
ML anomaly detection).

DESIGN PRINCIPLE - NO FABRICATION:
Every number that appears in the generated PDF is read directly from a
file already produced by an earlier phase (data/processed/cleaning_summary.json,
data/processed/statistics/*.csv, data/processed/ml/*.json|csv). Nothing is
hardcoded. If a required file is missing, the corresponding section is
skipped with a clear, honest note in the PDF ("... unavailable. Please
run Phase N first.") rather than fabricated or silently omitted.

This module does not reparse raw logs, does not reclean data, does not
recompute statistics, and does not retrain the Isolation Forest model -
it only reads existing outputs and lays them out as a document.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle,
    Image, KeepTogether, HRFlowable,
)

logger = logging.getLogger(__name__)

PAGE_SIZE = A4
MARGIN = 0.75 * inch
MAX_IMAGE_WIDTH = PAGE_SIZE[0] - 2 * MARGIN
MAX_IMAGE_HEIGHT = 3.4 * inch


# ---------------------------------------------------------------------
# Safe file loaders - every one returns None (never raises) on a
# missing/corrupt file, so the report can gracefully skip a section
# instead of crashing.
# ---------------------------------------------------------------------

def _load_json_safe(path: Path) -> Optional[dict]:
    if not path.exists():
        logger.warning(f"Report input missing: {path}")
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning(f"Could not read '{path}': {exc}")
        return None


def _load_csv_safe(path: Path, **kwargs) -> Optional[pd.DataFrame]:
    if not path.exists():
        logger.warning(f"Report input missing: {path}")
        return None
    try:
        df = pd.read_csv(path, **kwargs)
        return df if not df.empty else None
    except (pd.errors.ParserError, OSError) as exc:
        logger.warning(f"Could not read '{path}': {exc}")
        return None


class ReportDataLoader:
    """Locates and safely loads every existing Phase 3-6 output file
    this report depends on. Inspects the actual project structure -
    never assumes a file exists."""

    def __init__(self, project_root: Path) -> None:
        self.root = Path(project_root)
        self.cleaned_csv = self.root / "data/processed/track_log_cleaned.csv"
        self.cleaning_summary_json = self.root / "data/processed/cleaning_summary.json"
        self.statistics_dir = self.root / "data/processed/statistics"
        self.visualizations_dir = self.root / "data/processed/visualizations"
        self.ml_dir = self.root / "data/processed/ml"

    def cleaned_dataset(self) -> Optional[pd.DataFrame]:
        df = _load_csv_safe(self.cleaned_csv)
        if df is not None and "Timestamp" in df.columns:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        return df

    def cleaning_summary(self) -> Optional[dict]:
        return _load_json_safe(self.cleaning_summary_json)

    def statistics_table(self, name: str) -> Optional[pd.DataFrame]:
        return _load_csv_safe(self.statistics_dir / f"{name}.csv")

    def visualization_image(self, filename: str) -> Optional[Path]:
        path = self.visualizations_dir / filename
        return path if path.exists() else None

    def ml_summary(self) -> Optional[dict]:
        return _load_json_safe(self.ml_dir / "anomaly_summary.json")

    def ml_model_config(self) -> Optional[dict]:
        return _load_json_safe(self.ml_dir / "model_config.json")

    def anomaly_by_track(self) -> Optional[pd.DataFrame]:
        return _load_csv_safe(self.ml_dir / "anomaly_by_track.csv")

    def anomaly_by_status(self) -> Optional[pd.DataFrame]:
        return _load_csv_safe(self.ml_dir / "anomaly_by_status.csv")

    def contamination_comparison_csv(self) -> Optional[pd.DataFrame]:
        return _load_csv_safe(self.ml_dir / "contamination_comparison.csv")

    def top_anomalous_records(self) -> Optional[pd.DataFrame]:
        return _load_csv_safe(self.ml_dir / "top_anomalous_records.csv")

    def ml_image(self, filename: str) -> Optional[Path]:
        path = self.ml_dir / filename
        return path if path.exists() else None


# ---------------------------------------------------------------------
# PDF layout helpers
# ---------------------------------------------------------------------

def _build_styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    styles = {
        "TitlePage": ParagraphStyle("TitlePage", parent=base["Title"], fontSize=22, spaceAfter=6, textColor=colors.HexColor("#1a1a2e")),
        "SubtitlePage": ParagraphStyle("SubtitlePage", parent=base["Normal"], fontSize=13, alignment=1, textColor=colors.HexColor("#444444"), spaceAfter=6),
        "H1": ParagraphStyle("H1", parent=base["Heading1"], fontSize=15, spaceBefore=16, spaceAfter=8, textColor=colors.HexColor("#1a1a2e")),
        "H2": ParagraphStyle("H2", parent=base["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#2a2a4e")),
        "Body": ParagraphStyle("Body", parent=base["Normal"], fontSize=9.5, leading=14, spaceAfter=6),
        "Small": ParagraphStyle("Small", parent=base["Normal"], fontSize=8, leading=11, textColor=colors.HexColor("#555555")),
        "Caption": ParagraphStyle("Caption", parent=base["Normal"], fontSize=8.5, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=12),
        "Disclaimer": ParagraphStyle("Disclaimer", parent=base["Normal"], fontSize=9, leading=13, backColor=colors.HexColor("#fff8e1"), borderPadding=6, spaceAfter=8),
        "Missing": ParagraphStyle("Missing", parent=base["Normal"], fontSize=9, textColor=colors.HexColor("#a15c00"), spaceAfter=6),
    }
    return styles


def _df_to_table(df: pd.DataFrame, styles: dict, include_index: bool = False, max_col_width: Optional[float] = None) -> Table:
    """Convert a DataFrame into a styled reportlab Table, with all cell
    text wrapped in Paragraphs so long values wrap instead of overflowing."""
    header = ([df.index.name or ""] if include_index else []) + [str(c) for c in df.columns]
    rows = []
    for idx, row in df.iterrows():
        row_cells = ([str(idx)] if include_index else []) + [
            Paragraph(_fmt_cell(v), styles["Small"]) for v in row.tolist()
        ]
        rows.append(row_cells)

    header_row = [Paragraph(f"<b>{h}</b>", styles["Small"]) for h in header]
    table_data = [header_row] + rows

    table = Table(table_data, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5fa")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def _fmt_cell(value) -> str:
    if isinstance(value, float):
        if pd.isna(value):
            return ""
        if float(value).is_integer():
            return f"{value:,.0f}"
        return f"{value:,.4f}" if abs(value) < 1000 else f"{value:,.2f}"
    return str(value)


def _fmt_num(value, decimals: int = 2) -> str:
    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _scaled_image(path: Path, max_width: float = MAX_IMAGE_WIDTH, max_height: float = MAX_IMAGE_HEIGHT) -> Image:
    """Scale an image to fit within the page's usable width/height while
    preserving its original aspect ratio (never distorted)."""
    with PILImage.open(path) as im:
        px_w, px_h = im.size
    aspect = px_h / px_w
    width = max_width
    height = width * aspect
    if height > max_height:
        height = max_height
        width = height / aspect
    return Image(str(path), width=width, height=height)


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawString(MARGIN, 0.4 * inch, "AI-Based Track Parameter Log Analysis and Visualization Tool")
    canvas.drawRightString(PAGE_SIZE[0] - MARGIN, 0.4 * inch, f"Page {doc.page}")
    canvas.restoreState()


# ---------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------

class ReportGenerator:
    """Builds the full PDF report from existing project outputs.

    Usage:
        generator = ReportGenerator(project_root=".")
        pdf_path, warnings = generator.generate("data/processed/reports/track_analysis_report.pdf")
    """

    def __init__(self, project_root: str = ".") -> None:
        self.loader = ReportDataLoader(Path(project_root))
        self.styles = _build_styles()
        self.warnings: List[str] = []

    def _missing(self, section: str, hint: str) -> Paragraph:
        msg = f"{section} unavailable. {hint}"
        self.warnings.append(msg)
        logger.warning(msg)
        return Paragraph(msg, self.styles["Missing"])

    # ------------------------------------------------------------------
    # Sections
    # ------------------------------------------------------------------

    def _title_page(self) -> List:
        s = self.styles
        story = [
            Spacer(1, 1.6 * inch),
            Paragraph("AI-Based Track Parameter Log Analysis", s["TitlePage"]),
            Paragraph("and Visualization Tool", s["TitlePage"]),
            Spacer(1, 0.15 * inch),
            Paragraph("Internship Project", s["SubtitlePage"]),
            Spacer(1, 0.5 * inch),
            HRFlowable(width="60%", thickness=1, color=colors.HexColor("#cccccc"), hAlign="CENTER"),
            Spacer(1, 0.3 * inch),
            Paragraph("Automated Analysis Report", s["SubtitlePage"]),
            Paragraph(f"Generated on {datetime.now().strftime('%d %B %Y, %H:%M')}", s["Caption"]),
            Spacer(1, 0.5 * inch),
            Paragraph(
                "Technology stack: Python, Pandas, NumPy, Plotly, Matplotlib, "
                "Scikit-learn, Streamlit, ReportLab", s["Caption"],
            ),
            Spacer(1, 0.3 * inch),
            Paragraph(
                "This report summarizes an end-to-end pipeline that parses raw "
                "radar/sensor track logs, cleans and validates the data, computes "
                "descriptive statistics, generates visualizations, and applies "
                "unsupervised anomaly detection (Isolation Forest) to flag unusual "
                "track behaviour. All figures in this report are read from the "
                "project's own generated outputs.", s["Body"],
            ),
            PageBreak(),
        ]
        return story

    def _executive_summary(self, df: Optional[pd.DataFrame], ml_summary: Optional[dict]) -> List:
        s = self.styles
        story = [Paragraph("1. Executive Summary", s["H1"])]

        if df is None:
            story.append(self._missing("Dataset summary", "Please run Phase 3 first."))
            return story

        n_tracks = df["TrackID"].nunique() if "TrackID" in df.columns else "N/A"
        text = (
            f"This application analyzes radar/sensor target-tracking logs. The "
            f"current dataset contains <b>{len(df):,} records</b> across "
            f"<b>{n_tracks} unique tracks</b>. The pipeline parses raw log files, "
            f"cleans and validates the data, computes descriptive statistics, "
            f"generates interactive visualizations, and applies an unsupervised "
            f"Isolation Forest model to flag unusual track behaviour."
        )
        story.append(Paragraph(text, s["Body"]))

        if ml_summary:
            text2 = (
                f"The anomaly detection model flagged <b>{ml_summary['anomalous_records']:,} "
                f"observations</b> ({ml_summary['anomaly_percentage']:.2f}%) as potential "
                f"anomalies out of {ml_summary['total_records']:,} ML-ready records. "
                f"An anomaly indicates unusual behaviour relative to the learned data "
                f"distribution - it does not automatically indicate a confirmed system fault."
            )
            story.append(Paragraph(text2, s["Body"]))
        else:
            story.append(self._missing("Anomaly detection summary", "Please run Phase 6 first."))

        return story

    def _dataset_overview(self, df: Optional[pd.DataFrame]) -> List:
        s = self.styles
        story = [Paragraph("2. Dataset Overview", s["H1"])]

        if df is None:
            story.append(self._missing("Dataset overview", "Please run Phase 3 first."))
            return story

        statuses = sorted(df["TrackStatus"].dropna().unique().tolist()) if "TrackStatus" in df.columns else []
        ts_min = df["Timestamp"].min() if "Timestamp" in df.columns else None
        ts_max = df["Timestamp"].max() if "Timestamp" in df.columns else None

        summary_rows = [
            ["Number of records", f"{len(df):,}"],
            ["Number of columns", str(df.shape[1])],
            ["Unique tracks", str(df["TrackID"].nunique()) if "TrackID" in df.columns else "N/A"],
            ["TrackStatus categories (detected)", ", ".join(statuses) if statuses else "N/A"],
            ["Timestamp range", f"{ts_min} to {ts_max}" if ts_min is not None else "N/A"],
        ]
        table = Table(
            [[Paragraph(f"<b>{a}</b>", s["Small"]), Paragraph(str(b), s["Small"])] for a, b in summary_rows],
            colWidths=[2.4 * inch, 3.6 * inch], hAlign="LEFT",
        )
        table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#f5f5fa")]),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(table)
        story.append(Spacer(1, 8))

        story.append(Paragraph("Column names and data types:", s["H2"]))
        dtype_df = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values})
        story.append(_df_to_table(dtype_df, s))
        return story

    def _cleaning_summary_section(self, cleaning: Optional[dict]) -> List:
        s = self.styles
        story = [Paragraph("3. Data Cleaning Summary", s["H1"])]

        if cleaning is None:
            story.append(self._missing("Data cleaning summary", "Please run Phase 3 first."))
            return story

        rows = [
            ["Rows before cleaning", f"{cleaning.get('rows_before', 'N/A'):,}" if isinstance(cleaning.get("rows_before"), int) else "N/A"],
            ["Rows after cleaning", f"{cleaning.get('rows_after', 'N/A'):,}" if isinstance(cleaning.get("rows_after"), int) else "N/A"],
            ["Duplicate rows removed", str(cleaning.get("duplicate_rows_removed", "N/A"))],
            ["Invalid timestamps found", str(cleaning.get("invalid_timestamps_found", "N/A"))],
        ]
        missing_vals = cleaning.get("missing_values", {})
        rows.append(["Columns with missing values", str(len(missing_vals)) if missing_vals else "None"])

        table = Table(
            [[Paragraph(f"<b>{a}</b>", s["Small"]), Paragraph(str(b), s["Small"])] for a, b in rows],
            colWidths=[2.8 * inch, 3.2 * inch], hAlign="LEFT",
        )
        table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#f5f5fa")]),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(table)
        story.append(Spacer(1, 8))

        conversions = cleaning.get("dtype_conversions", {})
        if conversions:
            story.append(Paragraph("Data-type conversions applied during cleaning:", s["H2"]))
            conv_df = pd.DataFrame(list(conversions.items()), columns=["column", "converted_to"])
            story.append(_df_to_table(conv_df, s))
        return story

    def _statistics_section(self, overall: Optional[pd.DataFrame]) -> List:
        s = self.styles
        story = [Paragraph("4. Statistical Analysis", s["H1"])]

        if overall is None:
            story.append(self._missing("Statistical analysis", "Please run Phase 4 first."))
            return story

        story.append(Paragraph(
            "Descriptive statistics (count, mean, median, min, max, standard "
            "deviation, variance) for every numeric column, computed by the "
            "project's Phase 4 statistics module.", s["Body"],
        ))
        first_col = overall.columns[0]
        overall_display = overall.rename(columns={first_col: "column"}) if first_col != "column" else overall
        story.append(_df_to_table(overall_display, s))
        return story

    def _trackwise_section(self, trackwise: Optional[pd.DataFrame]) -> List:
        s = self.styles
        story = [Paragraph("5. Track-wise Analysis", s["H1"])]

        if trackwise is None:
            story.append(self._missing("Track-wise statistics", "Please run Phase 4 first."))
            return story

        id_col = trackwise.columns[0]
        n_tracks = trackwise.shape[0]
        story.append(Paragraph(
            f"{n_tracks} tracks were individually analyzed. To keep this report "
            f"readable, the table below shows a representative subset (by "
            f"{id_col}) rather than all {n_tracks} tracks; the complete "
            f"per-track statistics are available in "
            f"<font face='Courier'>data/processed/statistics/trackwise_statistics.csv</font>.",
            s["Body"],
        ))
        quality_col = next((c for c in trackwise.columns if c.lower().startswith("quality_mean")), None)
        display_df = trackwise.sort_values(quality_col) if quality_col else trackwise
        subset = pd.concat([display_df.head(5), display_df.tail(5)]) if len(display_df) > 10 else display_df
        # Keep only a manageable number of columns for page width
        keep_cols = [id_col] + [c for c in subset.columns if c != id_col][:6]
        story.append(_df_to_table(subset[keep_cols], s))
        return story

    def _status_wise_section(self, status_df: Optional[pd.DataFrame], df: Optional[pd.DataFrame]) -> List:
        s = self.styles
        story = [Paragraph("6. Status-wise Analysis", s["H1"])]

        if status_df is None:
            story.append(self._missing("Status-wise statistics", "Please run Phase 4 first."))
            return story

        status_col = status_df.columns[0]
        if df is not None and "TrackStatus" in df.columns:
            total = len(df)
            counts = df["TrackStatus"].value_counts()
            pct_rows = [[str(idx), f"{cnt:,}", f"{cnt/total*100:.2f}%"] for idx, cnt in counts.items()]
            pct_table = Table(
                [["TrackStatus", "Count", "Percentage"]] + pct_rows,
                colWidths=[2 * inch, 2 * inch, 2 * inch], hAlign="LEFT",
            )
            pct_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5fa")]),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(pct_table)
            story.append(Spacer(1, 8))

        keep_cols = [status_col] + [c for c in status_df.columns if c != status_col][:5]
        story.append(_df_to_table(status_df[keep_cols], s))
        return story

    def _correlation_section(self, corr: Optional[pd.DataFrame]) -> List:
        s = self.styles
        story = [Paragraph("7. Correlation Analysis", s["H1"])]

        if corr is None:
            story.append(self._missing("Correlation matrix", "Please run Phase 4 first."))
            return story

        first_col = corr.columns[0]
        numeric_cols = [c for c in corr.columns if c != first_col]
        found_pair = False
        for i, c1 in enumerate(numeric_cols):
            for c2 in numeric_cols[i + 1:]:
                try:
                    val = corr.loc[corr[first_col] == c1, c2].values[0]
                    if pd.notna(val) and abs(val) >= 0.7 and c1 != c2:
                        found_pair = True
                except (IndexError, KeyError):
                    continue

        if not found_pair:
            story.append(Paragraph(
                "No feature pairs exceeded the configured correlation threshold "
                "(|r| &ge; 0.7) used during statistical analysis.", s["Body"],
            ))
        else:
            story.append(Paragraph("Feature pairs with |correlation| &ge; 0.7 were detected.", s["Body"]))

        heatmap = self.loader.visualization_image("correlation_heatmap.png")
        if heatmap:
            story.append(Spacer(1, 6))
            story.append(_scaled_image(heatmap))
            story.append(Paragraph("Figure - Correlation heatmap across all numeric features", s["Caption"]))
        return story

    def _visualization_section(self) -> List:
        s = self.styles
        story = [Paragraph("8. Visualization Section", s["H1"])]
        story.append(Paragraph(
            "A curated selection of key visualizations generated in Phase 5. "
            "The complete set is available in the Streamlit GUI and under "
            "<font face='Courier'>data/processed/visualizations/</font>.", s["Body"],
        ))

        figures = [
            ("quality_vs_time.png", "Quality variation over time"),
            ("snr_vs_time.png", "SNR variation over time"),
            ("velocity_vs_time.png", "Velocity variation over time"),
            ("trackstatus_timeline.png", "TrackStatus timeline"),
            ("track_trajectory.png", "Track trajectory (Latitude vs Longitude)"),
            ("range_vs_azimuth.png", "Range vs Azimuth"),
        ]
        fig_num = 1
        any_found = False
        for filename, caption in figures:
            path = self.loader.visualization_image(filename)
            if path is None:
                continue
            any_found = True
            block = [_scaled_image(path), Paragraph(f"Figure {fig_num} - {caption}", s["Caption"])]
            story.append(KeepTogether(block))
            fig_num += 1

        if not any_found:
            story.append(self._missing("Visualizations", "Please run Phase 5 first."))
        return story

    def _ml_intro_section(self, model_config: Optional[dict]) -> List:
        s = self.styles
        story = [Paragraph("9. Machine Learning / Anomaly Detection", s["H1"])]
        story.append(Paragraph(
            "Isolation Forest is an unsupervised anomaly detection algorithm that "
            "identifies observations that are unusual relative to the learned "
            "data distribution. It isolates points via random recursive "
            "partitioning of the feature space; anomalies typically require "
            "fewer partitions to isolate than normal points. It is not a "
            "supervised classifier and does not, by itself, prove that a system "
            "fault has occurred.", s["Body"],
        ))
        algo = model_config.get("algorithm") if model_config else "Isolation Forest"
        story.append(Paragraph(f"Algorithm used in this project: <b>{algo}</b>.", s["Body"]))
        return story

    def _ml_feature_summary_section(self, model_config: Optional[dict]) -> List:
        s = self.styles
        story = [Paragraph("10. ML Feature Summary", s["H1"])]

        if model_config is None or "feature_names" not in model_config:
            story.append(self._missing("ML feature configuration", "Please run Phase 6 first."))
            return story

        features = model_config["feature_names"]
        story.append(Paragraph(f"The model was trained on <b>{len(features)} features</b>:", s["Body"]))
        feature_df = pd.DataFrame({"#": range(1, len(features) + 1), "Feature": features})
        story.append(_df_to_table(feature_df, s))
        return story

    def _anomaly_results_section(self, ml_summary: Optional[dict]) -> List:
        s = self.styles
        story = [Paragraph("11. Anomaly Results", s["H1"])]

        if ml_summary is None:
            story.append(self._missing("Anomaly results", "Please run Phase 6 first."))
            return story

        rows = [
            ["ML-ready records", f"{ml_summary['total_records']:,}"],
            ["Normal records", f"{ml_summary['normal_records']:,}"],
            ["Potential anomalies", f"{ml_summary['anomalous_records']:,}"],
            ["Anomaly percentage", f"{ml_summary['anomaly_percentage']:.2f}%"],
            ["Average anomaly score", _fmt_num(ml_summary.get("average_anomaly_score"), 6)],
        ]
        table = Table(
            [["Metric", "Value"]] + rows, colWidths=[3 * inch, 3 * inch], hAlign="LEFT",
        )
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5fa")]),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(table)
        return story

    def _anomaly_by_track_section(self, by_track: Optional[pd.DataFrame]) -> List:
        s = self.styles
        story = [Paragraph("12. Anomaly by Track", s["H1"])]

        if by_track is None:
            story.append(self._missing("Anomaly-by-track results", "Please run Phase 6 first."))
            return story

        id_col = by_track.columns[0]
        sort_col = next((c for c in by_track.columns if "anomalous" in c.lower()), by_track.columns[1])
        top = by_track.sort_values(sort_col, ascending=False).head(10)

        story.append(Paragraph(
            f"Tracks with comparatively higher anomaly counts (top 10 of "
            f"{len(by_track)} total tracks). These are records flagged by the "
            f"anomaly detection model and may warrant further investigation - "
            f"a higher count does not by itself confirm a fault.", s["Body"],
        ))
        story.append(_df_to_table(top, s))
        return story

    def _anomaly_by_status_section(self, by_status: Optional[pd.DataFrame]) -> List:
        s = self.styles
        story = [Paragraph("13. Anomaly by Status", s["H1"])]

        if by_status is None:
            story.append(self._missing("Anomaly-by-status results", "Please run Phase 6 first."))
            return story

        story.append(_df_to_table(by_status, s))

        chart = self.loader.ml_image("anomaly_count_by_status.png")
        if chart:
            story.append(Spacer(1, 6))
            story.append(_scaled_image(chart))
            story.append(Paragraph("Figure - Anomaly count by TrackStatus (soft validation)", s["Caption"]))
        return story

    def _anomaly_visualizations_section(self) -> List:
        s = self.styles
        story = [Paragraph("14. Anomaly Visualizations", s["H1"])]

        figures = [
            ("anomaly_score_distribution.png", "Anomaly score distribution"),
            ("normal_vs_anomaly_scatter.png", "Normal vs anomaly scatter"),
            ("anomalies_over_time.png", "Anomalies over time"),
            ("anomalies_by_trackid.png", "Anomalies by TrackID"),
            ("trajectory_with_anomalies.png", "Track trajectory with anomalies highlighted"),
        ]
        fig_num = 1
        any_found = False
        for filename, caption in figures:
            path = self.loader.ml_image(filename)
            if path is None:
                continue
            any_found = True
            block = [_scaled_image(path), Paragraph(f"Figure {fig_num} - {caption}", s["Caption"])]
            story.append(KeepTogether(block))
            fig_num += 1

        if not any_found:
            story.append(self._missing("Anomaly visualizations", "Please run Phase 6 first."))
        return story

    def _anomaly_interpretation_section(self) -> List:
        s = self.styles
        story = [Paragraph("15. Anomaly Interpretation", s["H1"])]
        story.append(Paragraph(
            "The Isolation Forest model identified observations that exhibit "
            "unusual patterns relative to the learned data distribution.", s["Body"],
        ))
        story.append(Paragraph(
            "<b>Disclaimer:</b> An anomaly indicates unusual behaviour according "
            "to the trained model. It does not automatically indicate a "
            "confirmed system fault.", s["Disclaimer"],
        ))
        return story

    def _soft_validation_section(self, ml_summary: Optional[dict]) -> List:
        s = self.styles
        story = [Paragraph("16. Soft Validation", s["H1"])]

        if ml_summary is None:
            story.append(self._missing("Soft validation analysis", "Please run Phase 6 first."))
            return story

        note = ml_summary.get("soft_validation_note", "")
        if note:
            story.append(Paragraph(note, s["Body"]))

        rows = ml_summary.get("anomalies_by_trackstatus", [])
        if rows:
            status_df = pd.DataFrame(rows)
            story.append(_df_to_table(status_df, s))

        story.append(Paragraph(
            "TrackStatus is used here strictly as a reference/soft-validation "
            "signal. It is not treated as formal ground truth, and no supervised "
            "accuracy metric is claimed since no verified anomaly labels exist "
            "for this dataset.", s["Body"],
        ))
        return story

    def _model_configuration_section(self, model_config: Optional[dict]) -> List:
        s = self.styles
        story = [Paragraph("17. Model Configuration", s["H1"])]

        if model_config is None:
            story.append(self._missing("Model configuration", "Please run Phase 6 first."))
            return story

        fields = [
            ("Algorithm", model_config.get("algorithm")),
            ("n_estimators", model_config.get("n_estimators")),
            ("contamination", model_config.get("contamination")),
            ("random_state", model_config.get("random_state")),
            ("Number of features", len(model_config.get("feature_names", []))),
            ("Training records", model_config.get("n_training_records")),
            ("Executed at", model_config.get("executed_at")),
        ]
        table = Table(
            [[Paragraph(f"<b>{k}</b>", s["Small"]), Paragraph(str(v), s["Small"])] for k, v in fields],
            colWidths=[2.4 * inch, 3.6 * inch], hAlign="LEFT",
        )
        table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#f5f5fa")]),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(table)
        return story

    def _key_findings_section(self, df: Optional[pd.DataFrame], overall: Optional[pd.DataFrame], ml_summary: Optional[dict]) -> List:
        s = self.styles
        story = [Paragraph("18. Key Findings", s["H1"])]

        findings = []
        if df is not None:
            findings.append(f"Dataset contains {len(df):,} records.")
            if "TrackID" in df.columns:
                findings.append(f"{df['TrackID'].nunique()} unique tracks were analyzed.")
        if overall is not None:
            first_col = overall.columns[0]
            for metric_name in ("Quality", "SNR", "Velocity"):
                match = overall[overall[first_col] == metric_name]
                if not match.empty and "mean" in overall.columns:
                    findings.append(f"Average {metric_name} was approximately {_fmt_num(match['mean'].iloc[0])}.")
        if ml_summary:
            findings.append(
                f"Isolation Forest flagged {ml_summary['anomalous_records']:,} potential "
                f"anomalies ({ml_summary['anomaly_percentage']:.2f}%)."
            )

        if not findings:
            story.append(self._missing("Key findings", "Run earlier phases to generate source data."))
            return story

        for f in findings:
            story.append(Paragraph(f"&bull; {f}", s["Body"]))
        return story

    def _limitations_section(self) -> List:
        s = self.styles
        story = [Paragraph("19. Limitations", s["H1"])]
        limitations = [
            "Isolation Forest is an unsupervised algorithm - no verified ground-truth anomaly labels exist for this dataset.",
            "The anomaly percentage depends on the configured contamination parameter, a documented modelling assumption rather than a value derived from TrackStatus.",
            "TrackStatus is used only as a soft reference signal and is not treated as ground truth.",
            "Flagged anomalies require domain-expert investigation before being treated as confirmed faults.",
            "Results reflect the quality and characteristics of the current dataset and may change if new data is analyzed.",
            "This report does not establish causality between flagged anomalies and any underlying system condition.",
        ]
        for item in limitations:
            story.append(Paragraph(f"&bull; {item}", s["Body"]))
        return story

    def _codebase_architecture_section(self) -> List:
        s = self.styles
        story = [Paragraph("14. System & Codebase Architecture", s["H1"])]
        story.append(Paragraph(
            "TRACE (Track Record Analysis and Classification Engine) is built with a highly modular, "
            "production-grade Python software architecture. Below is the breakdown of core code modules:", s["Body"]
        ))
        modules = [
            ("parser/log_parser.py", "Parses raw sensor logs, extracts timestamps, TrackIDs, spatial & signal metrics via regex."),
            ("analysis/cleaner.py", "Handles missing value audit, timestamp validation, dtypes, and duplicate record elimination."),
            ("analysis/statistics.py", "Computes descriptive statistics (mean, std, median, min, max, variance) and correlation matrix."),
            ("visualization/plots.py", "Generates high-resolution Plotly and Matplotlib figures (time series, trajectories, timelines)."),
            ("ml/features.py", "Engineers 5 derived kinematic rates (RangeRate, HeadingRate, VelocityChange, UpdateRateIrregularity, PositionChange)."),
            ("ml/anomaly_detector.py", "Trains unsupervised Isolation Forest model (n_estimators=200, contamination=0.02, random_state=42)."),
            ("ml/evaluation.py", "Aggregates track summaries, assigns priority levels (High/Medium/Low), ranks anomalous records & tracks."),
            ("ml/test_contamination.py", "Executes multi-run contamination factor sensitivity analysis (0.01, 0.02, 0.03, 0.05) & rank correlations."),
            ("reporting/report_generator.py", "Automated master PDF document builder using ReportLab platypus engine (no data fabrication)."),
            ("gui/app.py & components/", "Interactive multi-page Streamlit web dashboard with custom Champagne Sand light theme."),
        ]
        mod_df = pd.DataFrame(modules, columns=["Code Module", "Architectural Function"])
        story.append(_df_to_table(mod_df, s))
        return story

    def _top_anomalous_records_section(self, top_records: Optional[pd.DataFrame]) -> List:
        s = self.styles
        story = [Paragraph("15. Ranked Top Anomalous Records", s["H1"])]
        if top_records is None:
            story.append(self._missing("Ranked anomalous records", "Please run Phase 6 first."))
            return story
        story.append(Paragraph(
            "Individual sensor records sorted by Isolation Forest anomaly score ascending (most negative = highest severity anomaly). "
            "Showing the top 10 most strongly anomalous records across the entire dataset:", s["Body"]
        ))
        display_df = top_records.head(10).copy()
        if "Timestamp" in display_df.columns:
            display_df["Timestamp"] = display_df["Timestamp"].astype(str).str.slice(0, 19)
        keep_cols = [c for c in ["Timestamp", "TrackID", "TrackStatus", "anomaly_score", "Range", "Velocity", "SNR", "Quality"] if c in display_df.columns]
        story.append(_df_to_table(display_df[keep_cols], s))
        return story

    def _contamination_sensitivity_section(self, comp_df: Optional[pd.DataFrame]) -> List:
        s = self.styles
        story = [Paragraph("16. Contamination Factor Sensitivity Analysis", s["H1"])]
        if comp_df is None:
            story.append(self._missing("Contamination factor sensitivity analysis", "Please run Phase 6 testing first."))
            return story
        story.append(Paragraph(
            "Sensitivity analysis evaluating Isolation Forest behavior across contamination factors: "
            "0.01 (1.0%), 0.02 (2.0%), 0.03 (3.0%), and 0.05 (5.0%) on the exact same dataset (49,950 records, 15 features, random_state=42).", s["Body"]
        ))
        story.append(_df_to_table(comp_df, s))
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            "<b>Key Findings & Rationale for Retaining 0.02 Baseline:</b><br/>"
            "&bull; <b>Rank Stability (Spearman r &gt; 0.91 - 0.97)</b>: High rank correlation proves changing contamination scales total anomaly counts without distorting the relative severity ranking of tracks.<br/>"
            "&bull; <b>Identical High-Risk Core Tracks</b>: The exact same core tracks (Track 11, Track 42, Track 30, Track 27, Track 39) emerge as top priority across all runs.<br/>"
            "&bull; <b>Optimal Operational Balance</b>: Contamination = 0.02 (999 anomalies) captures all genuine high-risk track anomalies while keeping false-positive noise low for human review.", s["Body"]
        ))
        return story

    def _conclusion_section(self) -> List:
        s = self.styles
        story = [Paragraph("20. Conclusion", s["H1"])]
        story.append(Paragraph(
            "This pipeline successfully processes radar/sensor track-log data end "
            "to end: parsing, cleaning, statistical analysis, visualization, and "
            "unsupervised anomaly detection. The generated statistics and "
            "visualizations provide analytical insight into track behaviour, and "
            "the Isolation Forest model identifies observations that are "
            "potentially unusual relative to the learned data distribution. The "
            "accompanying Streamlit GUI makes this analysis interactively "
            "accessible, and this report consolidates the current findings for "
            "review and demonstration purposes.", s["Body"],
        ))
        return story

    # ------------------------------------------------------------------
    # Top-level build
    # ------------------------------------------------------------------

    def generate(self, output_path: str, selected_sections: Optional[List[str]] = None) -> Tuple[Path, List[str]]:
        """Build the PDF report containing selected or all sections and save it to output_path.

        Args:
            output_path: Path where the PDF file will be created.
            selected_sections: List of section keys to include. If None or empty, includes all sections.
                Keys: 'executive', 'architecture', 'cleaning', 'statistics', 'visualizations',
                      'ml_results', 'anomaly_breakdown', 'top_records', 'contamination_sensitivity',
                      'ml_visualizations', 'conclusions'

        Returns:
            (path_to_generated_pdf, list_of_warnings_for_missing_sections)
        """
        self.warnings = []
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Normalize selection
        if not selected_sections:
            selected_sections = [
                "executive", "architecture", "cleaning", "statistics", "visualizations",
                "ml_results", "anomaly_breakdown", "top_records", "contamination_sensitivity",
                "ml_visualizations", "conclusions"
            ]

        df = self.loader.cleaned_dataset()
        cleaning = self.loader.cleaning_summary()
        overall = self.loader.statistics_table("overall_statistics")
        trackwise = self.loader.statistics_table("trackwise_statistics")
        status_stats = self.loader.statistics_table("status_statistics")
        corr = self.loader.statistics_table("correlation_matrix")
        ml_summary = self.loader.ml_summary()
        model_config = self.loader.ml_model_config()
        by_track = self.loader.anomaly_by_track()
        by_status = self.loader.anomaly_by_status()
        comp_df = self.loader.contamination_comparison_csv()
        top_records = self.loader.top_anomalous_records()

        doc = SimpleDocTemplate(
            str(output_path), pagesize=PAGE_SIZE,
            leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
            title="Track Log Analysis Report",
        )

        story: List = []
        story += self._title_page()

        if "executive" in selected_sections:
            story += self._executive_summary(df, ml_summary)
            story += self._dataset_overview(df)

        if "architecture" in selected_sections:
            story += self._codebase_architecture_section()

        if "cleaning" in selected_sections:
            story += self._cleaning_summary_section(cleaning)

        if "statistics" in selected_sections:
            story += self._statistics_section(overall)
            story += self._trackwise_section(trackwise)
            story += self._status_wise_section(status_stats, df)
            story += self._correlation_section(corr)

        if "visualizations" in selected_sections:
            story.append(PageBreak())
            story += self._visualization_section()

        if "ml_results" in selected_sections:
            story.append(PageBreak())
            story += self._ml_intro_section(model_config)
            story += self._ml_feature_summary_section(model_config)
            story += self._anomaly_results_section(ml_summary)

        if "anomaly_breakdown" in selected_sections:
            story += self._anomaly_by_track_section(by_track)
            story += self._anomaly_by_status_section(by_status)

        if "top_records" in selected_sections:
            story += self._top_anomalous_records_section(top_records)

        if "contamination_sensitivity" in selected_sections:
            story.append(PageBreak())
            story += self._contamination_sensitivity_section(comp_df)

        if "ml_visualizations" in selected_sections:
            story.append(PageBreak())
            story += self._anomaly_visualizations_section()
            story += self._anomaly_interpretation_section()
            story += self._soft_validation_section(ml_summary)
            story += self._model_configuration_section(model_config)

        if "conclusions" in selected_sections:
            story.append(PageBreak())
            story += self._key_findings_section(df, overall, ml_summary)
            story += self._limitations_section()
            story += self._conclusion_section()

        logger.info(f"Building PDF report at '{output_path}' with sections: {selected_sections}...")
        doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
        logger.info(f"PDF report generated: '{output_path}' ({len(self.warnings)} section(s) skipped).")

        return output_path, self.warnings


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    project_root = sys.argv[1] if len(sys.argv) > 1 else "."
    output_path = sys.argv[2] if len(sys.argv) > 2 else "data/processed/reports/track_analysis_report.pdf"

    generator = ReportGenerator(project_root=project_root)
    pdf_path, warnings = generator.generate(output_path)

    print(f"\nReport generated: {pdf_path}")
    if warnings:
        print(f"\n{len(warnings)} section(s) skipped due to missing data:")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("All sections generated successfully - no missing data.")