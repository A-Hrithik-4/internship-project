import io
import logging
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from reporting.report_generator import ReportGenerator

logger = logging.getLogger(__name__)

REPORT_OUTPUT_PATH = Path("data/processed/reports/track_analysis_report.pdf")

SECTION_MAP = {
    "Executive Summary & Overview": "executive",
    "System & Codebase Architecture": "architecture",
    "Data Cleaning Summary": "cleaning",
    "Statistical & Correlation Analysis": "statistics",
    "Sensor Visualization Gallery": "visualizations",
    "ML Anomaly Detection & Scores": "ml_results",
    "Track-wise & Status Anomaly Breakdown": "anomaly_breakdown",
    "Ranked Top Anomalous Records": "top_records",
    "Contamination Factor Sensitivity Analysis": "contamination_sensitivity",
    "ML Visualizations & Feature Deviations": "ml_visualizations",
    "Key Findings, PM Q&A & Conclusions": "conclusions",
}

EXPORT_FILE_MAP = {
    "Track-wise Anomaly Summary (CSV)": "data/processed/ml/anomaly_by_track.csv",
    "Ranked Top Anomalous Records (CSV)": "data/processed/ml/top_anomalous_records.csv",
    "Full ML Anomaly Results (CSV)": "data/processed/ml/anomaly_results.csv",
    "Cleaned Track Log Dataset (CSV)": "data/processed/track_log_cleaned.csv",
    "Overall Statistical Summary (CSV)": "data/processed/statistics/overall_statistics.csv",
    "Track-wise Statistics (CSV)": "data/processed/statistics/trackwise_statistics.csv",
    "Cleaning Summary (JSON)": "data/processed/cleaning_summary.json",
    "ML Anomaly Summary (JSON)": "data/processed/ml/anomaly_summary.json",
}


def _generate_custom_pdf_report(selected_keys: list) -> None:
    with st.spinner("Building custom PDF report with selected sections..."):
        try:
            generator = ReportGenerator(project_root=".")
            pdf_path, warnings = generator.generate(str(REPORT_OUTPUT_PATH), selected_sections=selected_keys)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Custom report generation failed")
            st.session_state["report_error"] = str(exc)
            st.session_state.pop("report_path", None)
            return

    st.session_state["report_path"] = str(pdf_path)
    st.session_state["report_warnings"] = warnings
    st.session_state.pop("report_error", None)


def _build_zip_package(selected_files: list) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for display_name, rel_path in EXPORT_FILE_MAP.items():
            if display_name in selected_files:
                path = Path(rel_path)
                if path.exists():
                    zf.write(path, arcname=path.name)
    buffer.seek(0)
    return buffer.getvalue()


def render() -> None:
    st.header("Reports & Custom Data Export")

    st.write(
        "Customize your deliverables: select specific sections to include in the generated PDF report, "
        "export all 999 anomalous records, or build a custom track-wise anomaly export package."
    )

    tab_pdf, tab_anomaly_export, tab_package = st.tabs(
        ["Custom PDF Report Builder", "Targeted Anomaly & Track Exporter", "Data Package Export (.ZIP)"]
    )

    # -----------------------------------------------------------------
    # Tab 1: Custom PDF Report Builder
    # -----------------------------------------------------------------
    with tab_pdf:
        st.subheader("Select PDF Report Sections")
        st.caption("Choose which sections to include in your custom PDF document.")

        if "pdf_multiselect" not in st.session_state:
            st.session_state["pdf_multiselect"] = list(SECTION_MAP.keys())

        col_all, col_none, col_exec = st.columns([1, 1, 2])
        with col_all:
            if st.button("Select All Sections", key="btn_select_all"):
                st.session_state["pdf_multiselect"] = list(SECTION_MAP.keys())
                st.rerun()
        with col_none:
            if st.button("Deselect All", key="btn_clear_all"):
                st.session_state["pdf_multiselect"] = []
                st.rerun()
        with col_exec:
            if st.button("Executive & Anomaly Summary Only", key="btn_exec_only"):
                st.session_state["pdf_multiselect"] = [
                    "Executive Summary & Overview",
                    "ML Anomaly Detection & Scores",
                    "Track-wise & Status Anomaly Breakdown",
                    "Key Findings, PM Q&A & Conclusions"
                ]
                st.rerun()

        selected_labels = st.multiselect(
            "Included Report Sections",
            options=list(SECTION_MAP.keys()),
            key="pdf_multiselect",
        )

        selected_keys = [SECTION_MAP[lbl] for lbl in selected_labels if lbl in SECTION_MAP]

        if not selected_keys:
            st.warning("Please select at least one report section to generate a PDF.")

        if st.button("Generate Selected PDF Report", type="primary", disabled=len(selected_keys) == 0):
            _generate_custom_pdf_report(selected_keys)

        if st.session_state.get("report_error"):
            st.error("Report generation failed. Technical details:")
            st.code(st.session_state["report_error"])

        if st.session_state.get("report_path"):
            report_path = Path(st.session_state["report_path"])
            if report_path.exists():
                st.success(f"Custom PDF Report successfully generated with {len(selected_keys)} selected section(s)!")

                warnings = st.session_state.get("report_warnings", [])
                if warnings:
                    st.warning("Note: Some data was unavailable for selected sections:")
                    for w in warnings:
                        st.caption(f"• {w}")

                with open(report_path, "rb") as f:
                    st.download_button(
                        f"Download PDF Report ({len(selected_keys)} sections)",
                        data=f.read(),
                        file_name="track_analysis_custom_report.pdf",
                        mime="application/pdf",
                        type="primary",
                    )
                st.caption(f"Saved at: `{report_path}`")

    # -----------------------------------------------------------------
    # Tab 2: Targeted Anomaly & Track Exporter
    # -----------------------------------------------------------------
    with tab_anomaly_export:
        st.subheader("Anomalous Records & Track Exporter")
        st.caption("Export all 999 anomalous records or filter anomalies by specific TrackIDs / priority levels.")

        # Load results
        results_df = None
        if Path("data/processed/ml/anomaly_results.csv").exists():
            results_df = pd.read_csv("data/processed/ml/anomaly_results.csv")

        by_track = None
        if Path("data/processed/ml/anomaly_by_track.csv").exists():
            by_track = pd.read_csv("data/processed/ml/anomaly_by_track.csv")

        if results_df is None:
            st.warning("No ML anomaly results found on disk. Please run Phase 6 first.")
        else:
            anomalies_only = results_df[results_df["anomaly_label"] == "Anomaly"].copy()
            anomalies_sorted = anomalies_only.sort_values("anomaly_score", ascending=True)

            st.success(f"**Total Anomalous Records Found:** `{len(anomalies_only):,}` records (100% available for download)")

            # Quick button: Download ALL 999 anomalies
            csv_all_anomalies = anomalies_sorted.to_csv(index=False).encode("utf-8")
            st.download_button(
                f"📥 Download ALL {len(anomalies_only):,} Anomalous Records (Full CSV)",
                data=csv_all_anomalies,
                file_name=f"all_{len(anomalies_only)}_anomalous_records.csv",
                mime="text/csv",
                type="primary",
            )

            st.divider()
            st.subheader("Filter Anomalies by Track Scope")

            track_scope = st.radio(
                "Select Track Anomaly Export Scope",
                options=[
                    "Top 5 High-Priority Tracks (Tracks 11, 42, 30, 27, 39)",
                    "Top 10 High-Priority Tracks",
                    "Top 20 High-Priority Tracks",
                    "All 50 Tracks",
                    "Custom TrackID Selection",
                ],
                index=0,
            )

            selected_track_ids = []
            if by_track is not None:
                track_id_col = "TrackID" if "TrackID" in by_track.columns else by_track.columns[0]
                sorted_track_ids = by_track.sort_values("anomalous_records", ascending=False)[track_id_col].tolist()

                if "Top 5" in track_scope:
                    selected_track_ids = sorted_track_ids[:5]
                elif "Top 10" in track_scope:
                    selected_track_ids = sorted_track_ids[:10]
                elif "Top 20" in track_scope:
                    selected_track_ids = sorted_track_ids[:20]
                elif "All 50" in track_scope:
                    selected_track_ids = sorted_track_ids
                else:
                    selected_track_ids = st.multiselect(
                        "Pick Specific TrackIDs to Include",
                        options=sorted_track_ids,
                        default=sorted_track_ids[:5],
                    )

            filtered_anomalies = anomalies_sorted[anomalies_sorted["TrackID"].isin(selected_track_ids)]

            st.info(
                f"Selected Scope: **{len(selected_track_ids)} track(s)** containing "
                f"**{len(filtered_anomalies):,} anomalous records** out of {len(anomalies_only):,} total."
            )

            st.dataframe(filtered_anomalies.head(100), width='stretch', hide_index=True)

            csv_filtered_anomalies = filtered_anomalies.to_csv(index=False).encode("utf-8")
            st.download_button(
                f"Download Filtered Anomalies CSV ({len(filtered_anomalies):,} records from {len(selected_track_ids)} tracks)",
                data=csv_filtered_anomalies,
                file_name=f"anomalies_{len(selected_track_ids)}_tracks.csv",
                mime="text/csv",
            )

    # -----------------------------------------------------------------
    # Tab 3: Custom Data Export Package (ZIP / Individual Files)
    # -----------------------------------------------------------------
    with tab_package:
        st.subheader("Custom Data Export Package (.ZIP)")
        st.caption("Select data files and CSVs to download as a consolidated ZIP package or individual files.")

        available_exports = {k: v for k, v in EXPORT_FILE_MAP.items() if Path(v).exists()}

        if not available_exports:
            st.warning("No data export files found on disk yet. Please run earlier pipeline phases.")
        else:
            selected_exports = st.multiselect(
                "Select Data Files for Export Package",
                options=list(available_exports.keys()),
                default=list(available_exports.keys()),
            )

            if selected_exports:
                zip_bytes = _build_zip_package(selected_exports)
                st.download_button(
                    f"Download Selected Data Package (.ZIP - {len(selected_exports)} files)",
                    data=zip_bytes,
                    file_name="track_analysis_data_package.zip",
                    mime="application/zip",
                    type="primary",
                )

            st.divider()
            st.subheader("Individual File Downloads")
            for label, rel_path in available_exports.items():
                path = Path(rel_path)
                col_name, col_dl = st.columns([3, 1])
                col_name.write(f"📄 **{label}** (`{path.name}` - {path.stat().st_size / 1024:.1f} KB)")
                with open(path, "rb") as f:
                    col_dl.download_button(
                        f"Download",
                        data=f.read(),
                        file_name=path.name,
                        mime="text/csv" if path.suffix == ".csv" else "application/json",
                        key=f"dl_indiv_{path.name}",
                    )