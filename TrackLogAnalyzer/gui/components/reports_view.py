"""
gui/components/reports_view.py

Reports page: generates a professional PDF report by calling the
EXISTING Phase 8 reporting.report_generator.ReportGenerator - it does
not reimplement any report-building logic here. The generator reads
already-generated Phase 3-6 outputs from disk; it does not retrain the
model or rerun the statistics/visualization pipelines.
"""

import logging
from pathlib import Path

import streamlit as st

from reporting.report_generator import ReportGenerator

logger = logging.getLogger(__name__)

REPORT_OUTPUT_PATH = Path("data/processed/reports/track_analysis_report.pdf")


def _generate_report() -> None:
    with st.spinner("Reading existing analysis outputs and building the PDF report..."):
        try:
            generator = ReportGenerator(project_root=".")
            pdf_path, warnings = generator.generate(str(REPORT_OUTPUT_PATH))
        except Exception as exc:  # noqa: BLE001 - surfaced to the user deliberately
            logger.exception("Report generation failed")
            st.session_state["report_error"] = str(exc)
            st.session_state.pop("report_path", None)
            return

    st.session_state["report_path"] = str(pdf_path)
    st.session_state["report_warnings"] = warnings
    st.session_state.pop("report_error", None)


def render() -> None:
    st.header("Reports")

    st.write(
        "Generate a consolidated PDF report summarizing the project's dataset "
        "overview, cleaning results, statistics, visualizations, and anomaly "
        "detection findings - built entirely from the project's own existing "
        "generated outputs."
    )

    with st.expander("What's included"):
        st.write(
            "- Title page and executive summary\n"
            "- Dataset overview and cleaning summary\n"
            "- Statistical analysis (overall, track-wise, status-wise, correlation)\n"
            "- Key visualizations (time series, trajectory, correlation heatmap)\n"
            "- Isolation Forest configuration and anomaly detection results\n"
            "- Anomaly-by-track and anomaly-by-status breakdowns with charts\n"
            "- Soft TrackStatus validation, limitations, and conclusion"
        )

    if st.button("Generate Report", type="primary"):
        _generate_report()

    if st.session_state.get("report_error"):
        st.error("Report generation failed. See details below.")
        with st.expander("Technical details"):
            st.code(st.session_state["report_error"])

    if st.session_state.get("report_path"):
        st.success("Report generated successfully.")

        warnings = st.session_state.get("report_warnings", [])
        if warnings:
            st.warning(
                f"{len(warnings)} section(s) were skipped because their source "
                f"data isn't available yet - the rest of the report was still "
                f"generated using everything that IS available:"
            )
            for w in warnings:
                st.caption(f"• {w}")
        else:
            st.caption("All sections were generated - no missing source data.")

        report_path = Path(st.session_state["report_path"])
        if report_path.exists():
            with open(report_path, "rb") as f:
                st.download_button(
                    "Download PDF Report",
                    data=f.read(),
                    file_name=report_path.name,
                    mime="application/pdf",
                    type="primary",
                )
            st.caption(f"Saved at: `{report_path}`")
        else:
            st.error("The report file could not be found after generation. Please try again.")