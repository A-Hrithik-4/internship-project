"""
gui/components/reports_view.py

Reports page. Phase 8 (PDF report generation) has not been implemented
yet, so this page intentionally shows a placeholder rather than a real
report generator.
"""

import streamlit as st


def render() -> None:
    st.header("Reports")

    st.info(
        "📄 **Report generation will be available in Phase 8.**\n\n"
        "This section will let you export a consolidated PDF report covering "
        "dataset statistics, visualizations, and anomaly detection results."
    )

    with st.expander("What will be included (planned)"):
        st.write(
            "- Dataset summary and cleaning notes\n"
            "- Key statistical tables\n"
            "- Selected charts\n"
            "- Anomaly detection summary and soft-validation notes"
        )

    st.button("Generate PDF Report", disabled=True, help="Available after Phase 8 is implemented.")