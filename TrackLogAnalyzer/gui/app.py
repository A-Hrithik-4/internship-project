"""
gui/app.py

Main Streamlit application for the AI-Based Track Parameter Log
Analysis and Visualization Tool.

This file is the orchestration/navigation layer only. It reuses the
existing Phase 1-6 modules (parser, cleaner, statistics, visualization,
ml) via gui/data_io.py and gui/components/*.py - it does not
reimplement any parsing, cleaning, statistics, charting, or ML logic.

Run from the project root:
    streamlit run gui/app.py
"""

import sys
import logging
import traceback
from pathlib import Path

# The project root must be on sys.path BEFORE any `from parser...`,
# `from analysis...`, `from visualization...`, `from ml...`, or
# `from gui...` import, because Streamlit only puts this script's own
# directory (gui/) on sys.path by default - not the project root.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402

from gui import data_io  # noqa: E402
from gui.components import dataset_view, statistics_view, visualization_view, anomaly_view, reports_view  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PAGES = {
    "Home": None,
    "Dataset": dataset_view,
    "Statistics": statistics_view,
    "Visualizations": visualization_view,
    "Anomaly Detection": anomaly_view,
    "Reports": reports_view,
}


def _inject_glassmorphism_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        /* Global Reset & Typography */
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
            color: #0f172a !important;
        }

        /* App Background: Warm Champagne Sand Ambient Canvas (Luxurious, Non-Basic Light Theme, Zero Glare) */
        .stApp {
            background: linear-gradient(135deg, #fdfbf7 0%, #f4efe6 50%, #e8decb 100%) !important;
            background-attachment: fixed !important;
        }

        /* REMOVE HUGE TOP GAP */
        div[data-testid="stAppViewBlockContainer"],
        .block-container {
            padding-top: 1rem !important;
            padding-bottom: 2rem !important;
            max-width: 96% !important;
        }

        header[data-testid="stHeader"] {
            height: 1.5rem !important;
            background: transparent !important;
        }

        /* Faint Caption Override -> High Contrast Warm Dark Bronze */
        div[data-testid="stCaptionContainer"],
        .stCaption,
        caption {
            color: #44403c !important;
            font-size: 0.88rem !important;
            font-weight: 600 !important;
        }

        /* Floating Glass Sidebar */
        section[data-testid="stSidebar"] {
            display: block !important;
            background: rgba(251, 248, 243, 0.88) !important;
            backdrop-filter: blur(28px) saturate(200%) !important;
            -webkit-backdrop-filter: blur(28px) saturate(200%) !important;
            border-right: 1px solid rgba(217, 203, 185, 0.8) !important;
            box-shadow: 6px 0 32px rgba(40, 25, 20, 0.04) !important;
            padding-top: 14px !important;
        }

        section[data-testid="stSidebar"] > div {
            background: transparent !important;
        }

        /* Light Warm Golden-Cream Sidebar Branding Banner */
        .sidebar-brand-card {
            background: linear-gradient(135deg, #ffffff 0%, #fef3c7 50%, #fde68a 100%);
            border-radius: 20px;
            padding: 22px 24px;
            margin-bottom: 20px;
            box-shadow: 0 8px 24px rgba(180, 83, 9, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.4);
            position: relative;
            overflow: hidden;
        }

        .sidebar-brand-card::after {
            content: '';
            position: absolute;
            top: -40%;
            right: -40%;
            width: 110px;
            height: 110px;
            background: radial-gradient(circle, rgba(217, 119, 6, 0.25) 0%, transparent 70%);
            pointer-events: none;
        }

        .brand-badge {
            font-size: 0.65rem;
            font-weight: 800;
            letter-spacing: 0.18em;
            color: #b45309;
            text-transform: uppercase;
            margin-bottom: 4px;
        }

        .brand-title {
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #78350f;
            line-height: 1.1;
        }

        .brand-subtitle {
            font-size: 0.78rem;
            color: #92400e;
            font-weight: 600;
            margin-top: 4px;
        }

        /* Hide standard radio bullet dot */
        div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }

        /* Sidebar Navigation Items */
        div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label {
            display: flex !important;
            align-items: center !important;
            width: 100% !important;
            padding: 13px 20px !important;
            margin-bottom: 8px !important;
            background: rgba(255, 255, 255, 0.75) !important;
            backdrop-filter: blur(14px) !important;
            -webkit-backdrop-filter: blur(14px) !important;
            border: 1px solid rgba(226, 214, 198, 0.9) !important;
            border-radius: 16px !important;
            cursor: pointer !important;
            transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02) !important;
        }

        div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {
            background: #ffffff !important;
            border-color: #d97706 !important;
            transform: translateX(6px) !important;
            box-shadow: 0 8px 24px rgba(217, 119, 6, 0.15) !important;
        }

        /* Active Nav Item - Terracotta Bronze Amber Pill */
        div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked),
        div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] [aria-checked="true"] {
            background: linear-gradient(135deg, #d97706 0%, #b45309 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.3) !important;
            border-left: 6px solid #f59e0b !important;
            box-shadow: 0 10px 28px rgba(180, 83, 9, 0.3) !important;
        }

        div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p,
        div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] [aria-checked="true"] p {
            color: #ffffff !important;
            font-weight: 800 !important;
        }

        div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label p {
            font-size: 0.95rem !important;
            font-weight: 600 !important;
            color: #44403c !important;
            margin: 0 !important;
        }

        /* Sidebar Footer Card */
        .sidebar-footer-card {
            background: rgba(255, 255, 255, 0.85);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(226, 214, 198, 0.9);
            border-radius: 16px;
            padding: 16px 18px;
            margin-top: 24px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.03);
        }

        .status-indicator {
            font-size: 0.8rem;
            font-weight: 700;
            color: #b45309;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .status-dot {
            width: 9px;
            height: 9px;
            background-color: #d97706;
            border-radius: 50%;
            display: inline-block;
            box-shadow: 0 0 12px #d97706;
        }

        .footer-meta {
            font-size: 0.73rem;
            color: #57534e;
            margin-top: 4px;
            font-weight: 500;
        }

        /* KPI Metric Cards */
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.9) !important;
            backdrop-filter: blur(20px) !important;
            -webkit-backdrop-filter: blur(20px) !important;
            border: 1px solid rgba(226, 214, 198, 0.95) !important;
            border-top: 4px solid #d97706 !important;
            border-radius: 20px !important;
            padding: 20px 24px !important;
            box-shadow: 0 12px 32px 0 rgba(40, 25, 20, 0.04) !important;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }

        div[data-testid="stMetric"]:hover {
            transform: translateY(-5px) !important;
            box-shadow: 0 16px 44px 0 rgba(180, 83, 9, 0.14) !important;
            background: #ffffff !important;
        }

        div[data-testid="stMetricLabel"] {
            font-size: 0.82rem !important;
            font-weight: 700 !important;
            color: #78350f !important;
            text-transform: uppercase !important;
            letter-spacing: 0.06em !important;
        }

        div[data-testid="stMetricValue"] {
            font-size: 1.95rem !important;
            font-weight: 800 !important;
            color: #1c1917 !important;
        }

        /* Multi-colored Stage Pills */
        .glass-stage-pill {
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            min-height: 84px !important;
            height: 84px !important;
            padding: 8px 6px !important;
            backdrop-filter: blur(14px) !important;
            border-radius: 18px !important;
            font-weight: 700 !important;
            font-size: 0.78rem !important;
            line-height: 1.2 !important;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.04) !important;
            transition: all 0.25s ease !important;
            box-sizing: border-box !important;
            word-break: normal !important;
            overflow-wrap: break-word !important;
            hyphens: none !important;
            white-space: normal !important;
            margin: 0 !important;
        }

        .glass-stage-pill:hover {
            transform: translateY(-4px) !important;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.12) !important;
            filter: brightness(0.96) !important;
        }

        /* Primary Action Buttons */
        .stButton > button {
            background: rgba(255, 255, 255, 0.9) !important;
            backdrop-filter: blur(12px) !important;
            border: 1px solid #d6c7b2 !important;
            border-radius: 14px !important;
            color: #292524 !important;
            font-weight: 600 !important;
            padding: 11px 24px !important;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.04) !important;
            transition: all 0.25s ease !important;
        }

        .stButton > button:hover {
            background: #ffffff !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 8px 24px rgba(217, 119, 6, 0.18) !important;
            border-color: #d97706 !important;
            color: #d97706 !important;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #d97706 0%, #b45309 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 14px !important;
            font-weight: 700 !important;
            padding: 12px 26px !important;
            box-shadow: 0 8px 24px rgba(180, 83, 9, 0.3) !important;
        }

        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #f59e0b 0%, #b45309 100%) !important;
            box-shadow: 0 12px 32px rgba(180, 83, 9, 0.4) !important;
            transform: translateY(-2px) !important;
        }

        /* Glass Tabs */
        button[data-baseweb="tab"] {
            background: rgba(255, 255, 255, 0.5) !important;
            backdrop-filter: blur(10px) !important;
            border-radius: 12px 12px 0 0 !important;
            font-weight: 600 !important;
            color: #78350f !important;
            padding: 11px 24px !important;
            border: none !important;
        }

        button[aria-selected="true"] {
            background: #ffffff !important;
            color: #d97706 !important;
            font-weight: 700 !important;
            box-shadow: 0 -2px 14px rgba(217, 119, 6, 0.12) !important;
        }

        /* Expanders */
        div[data-testid="stExpander"] {
            background: rgba(255, 255, 255, 0.85) !important;
            backdrop-filter: blur(16px) !important;
            border: 1px solid rgba(226, 214, 198, 0.9) !important;
            border-radius: 18px !important;
            overflow: hidden !important;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.03) !important;
        }

        /* Dataframe Containers */
        div[data-testid="stDataFrame"] {
            background: rgba(255, 255, 255, 0.88) !important;
            backdrop-filter: blur(16px) !important;
            border: 1px solid rgba(226, 214, 198, 0.9) !important;
            border-radius: 18px !important;
            padding: 8px !important;
            box-shadow: 0 6px 24px rgba(0, 0, 0, 0.03) !important;
        }

        /* Plotly Chart Wrappers */
        div[data-testid="stPlotlyChart"] {
            background: rgba(255, 255, 255, 0.88) !important;
            backdrop-filter: blur(16px) !important;
            border: 1px solid rgba(226, 214, 198, 0.9) !important;
            border-radius: 20px !important;
            padding: 14px !important;
            box-shadow: 0 8px 28px rgba(40, 25, 20, 0.04) !important;
        }

        /* High Contrast Callout Banner (Upload Supported Formats) */
        .supported-formats-banner {
            background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
            border: 1px solid #fde68a;
            border-left: 5px solid #d97706;
            border-radius: 14px;
            padding: 14px 20px;
            margin-bottom: 20px;
            color: #78350f;
            font-size: 0.92rem;
            font-weight: 600;
            box-shadow: 0 4px 16px rgba(180, 83, 9, 0.06);
        }

        /* Input fields and Select boxes */
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
            background: rgba(255, 255, 255, 0.9) !important;
            backdrop-filter: blur(10px) !important;
            border: 1px solid #d6c7b2 !important;
            border-radius: 14px !important;
        }

        /* Headings */
        h1, h2, h3 {
            color: #1c1917 !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_home() -> None:
    st.title("Track Record Analysis and Classification Engine")
    st.caption("TRACE — BEL Internship Project")

    st.markdown(
        "This application analyzes radar/sensor target-tracking logs: parsing raw "
        "log files, cleaning and validating the data, computing descriptive statistics, "
        "generating interactive visualizations, and applying unsupervised anomaly "
        "detection (Isolation Forest) to flag unusual track behaviour."
    )

    st.subheader("Objective")
    st.write(
        "Provide an end-to-end, reusable pipeline that turns raw radar track logs "
        "into cleaned data, statistical summaries, visual insight, and model-based "
        "anomaly flags — accessible through a single interactive dashboard."
    )

    st.subheader("Technology Stack")
    st.write("Python · Pandas · NumPy · Plotly · Matplotlib · Scikit-learn · Streamlit")

    st.subheader("Pipeline Overview")
    stages = [
        {"name": "Raw Log", "bg": "linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%)", "border": "#fde68a", "color": "#b45309"},
        {"name": "Parser", "bg": "linear-gradient(135deg, #fdf6b2 0%, #fef08a 100%)", "border": "#fef08a", "color": "#a16207"},
        {"name": "Cleaning", "bg": "linear-gradient(135deg, #fef3c7 0%, #fcd34d 100%)", "border": "#fcd34d", "color": "#92400e"},
        {"name": "Statistics", "bg": "linear-gradient(135deg, #f5f3ff 0%, #ede9fe 100%)", "border": "#c4b5fd", "color": "#5b21b6"},
        {"name": "Visualization", "bg": "linear-gradient(135deg, #fdf2f8 0%, #fce7f3 100%)", "border": "#f9a8d4", "color": "#be185d"},
        {"name": "Isolation Forest", "bg": "linear-gradient(135deg, #ffedd5 0%, #fdba74 100%)", "border": "#fdba74", "color": "#c2410c"},
        {"name": "Anomaly Detection", "bg": "linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%)", "border": "#fca5a5", "color": "#b91c1c"},
        {"name": "Report", "bg": "linear-gradient(135deg, #f5f5f4 0%, #e7e5e4 100%)", "border": "#d6d3d1", "color": "#292524"},
    ]
    cols = st.columns(len(stages))
    for col, s in zip(cols, stages):
        bg_val = s['bg']
        border_val = s['border']
        color_val = s['color']
        name_val = s['name']
        col.markdown(
            f"<div class='glass-stage-pill' style='background: {bg_val}; border: 1px solid {border_val}; color: {color_val};'>"
            f"{name_val}"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.divider()



    st.subheader("Current Dataset Snapshot")
    df = data_io.load_cleaned_dataset()
    if df is None:
        st.info("No processed dataset found yet. Visit the **Dataset** page to upload and analyze a log file.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Tracks", df["TrackID"].nunique() if "TrackID" in df.columns else "N/A")
    col3.metric("Average Quality", f"{df['Quality'].mean():.2f}" if "Quality" in df.columns else "N/A")
    col4.metric("Average SNR", f"{df['SNR'].mean():.2f}" if "SNR" in df.columns else "N/A")

    col5, col6 = st.columns(2)
    col5.metric("Average Velocity", f"{df['Velocity'].mean():.2f}" if "Velocity" in df.columns else "N/A")

    ml_summary = data_io.load_ml_summary()
    if ml_summary:
        col6.metric("Potential Anomalies", f"{ml_summary['anomalous_records']:,} ({ml_summary['anomaly_percentage']:.2f}%)")
    else:
        col6.metric("Potential Anomalies", "Run Phase 6")


NAV_OPTIONS = ["Home", "Dataset", "Statistics", "Visualizations", "Anomaly Detection", "Reports"]


def main() -> None:
    st.set_page_config(
        page_title="Track Log Analyzer — TRACE",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _inject_glassmorphism_css()

    # Sidebar Header Banner (Electric Blue Gradient Card)
    st.sidebar.markdown(
        """
        <div class="sidebar-brand-card">
            <div class="brand-badge">BEL INTERNSHIP PROJECT</div>
            <div class="brand-title">TRACE</div>
            <div class="brand-subtitle">Track Record Analysis Engine</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Navigation Radio Buttons (No Emojis)
    page_name = st.sidebar.radio(
        "Navigation",
        options=NAV_OPTIONS,
        index=0,
        label_visibility="collapsed",
    )

    debug_mode = st.sidebar.checkbox("Show technical details", value=False)

    # Sidebar Footer Status Card
    st.sidebar.markdown(
        """
        <div class="sidebar-footer-card">
            <div class="status-indicator">
                <span class="status-dot"></span> Pipeline Active & Ready
            </div>
            <div class="footer-meta">BEL Radar Analytics Platform v1.0</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        if page_name == "Home":
            _render_home()
        else:
            PAGES[page_name].render()
    except FileNotFoundError as exc:
        st.error(
            "A required file could not be found. This usually means an earlier "
            "phase hasn't been run yet for the current dataset."
        )
        if debug_mode:
            st.code(str(exc))
    except Exception as exc:  # noqa: BLE001 - deliberate top-level guard for a friendly UI
        logger.exception(f"Unexpected error while rendering page '{page_name}'")
        st.error("An unexpected error occurred while loading this page.")
        if debug_mode:
            st.code(traceback.format_exc())





if __name__ == "__main__":
    main()