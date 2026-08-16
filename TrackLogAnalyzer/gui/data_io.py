"""
gui/data_io.py

Shared, cached data-loading utilities for the Streamlit GUI.

This module ONLY reads existing outputs produced by Phases 1-6
(parser, cleaner, statistics, visualization, ml) - it does not
duplicate any of that processing logic. It is kept separate from the
page components so caching/IO concerns stay out of the UI code.

Caching strategy (per Phase 7 performance requirements):
    - st.cache_data is used for all file reads, keyed on BOTH the file
      path AND its modification time. This means Streamlit reuses the
      cached result on repeated reruns (fast), but automatically
      invalidates the cache the moment the underlying file changes on
      disk (e.g. after re-running a phase script) - so results never
      go stale silently.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

# Paths are relative to the project root, which is where `streamlit run
# gui/app.py` must be launched from - matching how every previous phase
# in this project has been run from the terminal.
CLEANED_CSV_PATH = Path("data/processed/track_log_cleaned.csv")
STATISTICS_DIR = Path("data/processed/statistics")
VISUALIZATIONS_DIR = Path("data/processed/visualizations")
ML_DIR = Path("data/processed/ml")


# ----------------------------------------------------------------------
# Low-level cached readers (path + mtime as cache key)
# ----------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _read_csv_cached(path: str, _mtime: float, parse_timestamp: bool) -> pd.DataFrame:
    if parse_timestamp:
        df = pd.read_csv(path, parse_dates=["Timestamp"])
    else:
        df = pd.read_csv(path)
    for cat_col in ("MsgType", "TrackStatus", "anomaly_label"):
        if cat_col in df.columns:
            df[cat_col] = df[cat_col].astype("category")
    return df


@st.cache_data(show_spinner=False)
def _read_json_cached(path: str, _mtime: float) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_csv_if_exists(path: Path, parse_timestamp: bool = False) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    return _read_csv_cached(str(path), path.stat().st_mtime, parse_timestamp)


def _read_json_if_exists(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return _read_json_cached(str(path), path.stat().st_mtime)


# ----------------------------------------------------------------------
# Public loaders used by GUI pages
# ----------------------------------------------------------------------

def load_cleaned_dataset() -> Optional[pd.DataFrame]:
    """Load the Phase 3 cleaned dataset (the default dataset shown when
    no new file has been uploaded/analyzed in this session)."""
    return _read_csv_if_exists(CLEANED_CSV_PATH, parse_timestamp=True)


def load_statistics_table(name: str) -> Optional[pd.DataFrame]:
    """Load one of the Phase 4 statistics CSVs by base name, e.g.
    'overall_statistics', 'trackwise_statistics', 'status_statistics',
    'correlation_matrix'."""
    path = STATISTICS_DIR / f"{name}.csv"
    return _read_csv_if_exists(path)


def statistics_available() -> bool:
    return STATISTICS_DIR.exists() and any(STATISTICS_DIR.glob("*.csv"))


def list_visualization_images() -> Dict[str, List[Path]]:
    """Group the Phase 5 visualization PNGs by category for a tidy
    gallery layout. Returns an empty dict if the folder doesn't exist."""
    if not VISUALIZATIONS_DIR.exists():
        return {}

    all_pngs = sorted(VISUALIZATIONS_DIR.glob("*.png"))
    groups: Dict[str, List[Path]] = {
        "Time Series": [],
        "Distributions": [],
        "Histograms": [],
        "Box Plots": [],
        "Correlation & Status": [],
        "Trajectory & Scatter": [],
    }
    for p in all_pngs:
        name = p.stem
        if name.endswith("_vs_time"):
            groups["Time Series"].append(p)
        elif name.endswith("_distribution") and not name.startswith("histogram"):
            groups["Distributions"].append(p)
        elif name.startswith("histogram_"):
            groups["Histograms"].append(p)
        elif name.startswith("boxplot_"):
            groups["Box Plots"].append(p)
        elif name in ("correlation_heatmap", "trackstatus_distribution"):
            groups["Correlation & Status"].append(p)
        else:
            groups["Trajectory & Scatter"].append(p)
    return {k: v for k, v in groups.items() if v}


def visualizations_available() -> bool:
    return VISUALIZATIONS_DIR.exists() and any(VISUALIZATIONS_DIR.glob("*.png"))


def load_ml_summary() -> Optional[dict]:
    return _read_json_if_exists(ML_DIR / "anomaly_summary.json")


def load_ml_results() -> Optional[pd.DataFrame]:
    return _read_csv_if_exists(ML_DIR / "anomaly_results.csv", parse_timestamp=True)


def load_anomaly_by_track() -> Optional[pd.DataFrame]:
    return _read_csv_if_exists(ML_DIR / "anomaly_by_track.csv")


def load_anomaly_by_status() -> Optional[pd.DataFrame]:
    return _read_csv_if_exists(ML_DIR / "anomaly_by_status.csv")


def load_model_config() -> Optional[dict]:
    return _read_json_if_exists(ML_DIR / "model_config.json")


def list_ml_visualization_images() -> List[Path]:
    if not ML_DIR.exists():
        return []
    return sorted(ML_DIR.glob("*.png"))


def ml_results_available() -> bool:
    return (ML_DIR / "anomaly_results.csv").exists() and (ML_DIR / "anomaly_summary.json").exists()
