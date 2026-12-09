"""Shared helpers for every dashboard page: file locations and safe loading."""

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_OUTPUT = PROJECT_ROOT / "data" / "output"   # workstream results (Dagster assets)
CLEAN_OUTPUT = PROJECT_ROOT / "output"           # cleaning pipeline results

# One entry per file shown in the dashboard. Add your workstream's files here.
FILES = {
    "WS6 - companions": DATA_OUTPUT / "ws6" / "ws6_companions_tagged.parquet",
    "WS6 - rules": DATA_OUTPUT / "ws6" / "ws6_rules.parquet",
    "WS6 - rescue pairings": DATA_OUTPUT / "ws6" / "ws6_rescue_pairings.parquet",
    # "WS3 - forecast": DATA_OUTPUT / "ws3_forecast.parquet",
    # "WS5 - customer segments": DATA_OUTPUT / "ws5_segments.parquet",
    "WS5 - customer segments": DATA_OUTPUT / "ws5" / "user_segments.parquet",
    "WS5 - churn indicators": DATA_OUTPUT / "ws5" / "churn_predictions.parquet",
    "WS5 - next purchase": DATA_OUTPUT / "ws5" / "next_purchase_predictions.parquet",
    "WS5 - orders enriched": CLEAN_OUTPUT / "ws5" / "orders_enriched.parquet",
}


@st.cache_data(show_spinner="Loading data...")
def _read(path_str: str, modified: float) -> pd.DataFrame:
    # `modified` is part of the cache key: a rerun of the pipeline invalidates the cache.
    return pd.read_parquet(path_str)


def load(path: Path) -> pd.DataFrame | None:
    """Load a parquet file, or show a friendly message and return None."""
    if not path.exists():
        st.info(f"`{path.name}` is not available yet. Run the pipeline in Dagster first.")
        return None
    try:
        return _read(str(path), path.stat().st_mtime)
    except Exception as exc:  # corrupted or half-written file
        st.warning(f"Could not read `{path.name}`: {exc}")
        return None


def keep_existing(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Select only the columns that exist, so a renamed column never crashes a page."""
    return df[[c for c in columns if c in df.columns]]


def last_modified(path: Path) -> str:
    if not path.exists():
        return "-"
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
