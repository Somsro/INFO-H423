import datetime as dt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = PROJECT_ROOT / "data" / "raw"
CLEAN_DATA = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"


PATHS = {
    "references": RAW_DATA / "product_reference.parquet",
    "orders": RAW_DATA / "customer_orders_2024-01_2026-08.parquet",
    "snapshots": RAW_DATA / "product_snapshots_bruxelles_2024-01_2026-08.parquet",
    "top": RAW_DATA / "product_top_bruxelles_2024-01_2026-08.parquet",
}

FILES = {
    "references": CLEAN_DATA / "product_references_final.parquet",
    "orders": CLEAN_DATA / "customer_orders_final.parquet",
    "snapshots": CLEAN_DATA / "product_snapshots_final.parquet",
    "top": CLEAN_DATA / "product_top_final.parquet",
    "pickup_daily": CLEAN_DATA / "pickup_point_daily_final.parquet",
}

