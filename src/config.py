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


# Askip c'est pas bon de faire 1 read_paquet dans config donc je met en comm

# fs = pl.read_parquet(CLEAN_DATA / "fact_sales.parquet")
# pp = pl.read_parquet(CLEAN_DATA / "dim_pickup_point.parquet")
# fa = pl.read_parquet(CLEAN_DATA / "fact_availability.parquet")
# prod = pl.read_parquet(CLEAN_DATA / "dim_product.parquet")
# cal = pl.read_parquet(CLEAN_DATA / "dim_calendar.parquet")


# Schoolar holidays (Belgium)
D = dt.date
BREAKS = [
    ("Noël 23/24",      D(2023,12,25), D(2024,1,7)),
    ("Carnaval 24",     D(2024,2,26),  D(2024,3,10)),
    ("Printemps 24",    D(2024,4,29),  D(2024,5,12)),
    ("Été 24",          D(2024,7,6),   D(2024,8,25)),
    ("Toussaint 24",    D(2024,10,21), D(2024,11,3)),
    ("Noël 24/25",      D(2024,12,23), D(2025,1,5)),
    ("Carnaval 25",     D(2025,2,24),  D(2025,3,9)),
    ("Printemps 25",    D(2025,4,28),  D(2025,5,11)),
    ("Été 25",          D(2025,7,5),   D(2025,8,24)),
    ("Toussaint 25",    D(2025,10,20), D(2025,11,2)),
    ("Noël 25/26",      D(2025,12,22), D(2026,1,4)),
    ("Carnaval 26",     D(2026,2,16),  D(2026,2,27)),
    ("Printemps 26",    D(2026,4,27),  D(2026,5,10)),
    ("Été 26",          D(2026,7,4),   D(2026,8,23)),
]

