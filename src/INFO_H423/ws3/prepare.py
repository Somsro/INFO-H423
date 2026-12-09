"""
WS3 - Preparation of dim_* and fact_* tables from the *_final Parquet files (WS1).

Pure functions: they take pandas DataFrames as input and return DataFrames.
No file reading or writing here: that is the responsibility of Dagster assets.
"""

import pandas as pd

# Permanently closed pickup points
EXCLUDED_PICKUP_POINTS = [
    "cf9122e336ffe78c",
    "be903990255560d6",
    "f46feb23542f588a",
    "b73fc63876e68b0b",
]

# Columns to read from each Parquet file (used by assets to limit memory usage)
PP_DAILY_COLS = ["pickup_point", "pick_up_date"]
PRODUCT_REFS_COLS = ["ean_code_clean", "product_concept", "main_category", "bio"]
SNAPSHOTS_COLS = [
    "snapshot_date",
    "ean_code_clean",
    "quantity_put_on_sale_start_of_day",
    "quantity_end_sales",
    "is_top",
]
ORDERS_COLS = [
    "pick_up_date",
    "pickup_point",
    "ean_code_clean",
    "quantity",
    "has_hard_dq_issue",
    "dq_missing_pickup_point",
    "dq_unmatched_ean",
]


def _to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.date


def build_dim_pickup_point(pp_daily: pd.DataFrame) -> pd.DataFrame:
    """IDs 1..N ordered by first sale date, then by hash. Retains the original hash.

    pp_daily: columns (pickup_point, pick_up_date)
    """
    d = pp_daily[~pp_daily["pickup_point"].isin(EXCLUDED_PICKUP_POINTS)].copy()
    d["pick_up_date"] = pd.to_datetime(d["pick_up_date"])
    first = (
        d.groupby("pickup_point")["pick_up_date"].min()
        .reset_index()
        .sort_values(["pick_up_date", "pickup_point"])
        .reset_index(drop=True)
    )
    return pd.DataFrame({
        "pickup_point": pd.Series(range(1, len(first) + 1), dtype="int32"),
        "pickup_point_hash": first["pickup_point"],
    })


def build_dim_product(refs: pd.DataFrame) -> pd.DataFrame:
    """One row per EAN with its concept, main category, and bio status.

    refs: columns (ean_code_clean, product_concept, main_category, bio)
    """
    dim = refs.rename(columns={"ean_code_clean": "ean_code"}).copy()
    dim["ean_code"] = dim["ean_code"].astype("string")
    # If the bio status is missing, assume the product is not organic.
    dim["bio"] = dim["bio"].astype("boolean").fillna(False).astype(bool)
    return dim.drop_duplicates("ean_code").reset_index(drop=True)


def build_fact_availability(snapshots: pd.DataFrame) -> pd.DataFrame:
    """(date, ean_code) -> on_sale, stock_start, stock_end, is_top.

    Stock is shared across pickup points: stock_start > 0 means the product is on sale everywhere.

    snapshots: columns (snapshot_date, ean_code_clean, quantity_put_on_sale_start_of_day,
                        quantity_end_sales, is_top)
    """
    f = (
        snapshots.groupby(["snapshot_date", "ean_code_clean"], as_index=False)
        .agg(
            stock_start=("quantity_put_on_sale_start_of_day", "sum"),
            stock_end=("quantity_end_sales", "sum"),
            is_top=("is_top", "max"),
        )
        .rename(columns={"snapshot_date": "date", "ean_code_clean": "ean_code"})
    )
    f["date"] = _to_date(f["date"])
    f["stock_start"] = f["stock_start"].round().astype("int32")
    f["stock_end"] = f["stock_end"].round().astype("int32")
    f["on_sale"] = f["stock_start"] > 0
    return f[["date", "ean_code", "on_sale", "stock_start", "stock_end", "is_top"]]


def build_fact_sales(orders: pd.DataFrame, dim_pp: pd.DataFrame) -> pd.DataFrame:
    """(date, pickup_point, ean_code) -> units.

    Excludes rows with data quality issues (dq_*) and closed pickup points.

    orders: columns defined by ORDERS_COLS
    dim_pp: output of build_dim_pickup_point
    """
    o = orders[
        ~(
            orders["has_hard_dq_issue"]
            | orders["dq_missing_pickup_point"]
            | orders["dq_unmatched_ean"]
        )
    ]
    mapping = dict(zip(dim_pp["pickup_point_hash"], dim_pp["pickup_point"]))
    o = o[o["pickup_point"].isin(mapping)].copy()  # Also excludes the four closed pickup points.
    o["pickup_point"] = o["pickup_point"].map(mapping).astype("int32")
    o["date"] = _to_date(o["pick_up_date"])

    f = (
        o.groupby(["date", "pickup_point", "ean_code_clean"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"ean_code_clean": "ean_code", "quantity": "units"})
    )
    f["units"] = f["units"].round().astype("int32")
    return f