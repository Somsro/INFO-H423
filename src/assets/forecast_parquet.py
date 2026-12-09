import argparse
from pathlib import Path

import pandas as pd
from ..config import CLEAN_DATA

# Permanently closed pickup points
EXCLUDED_PICKUP_POINTS = [
    "cf9122e336ffe78c",
    "be903990255560d6",
    "f46feb23542f588a",
    "b73fc63876e68b0b",
]

INPUT_DIR = CLEAN_DATA
OUTPUT_DIR = CLEAN_DATA / "forecast"


def to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.date


def build_dim_pickup_point(inp: Path) -> pd.DataFrame:
    """Build pickup_point IDs (1..N, ordered by first sale then hash) and retain the original hashes."""
    d = pd.read_parquet(inp / "pickup_point_daily_final.parquet",
                        columns=["pickup_point", "pick_up_date"])
    d = d[~d["pickup_point"].isin(EXCLUDED_PICKUP_POINTS)].copy()
    d["pick_up_date"] = pd.to_datetime(d["pick_up_date"])
    first = (d.groupby("pickup_point")["pick_up_date"].min()
               .reset_index()
               .sort_values(["pick_up_date", "pickup_point"])
               .reset_index(drop=True))
    dim = pd.DataFrame({
        "pickup_point": pd.Series(range(1, len(first) + 1), dtype="int32"),
        "pickup_point_hash": first["pickup_point"],
    })
    return dim


def build_dim_product(inp: Path) -> pd.DataFrame:
    r = pd.read_parquet(inp / "product_references_final.parquet",
                        columns=["ean_code_clean", "product_concept",
                                 "main_category", "bio"])
    dim = r.rename(columns={"ean_code_clean": "ean_code"})
    dim["ean_code"] = dim["ean_code"].astype("string")
    dim["bio"] = dim["bio"].astype("boolean").fillna(False).astype(bool) # If a product's bio status is missing, we assume it is not
    return dim.drop_duplicates("ean_code").reset_index(drop=True)


def build_fact_availability(inp: Path) -> pd.DataFrame:
    s = pd.read_parquet(inp / "product_snapshots_final.parquet",
                        columns=["snapshot_date", "ean_code_clean",
                                 "quantity_put_on_sale_start_of_day",
                                 "quantity_end_sales", "is_top"])
    f = (s.groupby(["snapshot_date", "ean_code_clean"], as_index=False)
           .agg(stock_start=("quantity_put_on_sale_start_of_day", "sum"),
                stock_end=("quantity_end_sales", "sum"),
                is_top=("is_top", "max")))
    f = f.rename(columns={"snapshot_date": "date", "ean_code_clean": "ean_code"})
    f["date"] = to_date(f["date"])
    f["stock_start"] = f["stock_start"].round().astype("int32")
    f["stock_end"] = f["stock_end"].round().astype("int32")
    f["on_sale"] = f["stock_start"] > 0 # Stock is considered shared among PP so if a product has > 0 stock, it is considered on sale for all PP
    return f[["date", "ean_code", "on_sale", "stock_start", "stock_end", "is_top"]]


def build_fact_sales(inp: Path, dim_pp: pd.DataFrame) -> pd.DataFrame:
    o = pd.read_parquet(inp / "customer_orders_final.parquet",
                        columns=["pick_up_date", "pickup_point", "ean_code_clean",
                                 "quantity", "has_hard_dq_issue",
                                 "dq_missing_pickup_point", "dq_unmatched_ean"])
    o = o[~(o["has_hard_dq_issue"] | o["dq_missing_pickup_point"]
            | o["dq_unmatched_ean"])]
    mapping = dict(zip(dim_pp["pickup_point_hash"], dim_pp["pickup_point"]))
    o = o[o["pickup_point"].isin(mapping)].copy()  # Exclude the four closed pickup points.
    o["pickup_point"] = o["pickup_point"].map(mapping).astype("int32")
    o["date"] = to_date(o["pick_up_date"])
    f = (o.groupby(["date", "pickup_point", "ean_code_clean"], as_index=False)
           ["quantity"].sum()
           .rename(columns={"ean_code_clean": "ean_code", "quantity": "units"}))
    f["units"] = f["units"].round().astype("int32")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=INPUT_DIR)
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    a = ap.parse_args()
    inp, out = Path(a.input_dir), Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    dim_pp = build_dim_pickup_point(inp)
    tables = {
        "dim_pickup_point": dim_pp,
        "dim_product": build_dim_product(inp),
        "fact_availability": build_fact_availability(inp),
        "fact_sales": build_fact_sales(inp, dim_pp),
    }
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} lignes -> {out / (name + '.parquet')}")


if __name__ == "__main__":
    main()