import dagster as dg
import polars as pl

@dg.asset
def product_reference() -> dg.MaterializeResult:
    df = pl.read_parquet("data/raw/product_reference.parquet")
    return dg.MaterializeResult(
        metadata={
            "rows": df.height,
            "unique_ean": df["ean_code"].n_unique()
        }
    )

defs = dg.Definitions(assets=[product_reference])