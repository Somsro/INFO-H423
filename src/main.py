import polars as pl

pl.Config.set_tbl_cols(-1)    # afficher toutes les colonnes
pl.Config.set_tbl_rows(50)


def keep_valid_ean(df: pl.DataFrame) -> pl.DataFrame:
    if "ean_code" not in df.columns:
        raise ValueError("No column named 'ean_code' in the DataFrame")

    return df.filter(
        pl.col("ean_code").is_not_null()
        & pl.col("ean_code").str.contains(r"^[0-9]+$") #Accept only a series of digits
    )


def look(path):
    df = pl.read_parquet(path)
    print(f'Shape = {df.shape}')
    print("\nBad EANs:")
    bad_eans = df.filter(
    pl.col("ean_code").is_null()
    | ~pl.col("ean_code").str.contains(r"^[0-9]+$"))

    print(bad_eans)

    df = keep_valid_ean(df)
    print(f'Shape after filtering = {df.shape}')



look("data/raw/customer_orders_2024-01_2026-08.parquet")
print("Done")
look("data/raw/pickup_point_orders_2024-01_2026-08.parquet")
print("Done")
look("data/raw/product_reference.parquet")
print("Done")
look("data/raw/product_top_bruxelles_2024-01_2026-08.parquet")
print("Done")