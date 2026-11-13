import polars as pl

pl.Config.set_tbl_cols(-1)    # afficher toutes les colonnes
pl.Config.set_tbl_rows(50)

df = pl.read_parquet("data/raw/product_reference.parquet")

print(df.head(10))
print("unique ean_code :")
print(df["ean_code"].n_unique())