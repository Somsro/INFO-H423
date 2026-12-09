from pathlib import Path
import polars as pl
from config import FILES, CLEAN_DATA

# We keep the columns we need for workstream 5
orders_cols = [
    "user_id", "order_id", "order_datetime", "ean_code_clean",
    "quantity", "old_price", "new_price",
    "pick_up_date", "expiry_date", "date_type",
    "pickup_point", "timeslot", "is_regular_client",
]
ref_cols = ["ean_code_clean", "main_category", "product_concept", "bio"]

# Data loading
orders = pl.read_parquet(FILES["orders"], columns=orders_cols)
prod_ref = pl.read_parquet(FILES["references"], columns=ref_cols)

# Filter out rows with null ean_code_clean in prod_ref and keep only unique ean_code_clean
ref_unique = (
    prod_ref
    .with_columns(pl.col("ean_code_clean").cast(pl.String).str.strip_chars())
    .filter(pl.col("ean_code_clean").is_not_null())
    .unique(subset=["ean_code_clean"], keep="first")
)

# Left join orders with the unique product references on ean_code_clean
orders_enriched = (
    orders
    .filter(pl.col("user_id").is_not_null())
    .with_columns(pl.col("ean_code_clean").cast(pl.String).str.strip_chars())
    .join(ref_unique, on="ean_code_clean", how="left")
    .with_columns([
        pl.col("main_category").fill_null("Unknown"),
        pl.col("product_concept").fill_null("Unknown"),
        pl.col("bio").fill_null(False),
    ])
)

# Verify the number of lines and the match rate of EAN codes 
nb_lignes = orders_enriched.height
nb_trouves = orders_enriched.filter(pl.col("main_category") != "Unknown").height
print(f"Lignes conservées : {nb_lignes:,}")
print(f"Taux de correspondance EAN : {(nb_trouves / nb_lignes) * 100:.1f}%")

Path(CLEAN_DATA).mkdir(parents=True, exist_ok=True)
Path(f"{CLEAN_DATA}/ws5").mkdir(parents=True, exist_ok=True)
orders_enriched.write_parquet(f"{CLEAN_DATA}/ws5/orders_enriched.parquet")