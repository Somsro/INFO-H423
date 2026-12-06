# %%
from pathlib import Path
import polars as pl

# Go up from the current folder until we find pyproject.toml = project root
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
RAW = ROOT / "data" / "raw"

pl.Config.set_tbl_cols(-1)
orders = pl.read_parquet(RAW / "customer_orders_2024-01_2026-08.parquet")
products = pl.read_parquet(RAW / "product_reference.parquet")

# %% Columns and types
print(orders.schema)
print(products.schema)

# %% Quick profile: missing values, distinct counts, min/max
orders.describe()

# %% Q1: what identifies a basket? Look at a few rows
orders.head(20)
# Answer: order_id identifies a basket (e.g. "d22551a6-1c57-47f9-b003-4531cb…")
# This makes sense, as one order_id always have a single customer, date and pickup point.

# %% Q2: of order lines whose ean_code is missing from the taxonomy
missing = orders.join(products, on="ean_code", how="anti")
print(f"{missing.height / orders.height:.2%} of lines have an unknown product")

# Every product must map to a concept. Products that do not map would silently disappear from the concept-level baskets
# %% Q2b: products present in the taxonomy but with no concept
lines = orders.join(products, on="ean_code", how="left")
print(f"{lines['product_concept'].null_count() / lines.height:.2%} of lines have no concept")
# Answer: none of the codes are missing from the taxonomy.
# We can map products to concepts



# %% Q3: basket sizes (replace "order_id" with the real basket column)
sizes = orders.group_by("order_id").agg(pl.col("ean_code").n_unique().alias("n_items"))
print(sizes["n_items"].describe())
print(f"{(sizes['n_items'] == 1).mean():.1%} of baskets have a single item")
# Answer: 1.5% of baskets have a single item, so we can ignore them for association rules.
# The reason we care about basket size is 
# - single-basket items lower every support value.
# - large baskets slow down the FP-Growth algorithm. So we will filter out baskets with < 2 items.

# %% Q4: number of distinct items per taxonomy level
products.select(pl.all().n_unique())
# Answer: Concept level reduces 64k products to ~1,000 items.
# A good starting point between too sparse (products) and too generic (categories).
# The final choice will come from comparing the rules at each level, as the brief asks.

# Purpose: to judge how coarse or fine each level is.
# - Too fine (64,000 EANs): each item is rare, supports are tiny, and are unlikely to find few reliable rules.
# - Too coarse (a dozen categories): rules become obvious, like "Epicerie → Boissons" which is too generic to be useful.

# %% Conclusion from the mined rules
import pandas as pd
rules = pd.read_parquet("data/output/ws6_rules.parquet")
rules.sort_values("lift", ascending=False).head(30)