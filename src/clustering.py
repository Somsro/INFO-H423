from pathlib import Path
import numpy as np
import polars as pl
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from config import CLEAN_DATA, OUTPUT_DIR

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = OUTPUT_DIR / "ws5"

# 1. Load enriched orders and standardize date types
orders = pl.read_parquet(f"{CLEAN_DATA}/ws5/orders_enriched.parquet").with_columns([
    pl.col("order_datetime").cast(pl.Datetime),
    pl.col("pick_up_date").cast(pl.Date),
    pl.col("expiry_date").cast(pl.Date),
])

ref_date = orders["order_datetime"].max()

# 2. User-level aggregation (1 row = 1 user_id)
users_df = (
    orders
    .with_columns([
        (pl.col("new_price") * pl.col("quantity")).alias("line_spend"),
        pl.when(pl.col("old_price") > 0)
          .then((pl.col("old_price") - pl.col("new_price")) / pl.col("old_price"))
          .otherwise(0.0)
          .clip(0.0, 1.0)
          .alias("discount_rate"),
        (pl.col("expiry_date") - pl.col("pick_up_date")).dt.total_days().clip(0, 365).alias("shelf_life_days"),
        (pl.col("date_type").str.to_uppercase() == "DLC").cast(pl.Float64).alias("is_dlc"),
        pl.col("bio").cast(pl.Float64).alias("is_bio"),
    ])
    .group_by("user_id")
    .agg([
        # RFM & tenure indicators
        (pl.lit(ref_date) - pl.col("order_datetime").max()).dt.total_days().clip(0).alias("recency_days"),
        pl.col("order_id").n_unique().alias("total_orders"),
        pl.col("line_spend").sum().alias("monetary_total"),
        (pl.col("order_datetime").max() - pl.col("order_datetime").min()).dt.total_days().clip(0).alias("tenure_days"),
        
        # Anti-waste, pricing, and logistics habits
        pl.col("discount_rate").mean().alias("avg_discount_rate"),
        pl.col("shelf_life_days").mean().alias("avg_shelf_life_days"),
        pl.col("is_dlc").mean().alias("dlc_ratio"),
        pl.col("is_bio").mean().alias("bio_ratio"),
        pl.col("pickup_point").n_unique().alias("nb_pickup_points"),
        
        # Kept only for post-clustering audit (excluded from K-Means)
        pl.col("is_regular_client").max().alias("is_regular_flag"),
    ])
    .with_columns([
        (pl.col("monetary_total") / pl.col("total_orders")).alias("avg_basket"),
        pl.col("avg_shelf_life_days").fill_null(pl.col("avg_shelf_life_days").median()),
    ])
    .fill_nan(0.0)
    .fill_null(0.0)
)

print(f"Total number of unique customers: {users_df.height:,}")

# 3. Feature selection, skewness correction (log1p), and Z-score standardization
feature_cols = [
    "recency_days", "total_orders", "monetary_total", "avg_basket",
    "tenure_days", "avg_discount_rate", "avg_shelf_life_days",
    "dlc_ratio", "bio_ratio", "nb_pickup_points",
]
skewed_cols = ["recency_days", "total_orders", "monetary_total", "avg_basket", "tenure_days"]

X_df = users_df.select(feature_cols).with_columns([
    pl.col(c).clip(0).log1p() for c in skewed_cols
])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_df.to_numpy())

# 4. Evaluate the number of clusters k (Inertia SSE + Silhouette score)
print("\n--- Evaluating values of k ---")
for k in range(2, 8):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    # Sample up to 10,000 users to speed up exact pairwise distance computation
    sil = silhouette_score(X_scaled, labels, sample_size=min(10_000, len(X_scaled)), random_state=42)
    print(f"k = {k} | Inertia (SSE) = {km.inertia_:,.0f} | Silhouette = {sil:.3f}")

# 5. Train final model (adjust K_OPTIMAL based on the scores above)
K_OPTIMAL = 6
kmeans_final = KMeans(n_clusters=K_OPTIMAL, random_state=42, n_init=20)
users_segmented = users_df.with_columns(
    pl.Series("cluster", kmeans_final.fit_predict(X_scaled))
)

# 6. Cluster profiling (means on original scales) + is_regular_client audit
profile = (
    users_segmented
    .group_by("cluster")
    .agg([
        pl.len().alias("nb_clients"),
        (pl.len() / users_segmented.height * 100).round(1).alias("pct_clients"),
        pl.col("recency_days").mean().round(1).alias("recency_days"),
        pl.col("total_orders").mean().round(1).alias("total_orders"),
        pl.col("monetary_total").mean().round(1).alias("total_eur"),
        pl.col("avg_basket").mean().round(1).alias("avg_basket"),
        (pl.col("avg_discount_rate") * 100).mean().round(1).alias("avg_discount_pct"),
        pl.col("avg_shelf_life_days").mean().round(1).alias("dlc_days"),
        (pl.col("bio_ratio") * 100).mean().round(1).alias("bio_pct"),
        (pl.col("is_regular_flag") * 100).mean().round(1).alias("pct_regular_app"),
    ])
    .sort("cluster")
)

with pl.Config(tbl_cols=-1, tbl_width_chars=160):
    print("\n--- Customer segments profile ---")
    print(profile)

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
users_segmented.write_parquet(f"{OUTPUT_DIR}/user_segments.parquet")