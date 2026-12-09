from datetime import timedelta
from pathlib import Path
import sys
import dagster as dg
import numpy as np
import polars as pl
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, normalize
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CLEAN_DATA, FILES, OUTPUT_DIR

WS5_CLEAN_DIR = Path(CLEAN_DATA) / "ws5"
WS5_OUT_DIR = Path(OUTPUT_DIR) / "ws5"

ENRICHED_PATH = WS5_CLEAN_DIR / "orders_enriched.parquet"
SEGMENTS_PATH = WS5_OUT_DIR / "user_segments.parquet"
CHURN_PATH = WS5_OUT_DIR / "churn_predictions.parquet"
NEXT_PURCHASE_PATH = WS5_OUT_DIR / "next_purchase_predictions.parquet"

ORDERS_COLS = [
    "user_id", "order_id", "order_datetime", "ean_code_clean",
    "quantity", "old_price", "new_price",
    "pick_up_date", "expiry_date", "date_type",
    "pickup_point", "timeslot", "is_regular_client",
]
REF_COLS = ["ean_code_clean", "main_category", "product_concept", "bio"]


def _load_standardized_orders(enriched_path: Path) -> pl.DataFrame:
    """Load enriched orders and compute line-level spend, discount, shelf life, DLC, and bio indicators."""
    return pl.read_parquet(enriched_path).with_columns([
        pl.col("order_datetime").cast(pl.Datetime),
        pl.col("pick_up_date").cast(pl.Date),
        pl.col("expiry_date").cast(pl.Date),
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


def _build_churn_features(df_orders: pl.DataFrame, cutoff_date) -> pl.DataFrame:
    """Compute RFM, cadence regularity, recent momentum, and anti-waste features up to cutoff_date."""
    hist = df_orders.filter(pl.col("order_datetime") <= cutoff_date)

    inter_order_stats = (
        hist.select(["user_id", "order_id", "order_datetime"])
        .unique()
        .sort(["user_id", "order_datetime"])
        .with_columns(
            pl.col("order_datetime").diff().dt.total_days().over("user_id").alias("gap_days")
        )
        .group_by("user_id")
        .agg(pl.col("gap_days").std().fill_null(0.0).alias("std_days_between_orders"))
    )

    cutoff_30d = pl.lit(cutoff_date - timedelta(days=30))
    cutoff_60d = pl.lit(cutoff_date - timedelta(days=60))

    return (
        hist.group_by("user_id")
        .agg([
            (pl.lit(cutoff_date) - pl.col("order_datetime").max()).dt.total_days().clip(0).alias("recency_days"),
            pl.col("order_id").n_unique().alias("total_orders"),
            pl.col("order_id").filter(pl.col("order_datetime") >= cutoff_30d).n_unique().alias("orders_last_30d"),
            pl.col("order_id").filter(pl.col("order_datetime") >= cutoff_60d).n_unique().alias("orders_last_60d"),
            pl.col("line_spend").sum().alias("monetary_total"),
            (pl.col("order_datetime").max() - pl.col("order_datetime").min()).dt.total_days().clip(0).alias("tenure_days"),
            pl.col("discount_rate").mean().alias("avg_discount_rate"),
            pl.col("shelf_life_days").mean().alias("avg_shelf_life_days"),
            pl.col("is_dlc").mean().alias("dlc_ratio"),
            pl.col("is_bio").mean().alias("bio_ratio"),
            pl.col("pickup_point").n_unique().alias("nb_pickup_points"),
        ])
        .join(inter_order_stats, on="user_id", how="left")
        .with_columns([
            (pl.col("monetary_total") / pl.col("total_orders")).alias("avg_basket"),
            (pl.col("orders_last_30d") / pl.col("total_orders")).alias("recent_activity_ratio"),
            pl.when(pl.col("total_orders") > 1)
              .then(pl.col("tenure_days") / (pl.col("total_orders") - 1))
              .otherwise(pl.col("recency_days"))
              .alias("avg_days_between_orders"),
        ])
        .with_columns([
            pl.when(pl.col("avg_days_between_orders") > 0)
              .then(pl.col("recency_days") / pl.col("avg_days_between_orders"))
              .otherwise(1.0)
              .alias("relative_delay"),
            pl.when(pl.col("std_days_between_orders") > 0)
              .then((pl.col("recency_days") - pl.col("avg_days_between_orders")) / pl.col("std_days_between_orders"))
              .otherwise(0.0)
              .alias("delay_zscore"),
        ])
        .fill_nan(0.0)
        .fill_null(0.0)
    )


def _build_knn_interaction_index(
    df_orders: pl.DataFrame,
    ref_cutoff,
    half_life_days: float = 30.0,
    active_catalog_days: int = 30,
    min_neighbor_orders: int = 3,
):
    """Build sparse TF-IDF time-decayed user x product_concept matrices with active-catalog & mature-neighbor filters."""
    hist = df_orders.filter(pl.col("order_datetime") <= ref_cutoff)

    all_users = hist.select("user_id").unique().sort("user_id")["user_id"].to_list()
    user_to_idx = {u: i for i, u in enumerate(all_users)}

    mature_users = (
        hist.group_by("user_id")
        .agg(pl.col("order_id").n_unique().alias("n_orders"))
        .filter(pl.col("n_orders") >= min_neighbor_orders)["user_id"]
        .to_list()
    )
    neighbor_indices = np.array([user_to_idx[u] for u in mature_users], dtype=np.int32)

    valid_lines = hist.filter(
        (~pl.col("product_concept").is_in(["Inconnu", "Unknown"]))
        & pl.col("product_concept").is_not_null()
    )

    all_concepts = valid_lines.select("product_concept").unique().sort("product_concept")["product_concept"].to_list()
    concept_to_idx = {c: i for i, c in enumerate(all_concepts)}

    recent_concepts = set(
        valid_lines
        .filter(pl.col("order_datetime") >= ref_cutoff - timedelta(days=active_catalog_days))
        .select("product_concept")
        .unique()["product_concept"]
        .to_list()
    )
    active_mask = np.array([1.0 if c in recent_concepts else 0.0 for c in all_concepts], dtype=np.float32)

    decay_lambda = np.log(2.0) / half_life_days
    user_concept_weights = (
        valid_lines
        .group_by(["user_id", "order_id", "product_concept"])
        .agg([
            pl.col("order_datetime").min().alias("order_datetime"),
            pl.col("quantity").sum().alias("basket_qty"),
        ])
        .with_columns(
            ((pl.lit(ref_cutoff) - pl.col("order_datetime")).dt.total_days().clip(0) * (-decay_lambda))
            .exp()
            .mul(1.0 + pl.col("basket_qty").clip(1.0).log1p())
            .alias("decayed_weight")
        )
        .group_by(["user_id", "product_concept"])
        .agg(pl.col("decayed_weight").sum().alias("affinity"))
    )

    rows = [user_to_idx[u] for u in user_concept_weights["user_id"].to_list()]
    cols = [concept_to_idx[c] for c in user_concept_weights["product_concept"].to_list()]
    vals = user_concept_weights["affinity"].to_numpy().astype(np.float32)

    n_users, n_concepts = len(all_users), len(all_concepts)
    R_raw = sparse.csr_matrix((vals, (rows, cols)), shape=(n_users, n_concepts), dtype=np.float32)

    R_personal_norm = normalize(R_raw, norm="l2", axis=1)
    df_counts = np.asarray((R_raw > 0).sum(axis=0)).ravel()
    idf = (np.log((n_users + 1.0) / (df_counts + 1.0)) + 1.0).astype(np.float32)
    R_tfidf_norm = normalize(R_raw.multiply(idf), norm="l2", axis=1)
    R_bin = (R_raw > 0).astype(np.float32)

    col_sums = np.asarray(R_raw.sum(axis=0)).ravel() * active_mask
    global_pop_vec = (col_sums / col_sums.max()).astype(np.float32) if col_sums.max() > 0 else col_sums

    return (
        R_personal_norm,
        R_tfidf_norm,
        R_bin,
        neighbor_indices,
        user_to_idx,
        all_concepts,
        active_mask,
        global_pop_vec,
    )


def _recommend_topk_knn(
    target_user_ids: list,
    R_personal_norm: sparse.csr_matrix,
    R_tfidf_norm: sparse.csr_matrix,
    R_bin: sparse.csr_matrix,
    neighbor_indices: np.ndarray,
    user_to_idx: dict,
    all_concepts: list,
    active_mask: np.ndarray,
    global_pop_vec: np.ndarray,
    k_neighbors: int = 30,
    alpha: float = 0.85,
    shrinkage_beta: float = 3.0,
    top_k: int = 3,
    batch_size: int = 500,
) -> tuple[list[list[str]], np.ndarray]:
    """Recommend top-k active product_concepts using time-decayed personal repeat + IDF shrunk User-kNN."""
    n_target = len(target_user_ids)
    n_concepts = R_personal_norm.shape[1]
    n_neigh_pool = len(neighbor_indices)
    top_k_eff = min(top_k, n_concepts)

    R_neigh_tfidf = R_tfidf_norm[neighbor_indices]
    R_neigh_personal = R_personal_norm[neighbor_indices]
    R_neigh_bin = R_bin[neighbor_indices]

    target_indices = np.array([user_to_idx.get(u, -1) for u in target_user_ids], dtype=np.int32)
    top_concepts_all: list[list[str]] = []
    top_scores_all = np.zeros((n_target, top_k_eff), dtype=np.float32)

    for start in range(0, n_target, batch_size):
        end = min(start + batch_size, n_target)
        batch_idx = target_indices[start:end]
        B = end - start

        valid_mask = batch_idx >= 0
        safe_idx = np.where(valid_mask, batch_idx, 0)

        batch_personal = R_personal_norm[safe_idx].toarray()
        batch_personal[~valid_mask] = 0.0

        if k_neighbors <= 0 or alpha >= 1.0 or n_neigh_pool <= 1:
            knn_scores = np.zeros_like(batch_personal)
        else:
            k_eff = min(k_neighbors, n_neigh_pool - 1)
            batch_tfidf = R_tfidf_norm[safe_idx]
            batch_bin = R_bin[safe_idx]

            sim = (batch_tfidf @ R_neigh_tfidf.T).toarray()
            co_counts = (batch_bin @ R_neigh_bin.T).toarray()
            sim = sim * (co_counts / (co_counts + shrinkage_beta))
            sim[~valid_mask] = 0.0

            for local_i, ref_idx in enumerate(batch_idx):
                if ref_idx >= 0:
                    self_pos = np.where(neighbor_indices == ref_idx)[0]
                    if len(self_pos) > 0:
                        sim[local_i, self_pos[0]] = -1.0

            knn_idx = np.argpartition(sim, -k_eff, axis=1)[:, -k_eff:]
            knn_vals = np.maximum(np.take_along_axis(sim, knn_idx, axis=1), 0.0)
            row_sums = knn_vals.sum(axis=1, keepdims=True)
            knn_weights = np.where(row_sums > 0, knn_vals / np.maximum(row_sums, 1e-8), 0.0)

            row_ind = np.repeat(np.arange(B), k_eff)
            col_ind = knn_idx.ravel()
            S_batch = sparse.csr_matrix(
                (knn_weights.ravel(), (row_ind, col_ind)), shape=(B, n_neigh_pool), dtype=np.float32
            )

            knn_scores = (S_batch @ R_neigh_personal).toarray()
            knn_norms = np.linalg.norm(knn_scores, axis=1, keepdims=True)
            knn_scores = np.where(knn_norms > 0, knn_scores / np.maximum(knn_norms, 1e-8), 0.0)

        combined = (alpha * batch_personal + (1.0 - alpha) * knn_scores) * active_mask[None, :]
        combined += 1e-4 * global_pop_vec[None, :]

        part_cols = np.argpartition(combined, -top_k_eff, axis=1)[:, -top_k_eff:]
        part_scores = np.take_along_axis(combined, part_cols, axis=1)
        order = np.argsort(-part_scores, axis=1)

        sorted_cols = np.take_along_axis(part_cols, order, axis=1)
        sorted_scores = np.take_along_axis(part_scores, order, axis=1)

        top_scores_all[start:end] = sorted_scores
        for row in sorted_cols:
            top_concepts_all.append([all_concepts[c_idx] for c_idx in row])

    return top_concepts_all, top_scores_all


# ==============================================================================
# ASSET 1: EAN ENRICHMENT
# ==============================================================================
@dg.asset(description="Join cleaned customer orders with unique EAN product references.")
def ws5_orders_enriched(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    WS5_CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    orders = pl.read_parquet(FILES["orders"], columns=ORDERS_COLS)
    prod_ref = pl.read_parquet(FILES["references"], columns=REF_COLS)

    ref_unique = (
        prod_ref
        .with_columns(pl.col("ean_code_clean").cast(pl.String).str.strip_chars())
        .filter(pl.col("ean_code_clean").is_not_null())
        .unique(subset=["ean_code_clean"], keep="first")
    )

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
    orders_enriched.write_parquet(ENRICHED_PATH)

    nb_lines = orders_enriched.height
    nb_matched = orders_enriched.filter(pl.col("main_category") != "Unknown").height
    match_rate = (nb_matched / nb_lines * 100.0) if nb_lines > 0 else 0.0
    context.log.info(f"Kept lines: {nb_lines:,} | EAN match rate: {match_rate:.1f}%")

    return dg.MaterializeResult(
        metadata={
            "nb_lines": nb_lines,
            "ean_match_rate_pct": round(match_rate, 1),
            "path": str(ENRICHED_PATH),
        }
    )


# ==============================================================================
# ASSET 2: DELIVERABLE 1 - CUSTOMER SEGMENTS (K-MEANS + PICKUP POINT SPLIT)
# ==============================================================================
@dg.asset(
    deps=[ws5_orders_enriched],
    description="Segment customers with K-Means (k=6) on log1p-transformed RFM & anti-waste features and audit pickup point split.",
)
def ws5_user_segments(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    WS5_OUT_DIR.mkdir(parents=True, exist_ok=True)
    orders = _load_standardized_orders(ENRICHED_PATH)
    ref_date = orders["order_datetime"].max()

    # Primary pickup point per user
    user_main_pickup = (
        orders
        .with_columns(pl.col("pickup_point").fill_null("Unknown"))
        .group_by(["user_id", "pickup_point"])
        .agg(pl.col("order_id").n_unique().alias("orders_at_point"))
        .sort("orders_at_point", descending=True)
        .group_by("user_id")
        .agg(pl.col("pickup_point").first().alias("primary_pickup_point"))
    )

    users_df = (
        orders
        .group_by("user_id")
        .agg([
            (pl.lit(ref_date) - pl.col("order_datetime").max()).dt.total_days().clip(0).alias("recency_days"),
            pl.col("order_id").n_unique().alias("total_orders"),
            pl.col("line_spend").sum().alias("monetary_total"),
            (pl.col("order_datetime").max() - pl.col("order_datetime").min()).dt.total_days().clip(0).alias("tenure_days"),
            pl.col("discount_rate").mean().alias("avg_discount_rate"),
            pl.col("shelf_life_days").mean().alias("avg_shelf_life_days"),
            pl.col("is_dlc").mean().alias("dlc_ratio"),
            pl.col("is_bio").mean().alias("bio_ratio"),
            pl.col("pickup_point").n_unique().alias("nb_pickup_points"),
            pl.col("is_regular_client").max().alias("is_regular_flag"),
        ])
        .with_columns([
            (pl.col("monetary_total") / pl.col("total_orders")).alias("avg_basket"),
            pl.col("avg_shelf_life_days").fill_null(pl.col("avg_shelf_life_days").median()),
        ])
        .join(user_main_pickup, on="user_id", how="left")
        .fill_nan(0.0)
        .fill_null(0.0)
    )

    feature_cols = [
        "recency_days", "total_orders", "monetary_total", "avg_basket",
        "tenure_days", "avg_discount_rate", "avg_shelf_life_days",
        "dlc_ratio", "bio_ratio", "nb_pickup_points",
    ]
    skewed_cols = ["recency_days", "total_orders", "monetary_total", "avg_basket", "tenure_days"]

    X_df = users_df.select(feature_cols).with_columns([
        pl.col(c).clip(0).log1p() for c in skewed_cols
    ])
    X_scaled = StandardScaler().fit_transform(X_df.to_numpy())

    # Evaluate k = 2..7
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels, sample_size=min(10_000, len(X_scaled)), random_state=42)
        context.log.info(f"k = {k} | Inertia (SSE) = {km.inertia_:,.0f} | Silhouette = {sil:.3f}")

    K_OPTIMAL = 6
    kmeans_final = KMeans(n_clusters=K_OPTIMAL, random_state=42, n_init=20)
    cluster_labels = kmeans_final.fit_predict(X_scaled)
    final_sil = float(silhouette_score(X_scaled, cluster_labels, sample_size=min(10_000, len(X_scaled)), random_state=42))

    users_segmented = users_df.with_columns(pl.Series("cluster", cluster_labels))
    users_segmented.write_parquet(SEGMENTS_PATH)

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

    total_users = orders["user_id"].n_unique()
    total_rev = float(orders["line_spend"].sum())
    pickup_split = (
        orders
        .with_columns(pl.col("pickup_point").fill_null("Unknown"))
        .group_by("pickup_point")
        .agg([
            pl.col("user_id").n_unique().alias("n_customers"),
            pl.col("order_id").n_unique().alias("n_orders"),
            pl.col("line_spend").sum().round(2).alias("total_revenue_eur"),
        ])
        .with_columns([
            (pl.col("n_customers") / total_users * 100).round(1).alias("customer_reach_pct"),
            (pl.col("total_revenue_eur") / total_rev * 100).round(1).alias("revenue_share_pct"),
        ])
        .sort("total_revenue_eur", descending=True)
    )

    with pl.Config(tbl_cols=-1, tbl_width_chars=180):
        print("\n=== 1. CUSTOMER SEGMENTS PROFILE ===")
        print(profile)
        print("\n=== PICKUP POINT SPLIT (Customers & Revenue) ===")
        print(pickup_split)

    return dg.MaterializeResult(
        metadata={
            "n_users": users_segmented.height,
            "k_clusters": K_OPTIMAL,
            "silhouette_score": round(final_sil, 3),
            "path": str(SEGMENTS_PATH),
        }
    )


# ==============================================================================
# ASSET 3: DELIVERABLE 2 - CHURN INDICATORS
# ==============================================================================
@dg.asset(
    deps=[ws5_orders_enriched, ws5_user_segments],
    description="Evaluate rolling 45-day churn models, tune optimal F1 threshold, and score customer churn indicators.",
)
def ws5_churn_predictions(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    WS5_OUT_DIR.mkdir(parents=True, exist_ok=True)
    orders = _load_standardized_orders(ENRICHED_PATH)
    max_date = orders["order_datetime"].max()
    segments = pl.read_parquet(SEGMENTS_PATH).select(["user_id", "cluster", "primary_pickup_point"])

    churn_feature_cols = [
        "recency_days", "total_orders", "orders_last_30d", "orders_last_60d",
        "monetary_total", "tenure_days", "avg_discount_rate", "avg_shelf_life_days",
        "dlc_ratio", "bio_ratio", "nb_pickup_points", "std_days_between_orders",
        "avg_basket", "recent_activity_ratio", "avg_days_between_orders",
        "relative_delay", "delay_zscore",
    ]

    cutoffs = [max_date - timedelta(days=45 * i) for i in range(1, 7)]
    snapshots = []
    for cutoff in cutoffs:
        X_snap = _build_churn_features(orders, cutoff)
        future_window = orders.filter(
            (pl.col("order_datetime") > cutoff)
            & (pl.col("order_datetime") <= cutoff + timedelta(days=45))
        )
        active_next_45d = future_window.select("user_id").unique().with_columns(pl.lit(0).alias("target_churn"))
        snap_labeled = (
            X_snap
            .filter(pl.col("recency_days") <= 90)
            .join(active_next_45d, on="user_id", how="left")
            .with_columns([
                pl.col("target_churn").fill_null(1),
                pl.lit(cutoff).alias("cutoff_date"),
            ])
        )
        snapshots.append(snap_labeled)

    dataset_churn = pl.concat(snapshots)
    X_c = dataset_churn.select(churn_feature_cols).to_numpy()
    y_c = dataset_churn["target_churn"].to_numpy()
    groups_c = dataset_churn["user_id"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5)
    churn_models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4, criterion="entropy", min_samples_leaf=15, random_state=42
        ),
        "Random Forest (Focused)": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=10, n_jobs=-1, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=42
        ),
        "Logistic Regression (L2)": make_pipeline(
            FunctionTransformer(np.arcsinh),
            StandardScaler(),
            LogisticRegression(C=0.5, max_iter=1000, random_state=42),
        ),
    }

    best_churn_name = ""
    best_churn_score = (-1.0, -1.0)
    for name, model in churn_models.items():
        cv = cross_validate(model, X_c, y_c, groups=groups_c, cv=sgkf, scoring=["precision", "recall", "f1", "roc_auc"])
        mean_auc = float(cv["test_roc_auc"].mean())
        mean_f1 = float(cv["test_f1"].mean())
        context.log.info(
            f"{name:26s} | Precision: {cv['test_precision'].mean():.3f} | "
            f"Recall: {cv['test_recall'].mean():.3f} | F1: {mean_f1:.3f} | ROC-AUC: {mean_auc:.3f}"
        )
        score_tuple = (round(mean_auc, 4), round(mean_f1, 4))
        if score_tuple > best_churn_score:
            best_churn_score = score_tuple
            best_churn_name = name

    best_churn_model = churn_models[best_churn_name]
    oof_probs = cross_val_predict(best_churn_model, X_c, y_c, groups=groups_c, cv=sgkf, method="predict_proba")[:, 1]

    best_threshold = 0.50
    best_f1 = -1.0
    for thresh in [0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]:
        preds = (oof_probs >= thresh).astype(int)
        if preds.sum() > 0:
            f1 = f1_score(y_c, preds)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = thresh

    best_churn_model.fit(X_c, y_c)

    X_current_churn = _build_churn_features(orders, max_date)
    churn_probs = best_churn_model.predict_proba(X_current_churn.select(churn_feature_cols).to_numpy())[:, 1]

    churn_df = (
        X_current_churn
        .select([
            "user_id",
            "recency_days",
            "orders_last_30d",
            "orders_last_60d",
            "total_orders",
            "monetary_total",
            "avg_days_between_orders",
            "delay_zscore",
        ])
        .with_columns([
            pl.col("monetary_total").round(2),
            pl.col("avg_days_between_orders").round(1),
            pl.col("delay_zscore").round(2),
            pl.Series("churn_probability", np.round(churn_probs, 3)),
            pl.Series("predicted_churn", (churn_probs >= best_threshold).astype(int)),
        ])
        .with_columns(
            pl.when(pl.col("churn_probability") >= 0.60)
              .then(pl.lit("High"))
              .when(pl.col("churn_probability") >= best_threshold)
              .then(pl.lit("Medium"))
              .otherwise(pl.lit("Low"))
              .alias("churn_risk_tier")
        )
        .join(segments, on="user_id", how="left")
    )
    churn_df.write_parquet(CHURN_PATH)

    with pl.Config(tbl_cols=-1, tbl_width_chars=180):
        print("\n=== 2. CHURN INDICATORS (Active users <= 60d sorted by churn risk) ===")
        print(churn_df.filter(pl.col("recency_days") <= 60).sort("churn_probability", descending=True).head(10))

    return dg.MaterializeResult(
        metadata={
            "best_model": best_churn_name,
            "roc_auc": round(best_churn_score[0], 3),
            "optimal_threshold": best_threshold,
            "best_f1": round(best_f1, 3),
            "path": str(CHURN_PATH),
        }
    )


# ==============================================================================
# ASSET 4: DELIVERABLE 3 - NEXT-PURCHASE MODEL
# ==============================================================================
@dg.asset(
    deps=[ws5_orders_enriched, ws5_user_segments],
    description="Run dual-engine next-purchase model: Sequential Random Forest (main_category) + Time-Decayed User-kNN (product_concept).",
)
def ws5_next_purchase_predictions(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    WS5_OUT_DIR.mkdir(parents=True, exist_ok=True)
    orders = _load_standardized_orders(ENRICHED_PATH)
    max_date = orders["order_datetime"].max()
    segments = pl.read_parquet(SEGMENTS_PATH).select(["user_id", "cluster", "primary_pickup_point"])

    # --- Engine B1: Sequential Random Forest on main_category ---
    basket_dominant = (
        orders.filter(~pl.col("main_category").is_in(["Inconnu", "Unknown"]))
        .group_by(["user_id", "order_id", "main_category"])
        .agg(pl.col("line_spend").sum().alias("cat_spend"))
        .sort("cat_spend", descending=True)
        .group_by(["user_id", "order_id"])
        .agg(pl.col("main_category").first().alias("dominant_category"))
    )

    cat_basket_piv = (
        orders.group_by(["user_id", "order_id", "main_category"])
        .agg(pl.col("line_spend").sum().alias("cat_spend"))
        .pivot(on="main_category", index=["user_id", "order_id"], values="cat_spend")
        .fill_null(0.0)
    )
    raw_cat_cols = [c for c in cat_basket_piv.columns if c not in ["user_id", "order_id"]]
    cat_basket_piv = cat_basket_piv.rename({c: f"cat_{c}" for c in raw_cat_cols})
    cat_feature_cols = [f"cat_{c}" for c in raw_cat_cols]
    recent3_cat_cols = [f"recent3_cat_{c}" for c in raw_cat_cols]

    baskets = (
        orders.group_by(["user_id", "order_id"])
        .agg([
            pl.col("order_datetime").min().alias("order_datetime"),
            pl.col("line_spend").sum().alias("basket_spend"),
            pl.col("quantity").sum().alias("basket_items"),
            pl.col("discount_rate").mean().alias("basket_discount"),
            pl.col("shelf_life_days").mean().alias("basket_shelf_life"),
            pl.col("is_dlc").mean().alias("basket_dlc"),
            pl.col("is_bio").mean().alias("basket_bio"),
        ])
        .join(basket_dominant, on=["user_id", "order_id"], how="left")
        .with_columns(pl.col("dominant_category").fill_null("Other"))
        .join(cat_basket_piv, on=["user_id", "order_id"], how="left")
        .fill_null(0.0)
        .sort(["user_id", "order_datetime", "order_id"])
        .with_columns([
            pl.col("order_datetime").dt.weekday().alias("order_weekday"),
            pl.col("order_datetime").dt.month().alias("order_month"),
            pl.int_range(1, pl.len() + 1).over("user_id").alias("cum_orders"),
            pl.col("basket_spend").cum_sum().over("user_id").alias("cum_spend"),
            (
                pl.col("basket_spend")
                + pl.col("basket_spend").shift(1).over("user_id").fill_null(0.0)
                + pl.col("basket_spend").shift(2).over("user_id").fill_null(0.0)
            ).alias("recent3_spend"),
            pl.col("basket_discount").cum_sum().over("user_id").alias("cum_discount_sum"),
            pl.col("basket_shelf_life").cum_sum().over("user_id").alias("cum_shelf_life_sum"),
            pl.col("basket_dlc").cum_sum().over("user_id").alias("cum_dlc_sum"),
            pl.col("basket_bio").cum_sum().over("user_id").alias("cum_bio_sum"),
            (pl.col("order_datetime") - pl.col("order_datetime").first().over("user_id"))
              .dt.total_days()
              .clip(0)
              .alias("tenure_days"),
            pl.col("order_datetime").diff().dt.total_days().over("user_id").fill_null(0).alias("days_since_prev_order"),
            *[
                (
                    pl.col(c)
                    + pl.col(c).shift(1).over("user_id").fill_null(0.0)
                    + pl.col(c).shift(2).over("user_id").fill_null(0.0)
                ).alias(f"recent3_{c}")
                for c in cat_feature_cols
            ],
            *[pl.col(c).cum_sum().over("user_id") for c in cat_feature_cols],
        ])
        .with_columns([
            (pl.col("cum_spend") / pl.col("cum_orders")).alias("cum_avg_basket"),
            (pl.col("cum_discount_sum") / pl.col("cum_orders")).alias("cum_avg_discount"),
            (pl.col("cum_shelf_life_sum") / pl.col("cum_orders")).alias("cum_avg_shelf_life"),
            (pl.col("cum_dlc_sum") / pl.col("cum_orders")).alias("cum_dlc_ratio"),
            (pl.col("cum_bio_sum") / pl.col("cum_orders")).alias("cum_bio_ratio"),
            pl.when(pl.col("cum_orders") > 1)
              .then(pl.col("tenure_days") / (pl.col("cum_orders") - 1))
              .otherwise(0.0)
              .alias("avg_days_between_orders"),
            *[
                pl.when(pl.col("cum_spend") > 0)
                  .then(pl.col(c) / pl.col("cum_spend"))
                  .otherwise(0.0)
                  .alias(c)
                for c in cat_feature_cols
            ],
            *[
                pl.when(pl.col("recent3_spend") > 0)
                  .then(pl.col(rc) / pl.col("recent3_spend"))
                  .otherwise(0.0)
                  .alias(rc)
                for rc in recent3_cat_cols
            ],
        ])
        .drop(["cum_discount_sum", "cum_shelf_life_sum", "cum_dlc_sum", "cum_bio_sum", "recent3_spend"])
    )

    baskets_encoded = baskets.with_columns([
        pl.col("dominant_category").alias("last_dominant_category"),
        pl.col("dominant_category").shift(-1).over("user_id").alias("target_next_category"),
    ]).to_dummies(columns=["dominant_category"])

    next_feature_cols = [
        c for c in baskets_encoded.columns
        if c not in ["user_id", "order_id", "order_datetime", "last_dominant_category", "target_next_category"]
    ]

    transitions_mature = baskets_encoded.filter(
        pl.col("target_next_category").is_not_null() & (pl.col("cum_orders") >= 3)
    )
    cat_counts = transitions_mature.group_by("target_next_category").len()
    dataset_next = (
        transitions_mature
        .join(cat_counts, on="target_next_category")
        .with_columns(
            pl.when(pl.col("len") >= 250)
              .then(pl.col("target_next_category"))
              .otherwise(pl.lit("Other"))
              .alias("target_next_category")
        )
        .drop("len")
    )

    T0_next = max_date - timedelta(days=45)
    train_next = dataset_next.filter(pl.col("order_datetime") <= T0_next)
    test_next = dataset_next.filter(pl.col("order_datetime") > T0_next)

    X_tr = train_next.select(next_feature_cols).to_numpy()
    y_tr = train_next["target_next_category"].to_numpy()
    X_te = test_next.select(next_feature_cols).to_numpy()
    y_te = test_next["target_next_category"].to_numpy()

    next_cat_models = {
        "Naive Bayes (Baseline)": GaussianNB(),
        "Sequential Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=8, learning_rate=0.05, min_samples_leaf=20, random_state=42
        ),
    }

    best_cat_name = ""
    best_cat_top3 = -1.0
    for name, model in next_cat_models.items():
        model.fit(X_tr, y_tr)
        probas_te = model.predict_proba(X_te)
        top1_acc = float(np.mean(model.classes_[np.argmax(probas_te, axis=1)] == y_te))
        top3_preds = model.classes_[np.argsort(probas_te, axis=1)[:, -3:]]
        top3_acc = float(np.mean([y_te[i] in top3_preds[i] for i in range(len(y_te))]))
        context.log.info(f"{name:26s} | Top-1 Acc: {top1_acc*100:.1f}% | Top-3 Acc: {top3_acc*100:.1f}%")
        if top3_acc > best_cat_top3:
            best_cat_top3 = top3_acc
            best_cat_name = name

    best_next_cat_model = next_cat_models[best_cat_name]
    best_next_cat_model.fit(
        dataset_next.select(next_feature_cols).to_numpy(),
        dataset_next["target_next_category"].to_numpy(),
    )

    # --- Engine B2: Temporal Evaluation & Inference for product_concept User-kNN ---
    (
        R_eval_personal, R_eval_tfidf, R_eval_bin, eval_neighbor_idx,
        eval_user_to_idx, eval_concepts, eval_active_mask, eval_global_pop,
    ) = _build_knn_interaction_index(orders, T0_next, half_life_days=30.0)

    future_orders_eval = orders.filter(pl.col("order_datetime") > T0_next)
    first_future_basket = (
        future_orders_eval
        .sort("order_datetime")
        .group_by("user_id")
        .agg(pl.col("order_id").first().alias("next_order_id"))
    )
    actual_next_basket = (
        future_orders_eval
        .join(first_future_basket, left_on=["user_id", "order_id"], right_on=["user_id", "next_order_id"], how="inner")
        .filter((~pl.col("product_concept").is_in(["Inconnu", "Unknown"])) & pl.col("product_concept").is_not_null())
        .group_by("user_id")
        .agg(pl.col("product_concept").unique().implode().alias("actual_concepts"))
        .filter(pl.col("user_id").is_in(list(eval_user_to_idx.keys())))
    )
    eval_users = actual_next_basket["user_id"].to_list()
    actual_lists = [set(x) for x in actual_next_basket["actual_concepts"].to_list()]

    knn_configs = {
        "Popularity Baseline (alpha=0.0, k=0)": (0, 0.0),
        "Personal Time-Decayed Repeat (alpha=1.0)": (1, 1.0),
        "Hybrid Repeat + User-kNN (k=30, alpha=0.85)": (30, 0.85),
        "Hybrid Repeat + User-kNN (k=50, alpha=0.65)": (50, 0.65),
    }

    best_knn_name = ""
    best_knn_params = (30, 0.85)
    best_hr3 = -1.0
    best_prec3 = 0.0

    for name, (k_val, alpha_val) in knn_configs.items():
        preds_top3, _ = _recommend_topk_knn(
            eval_users, R_eval_personal, R_eval_tfidf, R_eval_bin, eval_neighbor_idx,
            eval_user_to_idx, eval_concepts, eval_active_mask, eval_global_pop,
            k_neighbors=k_val, alpha=alpha_val, top_k=3,
        )
        hr1 = float(np.mean([preds_top3[i][0] in actual_lists[i] for i in range(len(eval_users))]))
        n_hits = [len(set(preds_top3[i]) & actual_lists[i]) for i in range(len(eval_users))]
        hr3 = float(np.mean([h > 0 for h in n_hits]))
        prec3 = float(np.mean([h / 3.0 for h in n_hits]))
        context.log.info(
            f"{name:44s} | Concept HR@1: {hr1*100:5.1f}% | Concept HR@3: {hr3*100:5.1f}% | Precision@3: {prec3*100:5.1f}%"
        )
        if hr3 > best_hr3 and k_val > 0:
            best_hr3 = hr3
            best_prec3 = prec3
            best_knn_name = name
            best_knn_params = (k_val, alpha_val)

    # --- Final Scoring Table at max_date ---
    latest_baskets = baskets_encoded.filter(pl.col("target_next_category").is_null())
    next_cat_probs = best_next_cat_model.predict_proba(latest_baskets.select(next_feature_cols).to_numpy())

    top1_cat_idx = np.argmax(next_cat_probs, axis=1)
    top1_cats = best_next_cat_model.classes_[top1_cat_idx]
    top1_cat_probs = np.round(np.max(next_cat_probs, axis=1), 3)
    top3_cat_idx = np.argsort(next_cat_probs, axis=1)[:, -3:][:, ::-1]
    top3_cats_str = [" > ".join(best_next_cat_model.classes_[row]) for row in top3_cat_idx]

    (
        R_full_personal, R_full_tfidf, R_full_bin, full_neighbor_idx,
        full_user_to_idx, full_concepts, full_active_mask, full_global_pop,
    ) = _build_knn_interaction_index(orders, max_date, half_life_days=30.0)

    scored_users = latest_baskets["user_id"].to_list()
    best_k, best_alpha = best_knn_params
    final_top3_concepts, final_top3_scores = _recommend_topk_knn(
        scored_users, R_full_personal, R_full_tfidf, R_full_bin, full_neighbor_idx,
        full_user_to_idx, full_concepts, full_active_mask, full_global_pop,
        k_neighbors=best_k, alpha=best_alpha, top_k=3,
    )

    next_purchase_df = (
        latest_baskets
        .select([
            "user_id",
            pl.col("cum_orders").alias("total_orders"),
            pl.col("order_datetime").dt.date().alias("last_order_date"),
            "last_dominant_category",
        ])
        .with_columns([
            pl.Series("top1_next_category", top1_cats),
            pl.Series("top1_category_prob", top1_cat_probs),
            pl.Series("top3_next_categories", top3_cats_str),
            pl.Series("top1_next_concept", [r[0] for r in final_top3_concepts]),
            pl.Series("top1_concept_score", np.round(final_top3_scores[:, 0], 3)),
            pl.Series("top3_next_concepts", [" > ".join(r) for r in final_top3_concepts]),
        ])
        .join(segments, on="user_id", how="left")
    )
    next_purchase_df.write_parquet(NEXT_PURCHASE_PATH)

    with pl.Config(tbl_cols=-1, tbl_width_chars=180):
        print("\n=== 3. NEXT-PURCHASE PREDICTIONS (Dual Engine: Sequential RF Categories + User-kNN Concepts) ===")
        print(next_purchase_df.sort(["top1_category_prob", "top1_concept_score"], descending=True).head(10))

    return dg.MaterializeResult(
        metadata={
            "category_model": best_cat_name,
            "category_top3_acc_pct": round(best_cat_top3 * 100, 1),
            "concept_model": best_knn_name,
            "concept_hr3_pct": round(best_hr3 * 100, 1),
            "concept_precision3_pct": round(best_prec3 * 100, 1),
            "path": str(NEXT_PURCHASE_PATH),
        }
    )


defs = dg.Definitions(
    assets=[
        ws5_orders_enriched,
        ws5_user_segments,
        ws5_churn_predictions,
        ws5_next_purchase_predictions,
    ]
)