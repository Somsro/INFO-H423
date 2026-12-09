from datetime import timedelta
from pathlib import Path
import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, normalize
from sklearn.tree import DecisionTreeClassifier

# 1. Load enriched order data and standardize date/feature columns
orders = pl.read_parquet("output/ws5_orders_enriched.parquet").with_columns([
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

max_date = orders["order_datetime"].max()
print(f"Dataset max date: {max_date}")


def build_churn_features_focused(df_orders: pl.DataFrame, cutoff_date) -> pl.DataFrame:
    """Compute focused RFM, cadence regularity, and recent momentum features up to cutoff_date."""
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

    features = (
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
    return features


# ==============================================================================
# MODEL A: CHURN PREDICTION (Rolling Cutoffs + Focused Features + Threshold Tuning)
# ==============================================================================
cutoffs = [max_date - timedelta(days=45 * i) for i in range(1, 7)]
snapshots = []

for cutoff in cutoffs:
    X_snap = build_churn_features_focused(orders, cutoff)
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
churn_feature_cols = [c for c in dataset_churn.columns if c not in ["user_id", "cutoff_date", "target_churn"]]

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

print(
    f"\n--- Rolling Churn Evaluation (n = {len(y_c):,} snapshots across {len(cutoffs)} cutoffs | "
    f"{len(churn_feature_cols)} features | Base churn rate = {y_c.mean()*100:.1f}%) ---"
)

best_churn_name = ""
best_churn_score = (-1.0, -1.0)
for name, model in churn_models.items():
    cv = cross_validate(model, X_c, y_c, groups=groups_c, cv=sgkf, scoring=["precision", "recall", "f1", "roc_auc"])
    mean_auc = float(cv["test_roc_auc"].mean())
    mean_f1 = float(cv["test_f1"].mean())
    print(
        f"{name:26s} | Precision: {cv['test_precision'].mean():.3f} | "
        f"Recall: {cv['test_recall'].mean():.3f} | F1: {mean_f1:.3f} | "
        f"ROC-AUC: {mean_auc:.3f}"
    )
    score_tuple = (round(mean_auc, 4), round(mean_f1, 4))
    if score_tuple > best_churn_score:
        best_churn_score = score_tuple
        best_churn_name = name

best_churn_model = churn_models[best_churn_name]
print(f"Selected Churn model (ROC-AUC + F1 tie-breaker): {best_churn_name} (AUC = {best_churn_score[0]:.3f})")

oof_probs = cross_val_predict(best_churn_model, X_c, y_c, groups=groups_c, cv=sgkf, method="predict_proba")[:, 1]
print("\n--- Churn Precision / Recall Trade-off by Probability Threshold ---")
best_threshold = 0.50
best_f1 = -1.0

for thresh in [0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]:
    preds = (oof_probs >= thresh).astype(int)
    if preds.sum() > 0:
        p = precision_score(y_c, preds)
        r = recall_score(y_c, preds)
        f1 = f1_score(y_c, preds)
        print(f"Threshold >= {thresh:.2f} | Flagged: {preds.sum():4d} | Precision: {p:.3f} | Recall: {r:.3f} | F1: {f1:.3f}")
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh

print(f"Optimal F1 decision threshold: {best_threshold:.2f} (F1 = {best_f1:.3f})")
best_churn_model.fit(X_c, y_c)


# ==============================================================================
# MODEL B: TIME-DECAYED REPEAT + USER-KNN NEXT PURCHASE (DIRECTLY ON PRODUCT_CONCEPT)
# ==============================================================================
def build_knn_interaction_index(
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

    # Identify mature users (>= min_neighbor_orders) eligible to act as K-NN neighbors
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

    # Active catalog mask: concepts ordered at least once in the last `active_catalog_days`
    recent_concepts = set(
        valid_lines
        .filter(pl.col("order_datetime") >= ref_cutoff - timedelta(days=active_catalog_days))
        .select("product_concept")
        .unique()["product_concept"]
        .to_list()
    )
    active_mask = np.array([1.0 if c in recent_concepts else 0.0 for c in all_concepts], dtype=np.float32)

    concept_cat_df = (
        valid_lines
        .filter((~pl.col("main_category").is_in(["Inconnu", "Unknown"])) & pl.col("main_category").is_not_null())
        .group_by(["product_concept", "main_category"])
        .agg(pl.col("line_spend").sum().alias("cat_spend"))
        .sort("cat_spend", descending=True)
        .group_by("product_concept")
        .agg(pl.col("main_category").first().alias("main_category"))
    )
    concept_to_cat = dict(zip(concept_cat_df["product_concept"].to_list(), concept_cat_df["main_category"].to_list()))

    # Aggregate at basket level first so bulk quantities don't distort frequency, then apply time decay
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

    # Personal normalized matrix (all users)
    R_personal_norm = normalize(R_raw, norm="l2", axis=1)

    # IDF-weighted normalized matrix for neighbor similarity (penalizes ubiquitous staples)
    df_counts = np.asarray((R_raw > 0).sum(axis=0)).ravel()
    idf = (np.log((n_users + 1.0) / (df_counts + 1.0)) + 1.0).astype(np.float32)
    R_tfidf_norm = normalize(R_raw.multiply(idf), norm="l2", axis=1)

    # Binary presence matrix for co-purchase shrinkage
    R_bin = (R_raw > 0).astype(np.float32)

    # Active-filtered global popularity fallback
    col_sums = np.asarray(R_raw.sum(axis=0)).ravel() * active_mask
    global_pop_vec = (col_sums / col_sums.max()).astype(np.float32) if col_sums.max() > 0 else col_sums

    return (
        R_personal_norm,
        R_tfidf_norm,
        R_bin,
        neighbor_indices,
        user_to_idx,
        all_concepts,
        concept_to_cat,
        active_mask,
        global_pop_vec,
    )


def recommend_topk_knn(
    target_user_ids: list,
    R_personal_norm: sparse.csr_matrix,
    R_tfidf_norm: sparse.csr_matrix,
    R_bin: sparse.csr_matrix,
    neighbor_indices: np.ndarray,
    user_to_idx: dict,
    all_concepts: list,
    active_mask: np.ndarray,
    global_pop_vec: np.ndarray,
    k_neighbors: int = 20,
    alpha: float = 0.75,
    shrinkage_beta: float = 3.0,
    top_k: int = 3,
    batch_size: int = 500,
) -> tuple[list[list[str]], np.ndarray]:
    """Recommend top-k active product_concepts using time-decayed repeat + IDF shrunk User-kNN."""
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

            # Cosine similarity on IDF-weighted profiles + co-purchase shrinkage
            sim = (batch_tfidf @ R_neigh_tfidf.T).toarray()
            co_counts = (batch_bin @ R_neigh_bin.T).toarray()
            sim = sim * (co_counts / (co_counts + shrinkage_beta))
            sim[~valid_mask] = 0.0

            # Exclude self-similarity if target user is in neighbor pool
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

        # Combine personal repeat + neighbor score, restricted to active catalog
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


# --- Temporal Evaluation of K-NN Recommender on Future Baskets (> T0_next) ---
T0_next = max_date - timedelta(days=45)
(
    R_eval_personal,
    R_eval_tfidf,
    R_eval_bin,
    eval_neighbor_idx,
    eval_user_to_idx,
    eval_concepts,
    eval_concept_to_cat,
    eval_active_mask,
    eval_global_pop,
) = build_knn_interaction_index(orders, T0_next, half_life_days=30.0)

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
    .agg([
        pl.col("product_concept").unique().implode().alias("actual_concepts"),
        pl.col("main_category").first().alias("sample_category"),
    ])
)

# Evaluate on returning users known at T0_next
eval_df = actual_next_basket.filter(pl.col("user_id").is_in(list(eval_user_to_idx.keys())))
eval_users = eval_df["user_id"].to_list()
actual_lists = [set(x) for x in eval_df["actual_concepts"].to_list()]

# Also compute actual dominant category of the first future basket for category comparison
actual_dom_cat_df = (
    future_orders_eval
    .join(first_future_basket, left_on=["user_id", "order_id"], right_on=["user_id", "next_order_id"], how="inner")
    .filter(~pl.col("main_category").is_in(["Inconnu", "Unknown"]))
    .group_by(["user_id", "main_category"])
    .agg(pl.col("line_spend").sum().alias("cat_spend"))
    .sort("cat_spend", descending=True)
    .group_by("user_id")
    .agg(pl.col("main_category").first().alias("actual_dom_cat"))
)
dom_cat_map = dict(zip(actual_dom_cat_df["user_id"].to_list(), actual_dom_cat_df["actual_dom_cat"].to_list()))

knn_configs = {
    "Popularity Baseline (alpha=0, k=0)": (0, 0.0),
    "Personal Time-Decayed Repeat (alpha=1.0)": (1, 1.0),
    "Hybrid Repeat + User-kNN (k=15, alpha=0.75)": (15, 0.75),
    "Hybrid Repeat + User-kNN (k=30, alpha=0.75)": (30, 0.75),
    "Hybrid Repeat + User-kNN (k=50, alpha=0.65)": (50, 0.65),
}

print(
    f"\n--- Temporal Next Purchase K-NN Evaluation (n = {len(eval_users):,} returning users | "
    f"{len(eval_concepts):,} product_concepts) ---"
)

best_knn_name = ""
best_knn_params = (15, 0.75)
best_hr3 = -1.0

for name, (k_val, alpha_val) in knn_configs.items():
    preds_top3, _ = recommend_topk_knn(
        eval_users,
        R_eval_personal,
        R_eval_tfidf,
        R_eval_bin,
        eval_neighbor_idx,
        eval_user_to_idx,
        eval_concepts,
        eval_active_mask,
        eval_global_pop,
        k_neighbors=k_val,
        alpha=alpha_val,
        top_k=3,
    )

    hits_at_1 = [preds_top3[i][0] in actual_lists[i] for i in range(len(eval_users))]
    n_hits_at_3 = [len(set(preds_top3[i]) & actual_lists[i]) for i in range(len(eval_users))]
    hr1 = float(np.mean(hits_at_1))
    hr3 = float(np.mean([h > 0 for h in n_hits_at_3]))
    prec3 = float(np.mean([h / 3.0 for h in n_hits_at_3]))

    # Induced dominant category Hit Rate@3
    cat_hits = []
    for i, u in enumerate(eval_users):
        if u in dom_cat_map:
            pred_cats = {eval_concept_to_cat.get(c, "Other") for c in preds_top3[i]}
            cat_hits.append(dom_cat_map[u] in pred_cats)
    cat_hr3 = float(np.mean(cat_hits)) if cat_hits else 0.0

    print(
        f"{name:44s} | Concept HR@1: {hr1*100:5.1f}% | Concept HR@3: {hr3*100:5.1f}% | "
        f"Precision@3: {prec3*100:5.1f}% | Induced Cat HR@3: {cat_hr3*100:5.1f}%"
    )
    if hr3 > best_hr3 and k_val > 0:
        best_hr3 = hr3
        best_knn_name = name
        best_knn_params = (k_val, alpha_val)

print(f"Selected K-NN configuration: {best_knn_name} (Concept HR@3 = {best_hr3*100:.1f}%)")


# ==============================================================================
# FINAL SCORING: TWO SEPARATE OUTPUT TABLES (CHURN vs NEXT PURCHASE K-NN)
# ==============================================================================
Path("output").mkdir(parents=True, exist_ok=True)
seg_path = Path("output/ws5_user_segments.parquet")
segments = pl.read_parquet(seg_path).select(["user_id", "cluster"]) if seg_path.exists() else None

# --- TABLE 1: CHURN PREDICTIONS ---
X_current_churn = build_churn_features_focused(orders, max_date)
churn_probs = best_churn_model.predict_proba(X_current_churn.select(churn_feature_cols).to_numpy())[:, 1]

churn_predictions_df = (
    X_current_churn
    .select([
        "user_id",
        "recency_days",
        "orders_last_30d",
        "orders_last_60d",
        "total_orders",
        "monetary_total",
        "delay_zscore",
    ])
    .with_columns([
        pl.col("monetary_total").round(2),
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
)
if segments is not None:
    churn_predictions_df = churn_predictions_df.join(segments, on="user_id", how="left")

churn_predictions_df.write_parquet("output/ws5_churn_predictions.parquet")


# --- TABLE 2: NEXT PURCHASE PREDICTIONS (FULL HISTORY K-NN AT MAX_DATE) ---
(
    R_full_personal,
    R_full_tfidf,
    R_full_bin,
    full_neighbor_idx,
    full_user_to_idx,
    full_concepts,
    full_concept_to_cat,
    full_active_mask,
    full_global_pop,
) = build_knn_interaction_index(orders, max_date, half_life_days=30.0)

# Summary of each customer's latest order
last_order_meta = (
    orders
    .filter(~pl.col("main_category").is_in(["Inconnu", "Unknown"]))
    .group_by(["user_id", "order_id", "main_category"])
    .agg([
        pl.col("order_datetime").min().alias("order_datetime"),
        pl.col("line_spend").sum().alias("cat_spend"),
    ])
    .sort(["order_datetime", "cat_spend"], descending=[False, True])
    .group_by(["user_id", "order_id"])
    .agg([
        pl.col("order_datetime").first().alias("order_datetime"),
        pl.col("main_category").first().alias("dominant_category"),
    ])
    .sort("order_datetime")
    .group_by("user_id")
    .agg([
        pl.col("order_id").n_unique().alias("total_orders"),
        pl.col("order_datetime").last().dt.date().alias("last_order_date"),
        pl.col("dominant_category").last().alias("last_dominant_category"),
    ])
)

all_scored_users = last_order_meta["user_id"].to_list()
best_k, best_alpha = best_knn_params
final_top3_concepts, final_top3_scores = recommend_topk_knn(
    all_scored_users,
    R_full_personal,
    R_full_tfidf,
    R_full_bin,
    full_neighbor_idx,
    full_user_to_idx,
    full_concepts,
    full_active_mask,
    full_global_pop,
    k_neighbors=best_k,
    alpha=best_alpha,
    top_k=3,
)

top1_concepts = [row[0] for row in final_top3_concepts]
top1_scores = np.round(final_top3_scores[:, 0], 3)
top3_concepts_str = [" > ".join(row) for row in final_top3_concepts]
top3_cats_str = [
    " > ".join(dict.fromkeys(full_concept_to_cat.get(c, "Other") for c in row))
    for row in final_top3_concepts
]

next_purchase_predictions_df = (
    last_order_meta
    .with_columns([
        pl.Series("top1_next_concept", top1_concepts),
        pl.Series("top1_knn_score", top1_scores),
        pl.Series("top3_next_concepts", top3_concepts_str),
        pl.Series("top3_next_categories", top3_cats_str),
    ])
)
if segments is not None:
    next_purchase_predictions_df = next_purchase_predictions_df.join(segments, on="user_id", how="left")

next_purchase_predictions_df.write_parquet("output/ws5_next_purchase_predictions.parquet")


# ==============================================================================
# DISPLAY BOTH TABLES SEPARATELY
# ==============================================================================
with pl.Config(tbl_cols=-1, tbl_width_chars=180):
    print("\n=== TABLE 1: CHURN PREDICTIONS (Active users <= 60d sorted by churn risk) ===")
    print(
        churn_predictions_df
        .filter(pl.col("recency_days") <= 60)
        .sort("churn_probability", descending=True)
        .head(10)
    )

    print("\n=== TABLE 2: NEXT PURCHASE PREDICTIONS (User-kNN sorted by Top-1 affinity score) ===")
    print(
        next_purchase_predictions_df
        .sort("top1_knn_score", descending=True)
        .head(10)
    )