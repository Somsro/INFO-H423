from datetime import timedelta
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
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
# MODEL B: SEQUENTIAL NEXT PURCHASE PREDICTION (Long-term + Short-term Memory)
# ==============================================================================
# 1. Identify dominant category of each basket (order_id)
basket_dominant = (
    orders.filter(~pl.col("main_category").is_in(["Inconnu", "Unknown"]))
    .group_by(["user_id", "order_id", "main_category"])
    .agg(pl.col("line_spend").sum().alias("cat_spend"))
    .sort("cat_spend", descending=True)
    .group_by(["user_id", "order_id"])
    .agg(pl.col("main_category").first().alias("dominant_category"))
)

# 2. Pivot spend per category at basket level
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

# 3. Aggregate basket metrics + cumulative & short-term (last 3 baskets) user state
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
        # Short-term spend over the last 3 orders per category
        *[
            (
                pl.col(c)
                + pl.col(c).shift(1).over("user_id").fill_null(0.0)
                + pl.col(c).shift(2).over("user_id").fill_null(0.0)
            ).alias(f"recent3_{c}")
            for c in cat_feature_cols
        ],
        # All-time cumulative spend per category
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

# 4. Shift dominant_category by -1 per user to get target_next_category (order t+1)
baskets_encoded = baskets.with_columns([
    pl.col("dominant_category").alias("last_dominant_category"),
    pl.col("dominant_category").shift(-1).over("user_id").alias("target_next_category"),
]).to_dummies(columns=["dominant_category"])

next_feature_cols = [
    c for c in baskets_encoded.columns
    if c not in ["user_id", "order_id", "order_datetime", "last_dominant_category", "target_next_category"]
]

# Filter out cold-start orders (keep mature transitions from the 3rd order onward)
transitions_mature = baskets_encoded.filter(
    pl.col("target_next_category").is_not_null() & (pl.col("cum_orders") >= 3)
)

# Group rare target categories (< 250 transitions) into "Other"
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

# Temporal evaluation split: train up to T0_next, evaluate on the last 45 days
T0_next = max_date - timedelta(days=45)
train_next = dataset_next.filter(pl.col("order_datetime") <= T0_next)
test_next = dataset_next.filter(pl.col("order_datetime") > T0_next)

X_tr = train_next.select(next_feature_cols).to_numpy()
y_tr = train_next["target_next_category"].to_numpy()
X_te = test_next.select(next_feature_cols).to_numpy()
y_te = test_next["target_next_category"].to_numpy()

next_models = {
    "Naive Bayes (Baseline)": GaussianNB(),
    "Sequential Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=42
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_depth=8, learning_rate=0.05, min_samples_leaf=20, random_state=42
    ),
}

print(
    f"\n--- Temporal Sequential Next Purchase Evaluation (Train = {len(y_tr):,} | Test = {len(y_te):,} | "
    f"{len(np.unique(y_tr))} classes) ---"
)
print("Classes:", list(np.unique(y_tr)))

best_next_name = ""
best_top3 = -1.0
for name, model in next_models.items():
    model.fit(X_tr, y_tr)
    probas_te = model.predict_proba(X_te)

    top1_preds = model.classes_[np.argmax(probas_te, axis=1)]
    top1_acc = float(np.mean(top1_preds == y_te))

    top3_preds = model.classes_[np.argsort(probas_te, axis=1)[:, -3:]]
    top3_acc = float(np.mean([y_te[i] in top3_preds[i] for i in range(len(y_te))]))

    print(f"{name:26s} | Top-1 Acc: {top1_acc*100:.1f}% | Top-3 Acc: {top3_acc*100:.1f}%")
    if top3_acc > best_top3:
        best_top3 = top3_acc
        best_next_name = name

best_next_model = next_models[best_next_name]
print(f"Selected Next Purchase model: {best_next_name} (Top-3 Acc = {best_top3*100:.1f}%)")


# ==============================================================================
# HYBRID PRODUCT_CONCEPT EVALUATION ON FUTURE BASKETS (> T0_next) FOR KNN COMPARISON
# ==============================================================================
# Fit selected model strictly on historical transitions <= T0_next (zero leakage)
best_next_model.fit(X_tr, y_tr)

hist_orders_eval = orders.filter(pl.col("order_datetime") <= T0_next)
future_orders_eval = orders.filter(pl.col("order_datetime") > T0_next)

# 1. Take each user's last known basket up to T0_next and predict top-3 categories
eval_baskets = (
    baskets_encoded
    .filter(pl.col("order_datetime") <= T0_next)
    .sort(["user_id", "order_datetime", "order_id"])
    .group_by("user_id")
    .last()
)

eval_probs = best_next_model.predict_proba(eval_baskets.select(next_feature_cols).to_numpy())
eval_top3_idx = np.argsort(eval_probs, axis=1)[:, -3:][:, ::-1]

eval_user_top_cats = (
    eval_baskets.select(["user_id"])
    .with_columns(pl.Series("pred_cats", [list(best_next_model.classes_[row]) for row in eval_top3_idx]))
    .explode("pred_cats")
)

# 2. Extract customer's top-3 favorite product_concepts within predicted categories (<= T0_next)
pred_concepts_eval = (
    hist_orders_eval
    .filter((~pl.col("product_concept").is_in(["Inconnu", "Unknown"])) & pl.col("product_concept").is_not_null())
    .group_by(["user_id", "main_category", "product_concept"])
    .agg(pl.col("line_spend").sum().alias("concept_spend"))
    .join(eval_user_top_cats, left_on=["user_id", "main_category"], right_on=["user_id", "pred_cats"], how="inner")
    .sort("concept_spend", descending=True)
    .group_by("user_id")
    .agg(
        pl.col("product_concept")
        .unique(maintain_order=True)
        .head(3)
        .implode()
        .alias("pred_concepts_list")
    )
)

# 3. Extract actual product_concepts bought in the user's first basket after T0_next
first_future_basket = (
    future_orders_eval
    .sort("order_datetime")
    .group_by("user_id")
    .agg(pl.col("order_id").first().alias("next_order_id"))
)

actual_concepts_eval = (
    future_orders_eval
    .join(first_future_basket, left_on=["user_id", "order_id"], right_on=["user_id", "next_order_id"], how="inner")
    .filter((~pl.col("product_concept").is_in(["Inconnu", "Unknown"])) & pl.col("product_concept").is_not_null())
    .group_by("user_id")
    .agg(pl.col("product_concept").unique().implode().alias("actual_concepts_list"))
)

# 4. Compare predicted top-3 concepts vs actual concepts bought in next basket
#    Left join on all returning users known at T0_next (empty list if user had no history in predicted categories)
concept_eval_df = (
    actual_concepts_eval
    .join(eval_baskets.select(["user_id"]), on="user_id", how="inner")
    .join(pred_concepts_eval, on="user_id", how="left")
    .with_columns(
        pl.col("pred_concepts_list").fill_null(pl.lit([], dtype=pl.List(pl.String)))
    )
    .with_columns([
        pl.col("pred_concepts_list")
          .list.set_intersection(pl.col("actual_concepts_list"))
          .list.len()
          .alias("n_hits"),
        pl.when(pl.col("pred_concepts_list").list.len() > 0)
          .then(pl.col("pred_concepts_list").list.first().is_in(pl.col("actual_concepts_list")))
          .otherwise(False)
          .alias("hit_at_1"),
    ])
)

hybrid_hr1 = float(concept_eval_df["hit_at_1"].mean())
hybrid_hr3 = float((concept_eval_df["n_hits"] > 0).mean())
hybrid_prec3 = float((concept_eval_df["n_hits"] / 3.0).mean())
covered_users = int(concept_eval_df.filter(pl.col("pred_concepts_list").list.len() > 0).height)

print(
    f"\n--- Hybrid Product Concept Evaluation on Future Baskets (n = {concept_eval_df.height:,} returning users | "
    f"covered = {covered_users:,}) ---"
)
print(
    f"{best_next_name + ' + Top Personal Concepts':44s} | "
    f"Concept HR@1: {hybrid_hr1*100:5.1f}% | Concept HR@3: {hybrid_hr3*100:5.1f}% | "
    f"Precision@3: {hybrid_prec3*100:5.1f}%"
)


# Retrain selected Next Purchase model on all mature transitions for final inference
best_next_model.fit(
    dataset_next.select(next_feature_cols).to_numpy(),
    dataset_next["target_next_category"].to_numpy(),
)


# ==============================================================================
# FINAL SCORING: TWO SEPARATE OUTPUT TABLES (CHURN vs NEXT PURCHASE)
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


# --- TABLE 2: NEXT PURCHASE PREDICTIONS ---
latest_baskets = baskets_encoded.filter(pl.col("target_next_category").is_null())
X_curr_next_np = latest_baskets.select(next_feature_cols).to_numpy()
next_probs = best_next_model.predict_proba(X_curr_next_np)

top1_idx = np.argmax(next_probs, axis=1)
top1_cats = best_next_model.classes_[top1_idx]
top1_probs = np.max(next_probs, axis=1)

top3_idx = np.argsort(next_probs, axis=1)[:, -3:][:, ::-1]
top3_labels = [" > ".join(best_next_model.classes_[row]) for row in top3_idx]

# Hybrid step: map predicted top-3 categories to each customer's favorite product_concept
user_top_cats = (
    latest_baskets.select(["user_id"])
    .with_columns(pl.Series("pred_cats", [list(best_next_model.classes_[row]) for row in top3_idx]))
    .explode("pred_cats")
)

fav_concepts = (
    orders
    .filter((~pl.col("product_concept").is_in(["Inconnu", "Unknown"])) & pl.col("product_concept").is_not_null())
    .group_by(["user_id", "main_category", "product_concept"])
    .agg(pl.col("line_spend").sum().alias("concept_spend"))
    .join(user_top_cats, left_on=["user_id", "main_category"], right_on=["user_id", "pred_cats"], how="inner")
    .sort("concept_spend", descending=True)
    .group_by("user_id")
    .agg(
        pl.col("product_concept")
        .unique(maintain_order=True)
        .head(3)
        .implode()
        .list.join(" > ")
        .alias("top3_next_concepts")
    )
)

next_purchase_predictions_df = (
    latest_baskets
    .select([
        "user_id",
        pl.col("cum_orders").alias("total_orders"),
        pl.col("order_datetime").dt.date().alias("last_order_date"),
        "last_dominant_category",
    ])
    .with_columns([
        pl.Series("top1_next_category", top1_cats),
        pl.Series("top1_probability", np.round(top1_probs, 3)),
        pl.Series("top3_next_categories", top3_labels),
    ])
    .join(fav_concepts, on="user_id", how="left")
    .with_columns(pl.col("top3_next_concepts").fill_null("N/A"))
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

    print("\n=== TABLE 2: NEXT PURCHASE PREDICTIONS (Sorted by Top-1 confidence) ===")
    print(
        next_purchase_predictions_df
        .sort("top1_probability", descending=True)
        .head(10)
    )