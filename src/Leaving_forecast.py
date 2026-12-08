from datetime import timedelta
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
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
T0 = max_date - timedelta(days=45)
print(f"Max date: {max_date} | Temporal cutoff T0: {T0}")


def build_customer_features(df_orders: pl.DataFrame, cutoff_date) -> pl.DataFrame:
    """Compute the customer-level feature vector per user_id up to cutoff_date."""
    hist = df_orders.filter(pl.col("order_datetime") <= cutoff_date)

    # RFM indicators, ordering cadence, and anti-waste habits
    base_features = (
        hist.group_by("user_id")
        .agg([
            (pl.lit(cutoff_date) - pl.col("order_datetime").max()).dt.total_days().clip(0).alias("recency_days"),
            pl.col("order_id").n_unique().alias("frequency_orders"),
            pl.col("line_spend").sum().alias("monetary_total"),
            (pl.col("order_datetime").max() - pl.col("order_datetime").min()).dt.total_days().clip(0).alias("tenure_days"),
            pl.col("discount_rate").mean().alias("avg_discount_rate"),
            pl.col("shelf_life_days").mean().alias("avg_shelf_life_days"),
            pl.col("is_dlc").mean().alias("dlc_ratio"),
            pl.col("is_bio").mean().alias("bio_ratio"),
            pl.col("pickup_point").n_unique().alias("nb_pickup_points"),
        ])
        .with_columns([
            (pl.col("monetary_total") / pl.col("frequency_orders")).alias("avg_basket"),
            pl.when(pl.col("frequency_orders") > 1)
              .then(pl.col("tenure_days") / (pl.col("frequency_orders") - 1))
              .otherwise(pl.col("recency_days"))
              .alias("avg_days_between_orders"),
        ])
        .with_columns([
            pl.when(pl.col("avg_days_between_orders") > 0)
              .then(pl.col("recency_days") / pl.col("avg_days_between_orders"))
              .otherwise(1.0)
              .alias("retard_relatif"),
        ])
    )

    # Spend share per product category (essential for Next Purchase prediction)
    cat_shares = (
        hist.group_by(["user_id", "main_category"])
        .agg(pl.col("line_spend").sum().alias("cat_spend"))
        .join(base_features.select(["user_id", "monetary_total"]), on="user_id")
        .with_columns(
            pl.when(pl.col("monetary_total") > 0)
              .then(pl.col("cat_spend") / pl.col("monetary_total"))
              .otherwise(0.0)
              .alias("cat_share")
        )
        .pivot(on="main_category", index="user_id", values="cat_share")
        .fill_null(0.0)
    )
    cat_shares = cat_shares.rename({c: f"cat_{c}" for c in cat_shares.columns if c != "user_id"})

    return (
        base_features.join(cat_shares, on="user_id", how="left")
        .fill_nan(0.0)
        .fill_null(0.0)
    )


# Build features X (before T0) and target labels y (after T0)
X_train_full = build_customer_features(orders, T0)
future_orders = orders.filter(pl.col("order_datetime") > T0)

# Target 1: Churn (1 = no order within 45 days after T0, 0 = placed at least one order)
active_after_T0 = future_orders.select("user_id").unique().with_columns(pl.lit(0).alias("target_churn"))

# Keep only customers still active around T0 (recency <= 90 days) to detect imminent churn
dataset_churn = (
    X_train_full
    .filter(pl.col("recency_days") <= 90)
    .join(active_after_T0, on="user_id", how="left")
    .with_columns(pl.col("target_churn").fill_null(1))
)

# Target 2: Next Purchase (dominant category of the first basket ordered after T0)
first_next_order = (
    future_orders.sort("order_datetime")
    .group_by("user_id")
    .agg(pl.col("order_id").first().alias("next_order_id"))
)

target_next = (
    future_orders
    .join(first_next_order, left_on=["user_id", "order_id"], right_on=["user_id", "next_order_id"])
    .filter(pl.col("main_category") != "Inconnu")
    .group_by(["user_id", "main_category"])
    .agg(pl.col("line_spend").sum().alias("cat_spend"))
    .sort("cat_spend", descending=True)
    .group_by("user_id")
    .agg(pl.col("main_category").first().alias("target_next_category"))
)

# Filter out rare categories (< 15 occurrences) to allow stratified cross-validation
valid_cats = (
    target_next.group_by("target_next_category")
    .len()
    .filter(pl.col("len") >= 15)
    .select("target_next_category")
)
dataset_next = (
    X_train_full
    .join(target_next, on="user_id", how="inner")
    .join(valid_cats, on="target_next_category", how="inner")
)

feature_cols = [c for c in X_train_full.columns if c != "user_id"]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ==============================================================================
# MODEL A: CHURN PREDICTION (Decision Tree vs Random Forest)
# ==============================================================================
X_c = dataset_churn.select(feature_cols).to_numpy()
y_c = dataset_churn["target_churn"].to_numpy()

dt_churn = DecisionTreeClassifier(max_depth=4, criterion="entropy", class_weight="balanced", random_state=42)
rf_churn = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42)

print(f"\n--- Churn Evaluation (n = {len(y_c)} | Churn rate = {y_c.mean()*100:.1f}%) ---")
for name, model in [("Decision Tree", dt_churn), ("Random Forest", rf_churn)]:
    cv = cross_validate(model, X_c, y_c, cv=skf, scoring=["precision", "recall", "f1", "roc_auc"])
    print(
        f"{name:30s} | Precision: {cv['test_precision'].mean():.3f} | "
        f"Recall: {cv['test_recall'].mean():.3f} | F1: {cv['test_f1'].mean():.3f} | "
        f"ROC-AUC: {cv['test_roc_auc'].mean():.3f}"
    )

rf_churn.fit(X_c, y_c)
importances = sorted(zip(feature_cols, rf_churn.feature_importances_), key=lambda x: x[1], reverse=True)[:5]
print("Top 5 Churn predictive features:", [(k, round(v, 3)) for k, v in importances])

# ==============================================================================
# MODEL B: NEXT PURCHASE PREDICTION (Naive Bayes vs Random Forest)
# ==============================================================================
X_n = dataset_next.select(feature_cols).to_numpy()
y_n = dataset_next["target_next_category"].to_numpy()

nb_next = GaussianNB()
rf_next = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42)

print(f"\n--- Next Purchase Evaluation (n = {len(y_n)} | {len(np.unique(y_n))} categories) ---")
for name, model in [("Naive Bayes (Baseline)", nb_next), ("Multi-class Random Forest", rf_next)]:
    cv = cross_validate(model, X_n, y_n, cv=skf, scoring=["f1_macro", "f1_weighted"])
    print(f"{name:30s} | F1-macro: {cv['test_f1_macro'].mean():.3f} | F1-weighted: {cv['test_f1_weighted'].mean():.3f}")

# Measure Top-3 accuracy on a stratified split (in-app recommendation metric)
X_tr, X_te, y_tr, y_te = train_test_split(X_n, y_n, test_size=0.25, stratify=y_n, random_state=42)
rf_next.fit(X_tr, y_tr)
probas_te = rf_next.predict_proba(X_te)

top1_preds = rf_next.classes_[np.argmax(probas_te, axis=1)]
top1_acc = np.mean(top1_preds == y_te)
print(f"Top 1 Accuracy (next basket contains the predicted category with the highest probability): {top1_acc*100:.1f}%")

top3_preds = rf_next.classes_[np.argsort(probas_te, axis=1)[:, -3:]]
top3_acc = np.mean([y_te[i] in top3_preds[i] for i in range(len(y_te))])
print(f"Top 3 Accuracy (next basket contains one of the top 3 predicted categories): {top3_acc*100:.1f}%")

# Retrain on the full dataset for final inference
rf_next.fit(X_n, y_n)

# ==============================================================================
# FINAL SCORING ON THE CURRENT CUSTOMER BASE (at max_date)
# ==============================================================================
X_current = build_customer_features(orders, max_date)
# Align columns strictly with the training feature set
for col in feature_cols:
    if col not in X_current.columns:
        X_current = X_current.with_columns(pl.lit(0.0).alias(col))

X_curr_np = X_current.select(feature_cols).to_numpy()
churn_probs = rf_churn.predict_proba(X_curr_np)[:, 1]
next_probs = rf_next.predict_proba(X_curr_np)
top3_idx = np.argsort(next_probs, axis=1)[:, -3:][:, ::-1]  # Ranked from 1st to 3rd most likely
top3_labels = [" > ".join(rf_next.classes_[row]) for row in top3_idx]

predictions_df = X_current.select(["user_id", "recency_days", "frequency_orders", "monetary_total"]).with_columns([
    pl.Series("churn_probability", np.round(churn_probs, 3)),
    pl.Series("top3_next_categories", top3_labels),
])

# Join K-Means segments computed earlier if the file exists
seg_path = Path("output/ws5_user_segments.parquet")
if seg_path.exists():
    segments = pl.read_parquet(seg_path).select(["user_id", "cluster"])
    predictions_df = predictions_df.join(segments, on="user_id", how="left")

predictions_df.write_parquet("output/ws5_predictions.parquet")
print("\n--- Preview of active customers with highest churn risk ---")
print(
    predictions_df
    .filter(pl.col("recency_days") <= 60)
    .sort("churn_probability", descending=True)
    .head(10)
)