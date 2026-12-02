"""WS6 - Products bought together (association rules)."""

from pathlib import Path

import dagster as dg
import pandas as pd
import polars as pl
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

# --- Settings: adapt to the real column names -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW = PROJECT_ROOT / "data" / "raw"
ORDERS_FILE = RAW / "customer_orders_2024-01_2026-08.parquet"
PRODUCTS_FILE = RAW / "product_reference.parquet"

BASKET_ID = "order_id"      # TODO: column identifying one basket
PRODUCT_ID = "ean_code"
LEVEL = "product_concept"   # taxonomy level used for the baskets
MIN_SUPPORT = 0.01
MIN_CONFIDENCE = 0.1

GROUP = "ws6"

OUTPUT = PROJECT_ROOT / "data" / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)


# --- Temporary inputs (replace with Plazma's clean assets later) ----------
@dg.asset(group_name=GROUP)
def ws6_order_lines() -> pl.DataFrame:
    """Order lines joined with the taxonomy. Minimal cleaning for WS6."""
    orders = pl.read_parquet(ORDERS_FILE)
    products = pl.read_parquet(PRODUCTS_FILE)
    return (
        orders.with_columns(pl.col(PRODUCT_ID).cast(pl.Utf8)).unique().join(products, on=PRODUCT_ID, how="left")
    )


# --- WS6 pipeline ---------------------------------------------------------
@dg.asset(group_name=GROUP)
def ws6_baskets(ws6_order_lines: pl.DataFrame) -> pl.DataFrame:
    """One row per basket: the list of distinct items at LEVEL (2+ items only)."""
    return (
        ws6_order_lines.drop_nulls(LEVEL).group_by(BASKET_ID).agg(pl.col(LEVEL).unique().alias("items")).filter(pl.col("items").list.len() >= 2)
    )


#@dg.asset(group_name=GROUP)
#def ws6_frequent_itemsets(ws6_baskets: pl.DataFrame) -> pd.DataFrame:
#    """Frequent itemsets with FP-Growth."""
#    encoder = TransactionEncoder()
#    matrix = encoder.fit(ws6_baskets["items"].to_list()).transform(
#        ws6_baskets["items"].to_list(), sparse=True
#    )
#    onehot = pd.DataFrame.sparse.from_spmatrix(matrix, columns=encoder.columns_)
#    return fpgrowth(onehot, min_support=MIN_SUPPORT, use_colnames=True)
# Ctrl+C to stop the running dg dev, then:

@dg.asset(group_name=GROUP)
def ws6_frequent_itemsets(
    context: dg.AssetExecutionContext, ws6_baskets: pl.DataFrame
) -> pd.DataFrame:
    """Frequent itemsets with FP-Growth."""
    encoder = TransactionEncoder()
    matrix = encoder.fit(ws6_baskets["items"].to_list()).transform(
        ws6_baskets["items"].to_list(), sparse=True
    )
    onehot = pd.DataFrame.sparse.from_spmatrix(matrix, columns=encoder.columns_)
    itemsets = fpgrowth(onehot, min_support=MIN_SUPPORT, use_colnames=True)

    sizes = itemsets["itemsets"].map(len).value_counts().sort_index()
    context.add_output_metadata(
        {f"n_itemsets_size_{k}": int(v) for k, v in sizes.items()}
    )
    return itemsets

#@dg.asset(group_name=GROUP)
#def ws6_rules(ws6_frequent_itemsets: pd.DataFrame) -> pd.DataFrame:
#    """Association rules, sorted by lift."""
#    rules = association_rules(
#        ws6_frequent_itemsets, metric="confidence", min_threshold=MIN_CONFIDENCE
#    )
#    return rules[rules["lift"] > 1].sort_values("lift", ascending=False)

@dg.asset(group_name=GROUP)
def ws6_rules(
    context: dg.AssetExecutionContext, ws6_frequent_itemsets: pd.DataFrame
) -> pd.DataFrame:
    """Association rules, sorted by lift."""
    rules = association_rules(
        ws6_frequent_itemsets, metric="confidence", min_threshold=MIN_CONFIDENCE
    )
    rules = rules[rules["lift"] > 1].sort_values("lift", ascending=False)
    # frozensets -> readable text, so the rules can be saved and displayed
    rules["antecedents"] = rules["antecedents"].map(lambda s: ", ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].map(lambda s: ", ".join(sorted(s)))

    preview = rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(20)
    context.add_output_metadata(
        {
            "n_rules": len(rules),
            "top_rules": dg.MetadataValue.md(preview.round(3).to_markdown(index=False)),
        }
    )
    rules.to_parquet(OUTPUT / "ws6_rules.parquet")
    return rules