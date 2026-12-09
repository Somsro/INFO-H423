"""WS6 - Products bought together (association rules)."""


from datetime import date
from pathlib import Path
from src.config import FILES, OUTPUT_DIR

import dagster as dg
import pandas as pd
import polars as pl
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

# --- Paths ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[4]
ORDERS_CLEAN = FILES["orders"]
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT = OUTPUT_DIR / "ws6"
OUTPUT.mkdir(parents=True, exist_ok=True)

# --- Settings (tuned) -------------------------------------------------
BASKET_ID = "order_id"
LEVEL = "product_concept"     # "mining_item_id" / "product_concept" / "main_category"
EXCLUDE_AMBIGUOUS = False     # True = sensitivity run without ambiguous codes

MIN_SUPPORT = 0.00025      # fraction of baskets
MIN_CONFIDENCE = 0.05
MIN_LIFT = 1.5
MIN_BASKETS = 30             # minimum number of baskets supporting a rule
MAX_LEN = 2                   # largest itemset size

SPLIT_DATE = date(2026, 3, 1)  # train = before, test = from this date on

GROUP = "ws6"


# --- Helpers ---------------------------------------------------------------
def _onehot(item_lists: list[list[str]]) -> pd.DataFrame:
    encoder = TransactionEncoder()
    matrix = encoder.fit(item_lists).transform(item_lists, sparse=True)
    return pd.DataFrame.sparse.from_spmatrix(matrix, columns=encoder.columns_)


def _mine_rules(item_lists: list[list[str]]) -> pd.DataFrame:
    """FP-Growth + association rules, filtered by the settings above."""
    n = len(item_lists)
    itemsets = fpgrowth(
        _onehot(item_lists), min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN
    )
    if itemsets.empty:
        return pd.DataFrame()
    rules = association_rules(itemsets, metric="confidence", min_threshold=MIN_CONFIDENCE)
    rules["n_baskets"] = (rules["support"] * n).round().astype(int)
    rules = rules[(rules["lift"] >= MIN_LIFT) & (rules["n_baskets"] >= MIN_BASKETS)]
    return rules.sort_values("lift", ascending=False).reset_index(drop=True)


def _readable(s: frozenset) -> str:
    return ", ".join(sorted(s))


def _evaluate_on(rules: pd.DataFrame, item_lists: list[list[str]]) -> pd.DataFrame:
    """Recompute support, confidence and lift of each rule on other baskets."""
    index: dict[str, set[int]] = {}
    for i, items in enumerate(item_lists):
        for item in items:
            index.setdefault(item, set()).add(i)
    n = len(item_lists)

    def baskets_with(itemset: frozenset) -> set[int]:
        sets = [index.get(item, set()) for item in itemset]
        return set.intersection(*sets) if sets else set()

    out = []
    for a, c in zip(rules["antecedents"], rules["consequents"]):
        n_a = len(baskets_with(a))
        n_c = len(baskets_with(c))
        n_ac = len(baskets_with(a | c))
        conf = n_ac / n_a if n_a else 0.0
        lift = conf / (n_c / n) if n_c else 0.0
        out.append({"test_baskets": n_ac, "test_confidence": conf, "test_lift": lift})
    return pd.DataFrame(out)


# --- Assets ----------------------------------------------------------------
@dg.asset(group_name=GROUP)
def ws6_order_lines(context: dg.AssetExecutionContext) -> pl.DataFrame:
    """Clean order lines from the cleaning pipeline, filtered for basket analysis."""
    df = pl.read_parquet(ORDERS_CLEAN)
    n_raw = df.height
    df = df.filter(~pl.col("dq_bad_quantity"))
    if EXCLUDE_AMBIGUOUS:
        df = df.filter(~pl.col("is_reused_code_ambiguous"))
    context.add_output_metadata(
        {
            "rows_in": n_raw,
            "rows_out": df.height,
            "rows_unmatched_ean": int(df["dq_unmatched_ean"].sum()),
        }
    )
    return df.select(
        BASKET_ID, "order_date", "mining_item_id",
        "product_concept", "main_category", "product_name",
    )


@dg.asset(group_name=GROUP)
def ws6_order_lines(context: dg.AssetExecutionContext) -> pl.DataFrame:
    """Clean order lines from the cleaning pipeline, filtered for basket analysis."""
    df = pl.read_parquet(ORDERS_CLEAN)
    n_raw = df.height
    df = df.filter(~pl.col("dq_bad_quantity"))
    if EXCLUDE_AMBIGUOUS:
        df = df.filter(~pl.col("is_reused_code_ambiguous"))
    n_unmatched = int(df["dq_unmatched_ean"].sum())

    df = df.select(
        BASKET_ID, "order_date", "mining_item_id",
        "product_concept", "main_category", "product_name",
    )
    n_before = df.height
    df = df.unique()

    context.add_output_metadata(
        {
            "rows_in": n_raw,
            "rows_unmatched_ean": n_unmatched,
            "rows_same_item_several_batches": n_before - df.height,
            "rows_out": df.height,
        }
    )
    return df


@dg.asset(group_name=GROUP)
def ws6_baskets(
    context: dg.AssetExecutionContext, ws6_order_lines: pl.DataFrame
) -> pl.DataFrame:
    """One row per basket: its date and distinct items at LEVEL (2+ items only)."""
    baskets = (
        ws6_order_lines.drop_nulls(LEVEL)
        .group_by(BASKET_ID)
        .agg(
            pl.col("order_date").min().alias("order_date"),
            pl.col(LEVEL).unique().alias("items"),
        )
        .filter(pl.col("items").list.len() >= 2)
    )
    context.add_output_metadata(
        {
            "level": LEVEL,
            "n_baskets": baskets.height,
            "n_train": int((baskets["order_date"] < SPLIT_DATE).sum()),
            "n_test": int((baskets["order_date"] >= SPLIT_DATE).sum()),
        }
    )
    return baskets


@dg.asset(group_name=GROUP)
def ws6_validation(
    context: dg.AssetExecutionContext, ws6_baskets: pl.DataFrame
) -> pd.DataFrame:
    """Mine rules on the train period, check if they still hold on the test period."""
    train = ws6_baskets.filter(pl.col("order_date") < SPLIT_DATE)["items"].to_list()
    test = ws6_baskets.filter(pl.col("order_date") >= SPLIT_DATE)["items"].to_list()

    rules = _mine_rules(train)
    if rules.empty:
        context.add_output_metadata({"n_rules_train": 0})
        return rules

    result = pd.concat([rules, _evaluate_on(rules, test)], axis=1)
    result["holds_on_test"] = result["test_lift"] > 1
    result["antecedents"] = result["antecedents"].map(_readable)
    result["consequents"] = result["consequents"].map(_readable)

    context.add_output_metadata(
        {
            "settings": f"level={LEVEL} minsup={MIN_SUPPORT} minconf={MIN_CONFIDENCE} "
            f"minlift={MIN_LIFT} minbaskets={MIN_BASKETS}",
            "n_rules_train": len(result),
            "n_hold_on_test": int(result["holds_on_test"].sum()),
            "pct_hold_on_test": round(float(result["holds_on_test"].mean()) * 100, 1),
            "pct_strong_on_test": round(float((result["test_lift"] >= MIN_LIFT).mean()) * 100, 1),
            "median_train_lift": round(float(result["lift"].median()), 2),
            "median_test_lift": round(float(result["test_lift"].median()), 2),
        }
    )
    result.to_parquet(OUTPUT / "ws6_validation.parquet")
    return result


@dg.asset(group_name=GROUP)
def ws6_rules(context: dg.AssetExecutionContext, ws6_baskets: pl.DataFrame) -> pd.DataFrame:
    """Final rules, mined on all baskets."""
    rules = _mine_rules(ws6_baskets["items"].to_list())
    if rules.empty:
        context.add_output_metadata({"n_rules": 0})
        return rules

    rules["rule_size"] = rules["antecedents"].map(len) + rules["consequents"].map(len)
    rules["antecedents"] = rules["antecedents"].map(_readable)
    rules["consequents"] = rules["consequents"].map(_readable)

    preview = rules[
        ["antecedents", "consequents", "support", "confidence", "lift", "n_baskets"]
    ].head(20)
    context.add_output_metadata(
        {
            "n_rules": len(rules),
            **{
                f"n_rules_size_{k}": int(v)
                for k, v in rules["rule_size"].value_counts().sort_index().items()
            },
            "top_rules": dg.MetadataValue.md(preview.round(3).to_markdown(index=False)),
        }
    )
    rules.to_parquet(OUTPUT / "ws6_rules.parquet")
    return rules


@dg.asset(group_name=GROUP)
def ws6_companions(
    context: dg.AssetExecutionContext,
    ws6_rules: pd.DataFrame,
    ws6_validation: pd.DataFrame,
) -> pd.DataFrame:
    """Lookup table: for each item, its best companions (the dashboard feature)."""
    if ws6_rules.empty:
        return pd.DataFrame()

    pairs = ws6_rules[ws6_rules["rule_size"] == 2]
    table = pd.DataFrame(
        {
            "item": pairs["antecedents"],
            "companion": pairs["consequents"],
            "pct_also_buy": (pairs["confidence"] * 100).round(1),
            "lift": pairs["lift"].round(2),
            "n_baskets": pairs["n_baskets"],
        }
    )
    if not ws6_validation.empty:
        stable = ws6_validation[["antecedents", "consequents", "holds_on_test"]].rename(
            columns={"antecedents": "item", "consequents": "companion"}
        )
        table = table.merge(stable, on=["item", "companion"], how="left")

    table = table.sort_values(["item", "pct_also_buy"], ascending=[True, False])
    example_item = table["item"].value_counts().index[0]
    context.add_output_metadata(
        {
            "n_items_with_companions": table["item"].nunique(),
            "example": dg.MetadataValue.md(
                table[table["item"] == example_item].head(10).to_markdown(index=False)
            ),
        }
    )
    table.to_parquet(OUTPUT / "ws6_companions.parquet")
    return table