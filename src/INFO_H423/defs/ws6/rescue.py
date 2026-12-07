"""WS6 - Rescue pairings: pair products close to expiry with in-stock complements."""

import re
import unicodedata
from datetime import timedelta

import dagster as dg
import pandas as pd
import polars as pl

from .assets import GROUP, OUTPUT, PROJECT_ROOT

SNAPSHOTS_CLEAN = PROJECT_ROOT / "output" / "product_snapshots_final.parquet"

# --- Settings ---------------------------------------------------------------
RESCUE_LAST_DAYS = 30      # build pairings for the last N snapshot days (dashboard date picker)
HORIZON_DAYS = 1           # "at risk" = 0..HORIZON_DAYS days of sale left
DDM_GRACE_DAYS = 90        # DDM products may be sold up to 90 days after the date
TOP_N = 3                  # companions suggested per at-risk product
MIN_RESCUE_LIFT = 2.0      # only clearly linked companions (avoids generic popular items)

_STOPWORDS = {"aux", "les", "des", "une", "pour", "avec", "sans", "bio"}


# --- Helpers ----------------------------------------------------------------
def _head_word(name: str) -> str:
    """First meaningful word of a concept name, lowercased, no accents, no plural."""
    folded = unicodedata.normalize("NFKD", name)
    folded = "".join(c for c in folded if not unicodedata.combining(c)).lower()
    words = [w for w in re.split(r"[^a-z]+", folded) if len(w) >= 3 and w not in _STOPWORDS]
    if not words:
        return folded
    return re.sub(r"[sx]$", "", words[0])


# --- Assets -----------------------------------------------------------------
@dg.asset(group_name=GROUP)
def ws6_companions_tagged(
    context: dg.AssetExecutionContext, ws6_companions: pd.DataFrame
) -> pd.DataFrame:
    """Tag each pair as 'variant' (same head word, e.g. pop-corn / pop-corn sucré)
    or 'complement' (different products bought together)."""
    table = ws6_companions.copy()
    same_head = table["item"].map(_head_word) == table["companion"].map(_head_word)
    table["pair_type"] = same_head.map({True: "variant", False: "complement"})

    counts = table["pair_type"].value_counts()
    examples = table[table["pair_type"] == "variant"].head(15)
    context.add_output_metadata(
        {
            "n_complement": int(counts.get("complement", 0)),
            "n_variant": int(counts.get("variant", 0)),
            "variant_examples": dg.MetadataValue.md(
                examples[["item", "companion", "lift"]].to_markdown(index=False)
            ),
        }
    )
    table.to_parquet(OUTPUT / "ws6_companions_tagged.parquet")
    return table


@dg.asset(group_name=GROUP)
def ws6_daily_stock(context: dg.AssetExecutionContext) -> pl.DataFrame:
    """Stock on sale per product and day (last RESCUE_LAST_DAYS days), with days of sale left."""
    snaps = pl.scan_parquet(SNAPSHOTS_CLEAN)
    last_day = snaps.select(pl.col("snapshot_date").max()).collect().item()
    first_day = last_day - timedelta(days=RESCUE_LAST_DAYS - 1)

    stock = (
        snaps.filter(
            pl.col("snapshot_date").is_between(first_day, last_day)
            & (pl.col("quantity_put_on_sale_start_of_day") > 0)
            & pl.col("product_concept").is_not_null()
        )
        .with_columns(
            pl.when(pl.col("date_type") == "DDM")
            .then(pl.col("expiry_date") + pl.duration(days=DDM_GRACE_DAYS))
            .otherwise(pl.col("expiry_date"))
            .alias("last_sale_date")
        )
        .with_columns(
            (pl.col("last_sale_date") - pl.col("snapshot_date")).dt.total_days().alias("days_left")
        )
        .group_by("snapshot_date", "product_name", "product_concept")
        .agg(
            pl.col("quantity_put_on_sale_start_of_day").sum().alias("stock"),
            pl.col("days_left").min().alias("days_left"),
            pl.col("date_type").first().alias("date_type"),
            pl.col("shop_branch").n_unique().alias("n_branches"),
        )
        .collect()
    )
    context.add_output_metadata(
        {"first_day": str(first_day), "last_day": str(last_day), "rows": stock.height}
    )
    return stock


@dg.asset(group_name=GROUP)
def ws6_rescue_pairings(
    context: dg.AssetExecutionContext,
    ws6_daily_stock: pl.DataFrame,
    ws6_companions_tagged: pd.DataFrame,
) -> pl.DataFrame:
    """For each day: products close to expiry, with their best complements in stock that day."""
    at_risk = ws6_daily_stock.filter(pl.col("days_left").is_between(0, HORIZON_DAYS))

    concept_stock = ws6_daily_stock.group_by("snapshot_date", "product_concept").agg(
        pl.col("stock").sum().alias("companion_stock")
    )

    complements = pl.from_pandas(
        ws6_companions_tagged[ws6_companions_tagged["pair_type"] == "complement"][
            ["item", "companion", "pct_also_buy", "lift", "n_baskets"]
        ]
    )

    pairings = (
        at_risk.join(complements, left_on="product_concept", right_on="item", how="inner")
        .join(
            concept_stock,
            left_on=["snapshot_date", "companion"],
            right_on=["snapshot_date", "product_concept"],
            how="inner",  # companion must be in stock that day
        )
        .filter(pl.col("lift") >= MIN_RESCUE_LIFT)
        .sort(["snapshot_date", "product_name", "lift"], descending=[False, False, True])
        .group_by("snapshot_date", "product_name", maintain_order=True)
        .head(TOP_N)
        .select(
            "snapshot_date", "product_name", "product_concept", "date_type", "days_left",
            "stock", "n_branches", "companion", "pct_also_buy", "lift", "n_baskets",
            "companion_stock",
        )
    )

    # Business metrics on the last day
    last_day = ws6_daily_stock["snapshot_date"].max()
    risk_last = at_risk.filter(pl.col("snapshot_date") == last_day)
    paired_last = pairings.filter(pl.col("snapshot_date") == last_day)
    paired_names = paired_last["product_name"].unique().to_list()
    risk_stock = float(risk_last["stock"].sum())
    paired_stock = float(
        risk_last.filter(pl.col("product_name").is_in(paired_names))["stock"].sum()
    )

    context.add_output_metadata(
        {
            "last_day": str(last_day),
            "at_risk_products_last_day": risk_last.height,
            "at_risk_products_with_pairing": len(paired_names),
            "pct_at_risk_stock_with_pairing": round(paired_stock / risk_stock * 100, 1)
            if risk_stock
            else 0.0,
            "example_last_day": dg.MetadataValue.md(
                paired_last.head(15)
                .with_columns(pl.col("product_name").str.replace_all(r"\|", "/"))
                .to_pandas()
                .to_markdown(index=False)
            ),
        }
    )
    pairings.write_parquet(OUTPUT / "ws6_rescue_pairings.parquet")
    return pairings