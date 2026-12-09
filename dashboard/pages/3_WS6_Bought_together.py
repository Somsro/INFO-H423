"""WS6 - Products bought together."""

import pandas as pd
import streamlit as st

from common import FILES, keep_existing, load

st.set_page_config(page_title="WS6 - Bought together", layout="wide")
st.title("WS6 - Products bought together")
st.write(
    "Which products are bought together, so they can be shown side by side, "
    "and how to use this to sell products before they expire."
)

tab_lookup, tab_rescue, tab_rules = st.tabs(
    ["Bought together", "Rescue pairings", "All rules"]
)

# --- Tab 1: lookup -----------------------------------------------------------
with tab_lookup:
    st.subheader("What goes with this product?")
    companions = load(FILES["WS6 - companions"])
    if companions is not None and not companions.empty:
        items = sorted(companions["item"].dropna().unique())
        item = st.selectbox("Product type (concept)", items)
        show_variants = st.checkbox(
            "Also show variants of the same product (e.g. pop-corn / pop-corn sucré)",
            value=False,
        )
        view = companions[companions["item"] == item]
        if not show_variants and "pair_type" in view.columns:
            view = view[view["pair_type"] == "complement"]
        view = view.sort_values("pct_also_buy", ascending=False)

        if view.empty:
            st.info("No companion found for this product with the current filters.")
        else:
            st.dataframe(
                keep_existing(
                    view,
                    ["companion", "pct_also_buy", "lift", "n_baskets", "pair_type", "holds_on_test"],
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "companion": "Companion",
                    "pct_also_buy": st.column_config.NumberColumn(
                        "% of buyers who also take it", format="%.1f %%"
                    ),
                    "lift": st.column_config.NumberColumn("Lift (x chance)", format="%.2f"),
                    "n_baskets": "Baskets (evidence)",
                    "pair_type": "Type",
                    "holds_on_test": "Confirmed on recent data",
                },
            )
        st.caption(
            f"{companions['item'].nunique()} product types have at least one companion."
        )

# --- Tab 2: rescue pairings --------------------------------------------------
with tab_rescue:
    st.subheader("Products close to expiry, and what to show next to them")
    rescue = load(FILES["WS6 - rescue pairings"])
    if rescue is not None and not rescue.empty:
        rescue = rescue.copy()
        rescue["snapshot_date"] = pd.to_datetime(rescue["snapshot_date"]).dt.date
        dates = sorted(rescue["snapshot_date"].unique(), reverse=True)
        day = st.selectbox("Day", dates, index=0)
        search = st.text_input("Search a product name (optional)")

        view = rescue[rescue["snapshot_date"] == day]
        if search:
            view = view[view["product_name"].str.contains(search, case=False, na=False, regex=False)]

        products = view.drop_duplicates("product_name")
        col1, col2 = st.columns(2)
        col1.metric("At-risk products with a suggestion", f"{len(products):,}")
        col2.metric("Units of at-risk stock concerned", f"{products['stock'].sum():,.0f}")

        st.dataframe(
            keep_existing(
                view,
                ["product_name", "product_concept", "date_type", "days_left", "stock",
                 "companion", "pct_also_buy", "lift", "companion_stock"],
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "product_name": "Product",
                "product_concept": "Type",
                "date_type": "DLC / DDM",
                "days_left": "Days left",
                "stock": "Stock",
                "companion": "Show next to",
                "pct_also_buy": st.column_config.NumberColumn(
                    "% of buyers who also take it", format="%.1f %%"
                ),
                "lift": st.column_config.NumberColumn("Lift", format="%.2f"),
                "companion_stock": "Companion stock",
            },
        )
        st.caption(
            "Stock is summed over all shop branches. Suggestions are based on past "
            "purchases; their real effect should be measured with an A/B test."
        )

# --- Tab 3: all rules --------------------------------------------------------
with tab_rules:
    st.subheader("All association rules")
    rules = load(FILES["WS6 - rules"])
    if rules is not None and not rules.empty:
        sort_options = [c for c in ["lift", "leverage", "confidence", "n_baskets"] if c in rules.columns]
        sort_by = st.radio(
            "Sort by",
            sort_options,
            horizontal=True,
            help="Lift favours surprising niche pairs; leverage favours frequent strong pairs.",
        )
        max_lift = float(rules["lift"].max()) if "lift" in rules.columns else 1.0
        min_lift = st.slider("Minimum lift", 1.0, max(max_lift, 1.01), 1.0, 0.1)
        view = rules[rules["lift"] >= min_lift] if "lift" in rules.columns else rules
        view = view.sort_values(sort_by, ascending=False).head(500)
        st.caption(f"Showing {len(view):,} of {len(rules):,} rules (max 500).")
        st.dataframe(
            keep_existing(
                view,
                ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "n_baskets"],
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "antecedents": "If a basket contains",
                "consequents": "it often also contains",
                "support": st.column_config.NumberColumn("Support", format="%.4f"),
                "confidence": st.column_config.NumberColumn("Confidence", format="%.3f"),
                "lift": st.column_config.NumberColumn("Lift", format="%.2f"),
                "leverage": st.column_config.NumberColumn("Leverage", format="%.5f"),
                "n_baskets": "Baskets",
            },
        )
