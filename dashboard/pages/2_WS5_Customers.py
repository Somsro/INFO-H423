"""WS5 - Customer behaviour: segments, churn risk, next purchase."""

import pandas as pd
import streamlit as st

from common import FILES, keep_existing, load

st.set_page_config(page_title="WS5 - Customer behaviour", layout="wide")
st.title("WS5 - Customer behaviour")
st.write(
    "Who our customers are, who is about to leave, and what each customer is likely "
    "to buy next, so marketing can send the right offer."
)

# Give the segments business names once you have looked at their profiles,
# e.g. {0: "Weekly regulars", 1: "Bargain hunters"}. Unnamed segments show as "Segment N".
SEGMENT_NAMES: dict[int, str] = {}


def add_segment_name(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "cluster" not in df.columns:
        df["segment"] = "Unknown"
        return df

    def name(c):
        if pd.isna(c):
            return "Unknown"
        return SEGMENT_NAMES.get(int(c), f"Segment {int(c)}")

    df["segment"] = df["cluster"].map(name)
    return df


tab_seg, tab_churn, tab_next = st.tabs(
    ["Customer segments", "Customers at risk", "Next purchase"]
)

# --- Tab 1: segments ---------------------------------------------------------
with tab_seg:
    st.subheader("Customer segments")
    seg = load(FILES["WS5 - segments"])
    if seg is not None and not seg.empty and "cluster" in seg.columns:
        seg = add_segment_name(seg)
        agg = {"n_customers": ("user_id", "count")}
        for col in ["total_orders", "monetary_total", "avg_basket", "recency_days",
                    "avg_discount_rate", "dlc_ratio", "bio_ratio"]:
            if col in seg.columns:
                agg[col] = (col, "mean")
        profile = seg.groupby("segment").agg(**agg).reset_index()
        profile["pct_customers"] = profile["n_customers"] / profile["n_customers"].sum() * 100
        if "monetary_total" in seg.columns:
            revenue = seg.groupby("segment")["monetary_total"].sum()
            profile["pct_revenue"] = profile["segment"].map(revenue / revenue.sum() * 100)
        for col in ["avg_discount_rate", "dlc_ratio", "bio_ratio"]:
            if col in profile.columns:
                profile[col] = profile[col] * 100
        profile = profile.sort_values("n_customers", ascending=False)

        col1, col2 = st.columns(2)
        col1.metric("Customers", f"{len(seg):,}")
        col2.metric("Segments", f"{profile['segment'].nunique()}")

        st.dataframe(
            keep_existing(
                profile,
                ["segment", "n_customers", "pct_customers", "pct_revenue", "total_orders",
                 "monetary_total", "avg_basket", "recency_days", "avg_discount_rate",
                 "dlc_ratio", "bio_ratio"],
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "segment": "Segment",
                "n_customers": "Customers",
                "pct_customers": st.column_config.ProgressColumn(
                    "% of customers", format="%.1f %%", min_value=0, max_value=100
                ),
                "pct_revenue": st.column_config.ProgressColumn(
                    "% of revenue", format="%.1f %%", min_value=0, max_value=100
                ),
                "total_orders": st.column_config.NumberColumn("Avg orders", format="%.1f"),
                "monetary_total": st.column_config.NumberColumn("Avg total spend", format="%.0f €"),
                "avg_basket": st.column_config.NumberColumn("Avg basket", format="%.2f €"),
                "recency_days": st.column_config.NumberColumn("Days since last order", format="%.0f"),
                "avg_discount_rate": st.column_config.NumberColumn("Avg discount", format="%.0f %%"),
                "dlc_ratio": st.column_config.NumberColumn("% DLC items", format="%.0f %%"),
                "bio_ratio": st.column_config.NumberColumn("% bio items", format="%.0f %%"),
            },
        )
        st.caption("Averages per customer in each segment. Segments come from K-Means clustering.")

# --- Tab 2: churn ------------------------------------------------------------
with tab_churn:
    st.subheader("Customers about to leave")
    churn = load(FILES["WS5 - churn"])
    if churn is not None and not churn.empty and "churn_probability" in churn.columns:
        churn = add_segment_name(churn)

        c1, c2, c3 = st.columns(3)
        tiers_available = [t for t in ["High", "Medium", "Low"]
                           if "churn_risk_tier" in churn.columns and t in set(churn["churn_risk_tier"])]
        tiers = c1.multiselect(
            "Risk level", tiers_available,
            default=[t for t in ["High", "Medium"] if t in tiers_available],
        )
        segments = sorted(churn["segment"].unique())
        chosen_segments = c2.multiselect("Segments", segments, default=segments)
        max_recency = c3.slider(
            "Last order within (days)", 7, 365, 60,
            help="Customers who left long ago are no longer 'about to leave'.",
        )

        view = churn
        if tiers and "churn_risk_tier" in view.columns:
            view = view[view["churn_risk_tier"].isin(tiers)]
        view = view[view["segment"].isin(chosen_segments)]
        if "recency_days" in view.columns:
            view = view[view["recency_days"] <= max_recency]
        if "monetary_total" in view.columns:
            view = view.assign(priority=view["churn_probability"] * view["monetary_total"])
            view = view.sort_values("priority", ascending=False)
        else:
            view = view.sort_values("churn_probability", ascending=False)

        m1, m2 = st.columns(2)
        m1.metric("Customers matching the filters", f"{len(view):,}")
        if "monetary_total" in view.columns:
            m2.metric("Their total past spend", f"{view['monetary_total'].sum():,.0f} €")

        if view.empty:
            st.info("No customer matches these filters.")
        else:
            st.dataframe(
                keep_existing(
                    view,
                    ["user_id", "segment", "churn_probability", "churn_risk_tier",
                     "recency_days", "avg_days_between_orders", "orders_last_30d",
                     "total_orders", "monetary_total"],
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "user_id": "Customer",
                    "segment": "Segment",
                    "churn_probability": st.column_config.ProgressColumn(
                        "Churn probability", format="%.2f", min_value=0.0, max_value=1.0
                    ),
                    "churn_risk_tier": "Risk",
                    "recency_days": st.column_config.NumberColumn("Days since last order", format="%.0f"),
                    "avg_days_between_orders": st.column_config.NumberColumn(
                        "Usual days between orders", format="%.1f"
                    ),
                    "orders_last_30d": "Orders (last 30 days)",
                    "total_orders": "Total orders",
                    "monetary_total": st.column_config.NumberColumn("Total spend", format="%.0f €"),
                },
            )
        st.caption(
            "Sorted by priority = churn probability × past spend: valuable customers at risk "
            "come first. A late customer compared to their usual rhythm is a key warning sign."
        )

# --- Tab 3: next purchase ----------------------------------------------------
with tab_next:
    st.subheader("What will customers buy next?")
    nxt = load(FILES["WS5 - next purchase"])
    if nxt is not None and not nxt.empty and "top1_next_category" in nxt.columns:
        nxt = add_segment_name(nxt)

        st.markdown("**Target a campaign:** customers most likely to buy a category next")
        categories = nxt["top1_next_category"].value_counts()
        overview = pd.DataFrame(
            {"category": categories.index, "n_customers": categories.values,
             "pct": categories.values / categories.sum() * 100}
        )
        left, right = st.columns([1, 2])
        with left:
            st.dataframe(
                overview, hide_index=True, width="stretch",
                column_config={
                    "category": "Predicted next category",
                    "n_customers": "Customers",
                    "pct": st.column_config.ProgressColumn(
                        "Share", format="%.1f %%", min_value=0, max_value=100
                    ),
                },
            )
        with right:
            category = st.selectbox("Category", list(categories.index))
            targets = nxt[nxt["top1_next_category"] == category]
            if "top1_category_prob" in targets.columns:
                targets = targets.sort_values("top1_category_prob", ascending=False)
            st.dataframe(
                keep_existing(
                    targets,
                    ["user_id", "segment", "top1_category_prob", "top3_next_concepts", "last_order_date"],
                ),
                hide_index=True, width="stretch",
                column_config={
                    "user_id": "Customer",
                    "segment": "Segment",
                    "top1_category_prob": st.column_config.ProgressColumn(
                        "Probability", format="%.2f", min_value=0.0, max_value=1.0
                    ),
                    "top3_next_concepts": "Likely products",
                    "last_order_date": "Last order",
                },
            )

        st.divider()
        st.markdown("**Look up one customer**")
        customer = st.selectbox("Customer", sorted(nxt["user_id"].astype(str).unique()))
        row = nxt[nxt["user_id"].astype(str) == customer].iloc[0]
        fields = {
            "Segment": "segment",
            "Last order": "last_order_date",
            "Total orders": "total_orders",
            "Last basket mostly": "last_dominant_category",
            "Next categories (most likely first)": "top3_next_categories",
            "Next products (most likely first)": "top3_next_concepts",
        }
        details = pd.DataFrame(
            [{"": label, "Value": str(row[col])} for label, col in fields.items() if col in row.index]
        )
        st.dataframe(details, hide_index=True, width="stretch")
        st.caption(
            "Categories come from a sequential classifier; products from a time-decayed "
            "repeat + similar-customers recommender."
        )