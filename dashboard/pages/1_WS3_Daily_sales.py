"""WS3 - Daily sales forecasting."""

import pandas as pd
import streamlit as st

from common import FILES, WS3_DIR, load

st.set_page_config(page_title="WS3 - Daily sales", layout="wide")
st.title("WS3 - Daily sales forecasting")
st.write("How many units of each product type will sell tomorrow, and how reliable that forecast is.")

# Best simple baseline (k-average) from the WS3 backtest. Update if the backtest changes.
BASELINE_WAPE = {"City": 0.71, "Pickup point": 1.38}
LEVELS = {"City": "WS3 - city results", "Pickup point": "WS3 - pickup point results"}

# Column names are detected, so small renames in the pipeline don't break the page.
ACTUAL_COLS = ["units", "actual", "y_true"]
PRED_COLS = ["predict", "prediction", "predicted", "pred", "y_pred", "forecast", "units_pred"]
PP_COLS = ["pickup_point", "pickup_point_id", "pp"]


def find(df: pd.DataFrame, candidates: list[str]) -> str | None:
    return next((c for c in candidates if c in df.columns), None)


def wape(actual: pd.Series, pred: pd.Series) -> float:
    total = actual.abs().sum()
    return float((actual - pred).abs().sum() / total) if total else float("nan")


tab_acc, tab_plot, tab_drivers = st.tabs(["How accurate?", "Actual vs forecast", "What drives sales"])

# --- Tab 1: accuracy -----------------------------------------------------------
with tab_acc:
    st.subheader("Forecast error on the test period (WAPE, lower is better)")
    st.caption(
        "WAPE = total absolute error / total units sold. 0.70 means the errors add up "
        "to 70% of the volume sold. The baseline is the best simple rule (average of past days)."
    )
    cols = st.columns(len(LEVELS))
    for col, (level, key) in zip(cols, LEVELS.items()):
        with col:
            st.markdown(f"**{level} × product type**")
            df = load(FILES[key])
            if df is None:
                continue
            a, p = find(df, ACTUAL_COLS), find(df, PRED_COLS)
            if a is None or p is None:
                st.warning("Could not find the actual / predicted columns in this file.")
                continue
            model = wape(df[a], df[p])
            base = BASELINE_WAPE[level]
            st.metric(
                "Model WAPE", f"{model:.2f}",
                delta=f"{model - base:+.2f} vs baseline ({base:.2f})",
                delta_color="inverse",
            )

# --- Tab 2: actual vs forecast -------------------------------------------------
with tab_plot:
    st.subheader("Units sold vs forecast, per day")
    level = st.radio("Level", list(LEVELS), horizontal=True)
    df = load(FILES[LEVELS[level]])
    if df is not None:
        a, p = find(df, ACTUAL_COLS), find(df, PRED_COLS)
        if a is None or p is None or "date" not in df.columns:
            st.warning("Could not find the date / actual / predicted columns in this file.")
        else:
            view = df
            if "product_concept" in df.columns:
                concepts = sorted(df["product_concept"].dropna().unique())
                concept = st.selectbox("Product type", concepts)
                view = view[view["product_concept"] == concept]
            pp_col = find(df, PP_COLS)
            if pp_col is not None:
                points = ["All"] + sorted(df[pp_col].dropna().astype(str).unique())
                point = st.selectbox("Pickup point", points)
                if point != "All":
                    view = view[view[pp_col].astype(str) == point]

            daily = (
                view.assign(date=pd.to_datetime(view["date"]))
                .groupby("date")[[a, p]].sum()
                .rename(columns={a: "Units sold", p: "Forecast"})
            )
            if daily.empty:
                st.info("No data for this selection.")
            else:
                st.line_chart(daily, color=["#257de0", "#f47230"], y_label="Units")
                st.caption(f"WAPE for this selection: {wape(daily['Units sold'], daily['Forecast']):.2f}")

# --- Tab 3: drivers ------------------------------------------------------------
with tab_drivers:
    st.subheader("Which features the model relies on most")
    images = {
        "City model": WS3_DIR / "city_feature_importance.png",
        "Pickup point model": WS3_DIR / "PPxConcept_feature_importance.png",
    }
    img_cols = st.columns(len(images))
    for col, (title, path) in zip(img_cols, images.items()):
        with col:
            st.markdown(f"**{title}**")
            if path.exists():
                st.image(str(path), width="stretch")
            else:
                st.info(f"`{path.name}` is not available yet.")

    st.subheader("Do hot deals lift sales?")
    st.caption("Model forecast for the same rows, with and without the hot-deal flag.")
    effect = load(FILES["WS3 - hot deal effect"])
    if effect is not None:
        if {"difference_true_minus_false", "prediction_is_top_false"} <= set(effect.columns):
            base = effect["prediction_is_top_false"].sum()
            lift = effect["difference_true_minus_false"].sum()
            st.metric(
                "Forecast change when flagged as hot deal",
                f"{lift / base * 100:+.1f} %" if base else "-",
                help="Summed over the rows tested; same products, same days, only the hot-deal flag changes.",
            )
        st.dataframe(effect, hide_index=True, width="stretch")