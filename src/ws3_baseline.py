"""
Backtest.py evaluates forecasting models against simple baselines.

All baselines are CALENDAR-based (same logic as the lag features of the LightGBM):
    naive     : last observed value of the series
    snaive    : value 7 calendar days ago (same weekday last week)
    ma4       : mean of the values 7, 14, 21 and 28 calendar days ago (same weekday, last 4 weeks)
    k_average : mean of the last 7 calendar days (current day excluded)
    zero      : always predicts 0 (a forecast must beat this one to be useful on sparse series)

Rule for missing history (no value at the needed date): the baseline forecast is 0.
The same rule must be applied to the AI model so that every model is scored on the same rows.
"""

import polars as pl
from src.INFO_H423.src.ws3.panel import build_pp_day_panel, build_pp_concept_panel, build_city_level_panel


MODELS = ["naive", "snaive", "k_average", "ma4", "zero"]  # Baseline models to compare with the AI model


def calendar_baselines(panel: pl.DataFrame, id_cols, test_start, value_col: str = "units",
                       date_col: str = "date") -> pl.DataFrame:
    """One row per (series, date) with date >= test_start, with the actual value and one column per baseline.

    panel : (id_cols, date, units) as built in panel.py (rows only exist when the level is on sale)
    id_cols : columns that define a series (ex. ["pickup_point", "product_concept"])
    test_start : first date to evaluate (use the same date as the test set of the AI model)
    """
    ent = list(id_cols)
    keys = [*ent, date_col]
    f = panel.select(*keys, pl.col(value_col).alias("actual"))

    # Calendar lags : the value of the same series N days earlier (null if the level was not on sale that day)
    for lag in (7, 14, 21, 28):
        hist = panel.select(*ent, (pl.col(date_col) + pl.duration(days=lag)).alias(date_col),
                            pl.col(value_col).alias(f"lag_{lag}"))
        f = f.join(hist, on=keys, how="left")

    f = f.sort(*ent, date_col).with_columns(
        # last observed value of the series (previous row)
        pl.col("actual").shift(1).over(ent).alias("naive"),
        # mean of the last 7 calendar days, current day excluded (closed="left") -> no leakage
        pl.col("actual").rolling_mean_by(date_col, window_size="7d", closed="left").over(ent).alias("k_average"),
    )

    return (f.filter(pl.col(date_col) >= test_start)  # filter AFTER computing, so the history before test_start is used
             .with_columns(
                 pl.col("lag_7").alias("snaive"),
                 pl.mean_horizontal("lag_7", "lag_14", "lag_21", "lag_28").alias("ma4"),  # ignores missing values
                 pl.lit(0.0).alias("zero"))
             .select(*keys, "actual", *MODELS)
             .with_columns(pl.col(m).fill_null(0.0) for m in MODELS))


def backtest_panel(panel: pl.DataFrame, id_cols, test_start, value_col: str = "units",
                   date_col: str = "date", models=MODELS) -> pl.DataFrame:
    """Backtest of the baselines on a panel (horizon = 1 day, one forecast for every date >= test_start).
    Returns a long table : (id_cols, date, model, forecast, actual)"""
    wide = calendar_baselines(panel, id_cols, test_start, value_col, date_col)
    return (wide.unpivot(index=[*id_cols, date_col, "actual"], on=list(models),
                         variable_name="model", value_name="forecast")
                .select(*id_cols, date_col, "model", "forecast", "actual"))


def add_model(results: pl.DataFrame, predictions: pl.DataFrame, id_cols, name: str,
              date_col: str = "date") -> pl.DataFrame:
    """Add an AI model to the long results table, scored on exactly the same (series, date) rows as the baselines.
    predictions : (id_cols, date, forecast). Rows missing from the predictions get the same rule as baselines : 0."""
    keys = [*id_cols, date_col]
    rows = (results.filter(pl.col("model") == results["model"][0]).select(*keys, "actual")
            .join(predictions.select(*keys, "forecast"), on=keys, how="left")
            .with_columns(pl.col("forecast").fill_null(0.0), pl.lit(name).alias("model"))
            .select(*id_cols, date_col, "model", "forecast", "actual"))
    return pl.concat([results, rows])


def summarize(df: pl.DataFrame, by=("model",), group_cols=None, date_col: str = "date") -> pl.DataFrame:
    """WAPE and bias per model (or per model and anything in `by`).

    group_cols : if given, forecasts and actuals are SUMMED per (date, group_cols, model) BEFORE computing the errors.
        ex. group_cols=[] -> total of the city per day ; group_cols=["pickup_point"] -> total per pickup point per day.
        Default (None) : error measured at the level of the series (the finest one).
    """
    if group_cols is not None:
        df = df.group_by([date_col, *group_cols, "model"]).agg(pl.col("forecast").sum(), pl.col("actual").sum())
    err = pl.col("forecast") - pl.col("actual")
    return (df.group_by(list(by)).agg(
        (err.abs().sum() / pl.col("actual").sum()).alias("wape"),
        (err.sum() / pl.col("actual").sum()).alias("bias_pct"),
        pl.col(date_col).n_unique().alias("n_dates"),
        pl.len().alias("n_rows"),
    ).sort(list(by)))


def AI_vs_baselines(model_wape: float, baselines: pl.DataFrame) -> dict:
    """How much better is the AI model compared to the best baseline (if return > 0, AI model is better).
    baselines : output of summarize (only the baseline rows, same level of aggregation as model_wape)."""
    best = baselines.sort("wape").row(0, named=True)
    return {"meilleure_baseline": best["model"], "wape_baseline": best["wape"],
            "gain_relatif": 1 - model_wape / best["wape"]}


if __name__ == "__main__":
    import datetime
    TEST_START = datetime.date(2026, 7, 1)  # same date as the start of the AI model's test set

    fa = pl.read_parquet("data/processed/forecast/fact_availability.parquet")
    fs = pl.read_parquet("data/processed/forecast/fact_sales.parquet")
    fs = fs.filter(pl.col("date") <= fa["date"].max())  # fact_sales goes 1 day further than fact_availability
    pp = pl.read_parquet("data/processed/forecast/dim_pickup_point.parquet")
    prod = (pl.read_parquet("data/processed/forecast/dim_product.parquet")
              .with_columns(pl.col("main_category").fill_null("Unknown")))  # Some products have no main_category

    pp_day = build_pp_day_panel(fs, pp)
    pp_concept = build_pp_concept_panel(fs, fa, prod, pp_day)
    city_concept = build_city_level_panel(fs, fa, prod, "product_concept")

    res_pp = backtest_panel(pp_concept, ["pickup_point", "product_concept"], TEST_START)
    res_city = backtest_panel(city_concept, ["product_concept"], TEST_START)

    print("Pickup point x concept : error per (pickup point, concept, day)")
    print(summarize(res_pp))
    print("Pickup point x concept : error per (pickup point, day)")
    print(summarize(res_pp, group_cols=["pickup_point"]))
    print("Pickup point x concept : error on the total of the city per day")
    print(summarize(res_pp, group_cols=[]))

    print("City x concept : error per (concept, day)")
    print(summarize(res_city))
    print("City x concept : error on the total of the city per day")
    print(summarize(res_city, group_cols=[]))