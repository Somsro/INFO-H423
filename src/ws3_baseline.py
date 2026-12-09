"""
Backtest.py will be used to evaluate the performance of a model.
It will contain also baselines : the naives approach (yesterday, last week and mobile average)
"""

from pprint import pp

import polars as pl
from src.INFO_H423.src.ws3.panel import build_pp_day_panel, build_pp_concept_panel, build_city_level_panel


MODELS = ["naive", "snaive", "k_average", "ma4"] # Baseline models to compare with the AI model


def baseline_forecast(hist: np.ndarray, h: int, kind: str, season=7, k=7):
    """ 
    Return a forecast of length h based on the history using basline methods.
    kind : "naive" (last value), "snaive" (last value of the same season),
            "k_average" (moving average of the last k values),
            "ma4" (moving average of the last 4 values of the same season)

    """
    if kind == "naive":
        return np.repeat(hist[-1], h) # Returns h time the last value of history
    if kind == "snaive":
        return np.array([hist[-season + (i % season)] for i in range(h)]) # Repeat the last value of the same season h times.
    if kind == "k_average":
        return np.repeat(hist[-k:].mean(), h) # Take the average of the last k values and repeat it h times.
    if kind == "ma4": # Take the average of the last 4 values of the same season and repeat it h times. (Thus, the minimum history length needs to be 4*season)
        forecasts = []
        for horizon_step in range(h):
            values = []
            index = len(hist) - season + horizon_step % season

            for _ in range(4):
                values.append(hist[index])
                index -= season

            forecast = sum(values) / 4
            forecasts.append(np.mean(forecast))
        return np.array(forecasts)
    raise ValueError(f"Unknown baseline : {kind}")


def rolling_origin(y: np.ndarray, first_origin: int, h: int, step: int = 1):
    """
    returns a tuple with t (the index of the origin), the available history so far (y[:t]) and the future (y[t:t+h])
    """
    for t in range(first_origin, len(y) - h + 1, step):
        yield t, y[:t], y[t:t + h]

def mase_scale(train: np.ndarray, season=7):
    """ Compute the average absolute error of 'season' periods.
    (for ex if season=2, the 2 previous predicted value have error of 1 and 2, mase = (1+2)/2 = 1.5)
    """
    return np.abs(train[season:] - train[:-season]).mean()

def backtest_detailed(y, first_origin, h=7, step=7, season=7, models=MODELS, dates=None):
    """1 line per (origin, model, horizon) showing the forecast, actual value and the scale that will be used for mase
    y : array of values to forecast
    first_origin : index of the array where we start to evaluate the forecast (so we know the history before that)
    h : forecast horizon (how many steps in the future we want to forecast compared to first_origin)
    step : step between each forecast
    season : seasonal period (for ex 7 for weekly seasonality, ie monday prediction is based on last monday)
    
    """
    rows = []
    for t, train, actual in rolling_origin(y, first_origin, h, step):
        scale = mase_scale(train, season)
        for m in models:
            f = baseline_forecast(train, h, m, season)
            for i in range(h): # For every horizon, we add a line with the forecast, the actual value and mase)
                rows.append((t, m, i + 1, dates[t + i] if dates is not None else None, float(f[i]), float(actual[i]), float(scale)))
    return pl.DataFrame(rows, schema=["origin", "model", "step", "date", "forecast", "actual", "scale"], orient="row")

def summarize(df: pl.DataFrame, by=("model",)) -> pl.DataFrame:
    """Create a summary of the backtest results. By default, summarized by model. (can also be by model and horizon for example)"""
    err = pl.col("forecast") - pl.col("actual")
    return (df.group_by(list(by)).agg(
        (err.abs().sum() / pl.col("actual").sum()).alias("wape"),
        (err.sum() / pl.col("actual").sum()).alias("bias_pct"),
        (err.abs() / pl.col("scale")).filter(pl.col("scale").is_finite()).mean().alias("mase"),
        pl.col("origin").n_unique().alias("n_origins"),
    ).sort(list(by)))

def backtest_panel(panel: pl.DataFrame, id_cols, value_col="units", date_col="date", first_eval_date=None,
                   h=7, step=7, season=6, min_history=28, exclude_dates=None, models=MODELS):
    """Do a backtest on each series of a CONTINUOUS panel (see panel.py).
    id_cols : list of columns that defines a series we are testing (ex. ["pickup_point", "product_concept"])
    value_col : column containing the values to forecast
    date_col : column containing the dates
    first_eval_date : first date to evaluate (if None, use min_history)
    h : forecast horizon
    step : step between each forecast
    season : seasonal period (by default 6 because 6 business days, sunday is often closed)
    min_history : minimum history to consider (by default 28 day so we have at least 4 weeks of data)
    (opt) first_eval_date : minimum date to evaluate (if None, use min_history)
    exclude_dates : jours fermés à ne pas scorer (ex. dimanches 2024), car ce ne sont pas de vrais zéros."""
    out = [] # Result of each series
    for key, g in panel.sort(date_col).group_by(id_cols, maintain_order=True): # For each series
        y = g[value_col].to_numpy().astype(float) # Not integer in case it's not units
        dates = g[date_col].to_list()
        first = min_history # 1st index to evaluate (we need at least min_history points to train the model)
        if first_eval_date is not None: # Finds the first index where the date is >= first_eval_date (if any, else last index)
            first = max(first, next((i for i, d in enumerate(dates) if d >= first_eval_date), len(dates)))
        if len(y) < first + h: # If serie is too short (no 'first' + horizon points to evaluate)
            continue
        df = backtest_detailed(y, first, h, step, season, models, dates)
        for c, v in zip(id_cols, key): # Key contains the values of the id_cols. The zip links them together.
            df = df.with_columns(pl.lit(v).alias(c)) # Add the column c with value v to the df (for all the lines of this series)
        out.append(df)
    df = pl.concat(out) # Make a single dataframe with all the series results
    if exclude_dates:
        df = df.filter(~pl.col("date").is_in(list(exclude_dates)))
    return df


def AI_vs_baselines(model_wape: float, baselines: pl.DataFrame) -> dict:
    """How much better is the AI model compared to the best baseline (if return > 0, AI model is better)."""
    best = baselines.sort("wape").row(0, named=True)
    return {"meilleure_baseline": best["model"], "wape_baseline": best["wape"],
            "gain_relatif": 1 - model_wape / best["wape"]}



if __name__ == "__main__":
    fs = pl.read_parquet("data/processed/forecast/fact_sales.parquet")
    fs = fs.filter(pl.col("date") <= pl.read_parquet("data/processed/forecast/fact_availability.parquet")["date"].max()) # We need to remove last date because fact_sales goes 1 day further than fact_availability so it creates inconsistences.
    pp = pl.read_parquet("data/processed/forecast/dim_pickup_point.parquet")
    fa = pl.read_parquet("data/processed/forecast/fact_availability.parquet")
    prod = pl.read_parquet("data/processed/forecast/dim_product.parquet").with_columns(pl.col("main_category").fill_null("Unknown")) # Some products have no main_category


    pp_day = build_pp_day_panel(fs, pp)

    pp_concept = build_pp_concept_panel(fs, fa, prod, pp_day)
    city_concept = build_city_level_panel(fs, fa, prod, "product_concept")

    results_pp_concept = backtest_panel(
        pp_concept,
        id_cols=["pickup_point", "product_concept"],
        h=1, step=1, min_history=28,
    )

    results_city_concept = backtest_panel(
        city_concept,
        id_cols=["product_concept"],
        h=1, step=1, min_history=28,
    )

    print("Backtest results for pickup point x product concept")
    table_modeles = summarize(results_pp_concept, by=("model",))
    print(table_modeles)

    print("Backtest results for city x product concept")
    table_modeles = summarize(results_city_concept, by=("model",))
    print(table_modeles)
