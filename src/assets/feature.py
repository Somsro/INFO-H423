import polars as pl



def panel_features(
    panel: pl.DataFrame,
    entity_cols: tuple[str, ...] = ("pickup_point", "product_concept"),
    date_col: str = "date",
    target_col: str = "units",
    lags: tuple[int, ...] = (1, 7, 14, 28),
) -> pl.DataFrame:
    """
    Returns a feature table made from a panel (calendar features still need to be added).

    panel : a polars DataFrame with columns for the entity (pickup_point, product_concept), the date and the target variable (units)
    entity_cols : tuple of strings, the columns that define a series (pickup_point, product_concept)
    date_col : string, the column that contains the date
    target_col : string, the column that contains the target variable (units)
    lags : tuple of integers, the number of previous panel rows to use for each lag.
        For a PP-concept panel, rows represent days considered open when the concept
        is on sale somewhere in the city.

    returns : a polars DataFrame with lag features from previous rows of each series.
    """

    assert panel.group_by([*entity_cols, date_col]).len()["len"].max() == 1

    keys = [*entity_cols, date_col] # * means unpacking the tuple into a list, so we get ["pickup_point", "product_concept", "date"] for example

    # Keep only the columns that match the series we want to create features for.
    features = panel.select(*keys, target_col).sort([*entity_cols, date_col])

    for lag in lags:
        features = features.with_columns(
            pl.col(target_col)
            .shift(lag)
            .over(list(entity_cols))
            .alias(f"{target_col}_lag_{lag}")
        )

    # Add a column for mobile average over the last 7 days as well as 28 days.
    features = features.sort([*entity_cols, date_col]).with_columns(
    pl.col(target_col)
    .rolling_mean_by(date_col, window_size="7d", closed="left") # Closed left means that the current day is not included in the average, so we get the average of the last 7 days before the current day.
    .over(list(entity_cols))
    .alias(f"{target_col}_mean_7d"),

    pl.col(target_col)
    .rolling_mean_by(date_col, window_size="28d", closed="left") # Closed left also make sure there is no leakage. (futur values are not used to compute the mean)
    .over(list(entity_cols))
    .alias(f"{target_col}_mean_28d"),
    )

    return features



# This version makes the lags based on calendar - lag instead of opened days - lag. (So lag_1 is not a sunday where we did not sell anything)
# def panel_features(
#     panel: pl.DataFrame,
#     entity_cols: tuple[str, ...] = ("pickup_point", "product_concept"),
#     date_col: str = "date",
#     target_col: str = "units",
#     lags: tuple[int, ...] = (1, 7, 14, 28),
# ) -> pl.DataFrame:
#     """
#     Returns a feature table made from a panel (calendar features still need to be added).

#     panel : a polars DataFrame with columns for the entity (pickup_point, product_concept), the date and the target variable (units)
#     entity_cols : tuple of strings, the columns that define a series (pickup_point, product_concept)
#     date_col : string, the column that contains the date
#     target_col : string, the column that contains the target variable (units)
#     lags : tuple of integers, the lags to create (in days)

#     returns : a polars DataFrame with (entity_cols, target_col, units_lag_1, units_lag_7, units_lag_14, units_lag_28)
#     """

#     assert panel.group_by([*entity_cols, date_col]).len()["len"].max() == 1 # Make sure there is no duplicate entries per entity and date.

#     keys = [*entity_cols, date_col] # * means unpacking the tuple into a list, so we get ["pickup_point", "product_concept", "date"] for example

#     # Keep only the columns that match the series we want to create features for.
#     features = panel.select(*keys, target_col)

#     for lag in lags: # Do a left join to add columns for 1, 7, 14 and 28 days lagged units sold
#         # Add a column 'units_lag_{lag}'. so for ex on 8th january, we will find a column 'units_lag_7' with the value of units on 1st january (7 days before)
#         history = panel.select(
#             *entity_cols,
#             (pl.col(date_col) + pl.duration(days=lag)).alias(date_col),
#             pl.col(target_col).alias(f"{target_col}_lag_{lag}"),
#         )
#         features = features.join(history, on=keys, how="left")

#     # Add a column for mobile average over the last 7 days as well as 28 days.
#     features = features.sort([*entity_cols, date_col]).with_columns(
#     pl.col(target_col)
#     .rolling_mean_by(date_col, window_size="7d", closed="left") # Closed left means that the current day is not included in the average, so we get the average of the last 7 days before the current day.
#     .over(list(entity_cols))
#     .alias(f"{target_col}_mean_7d"),

#     pl.col(target_col)
#     .rolling_mean_by(date_col, window_size="28d", closed="left") # Closed left also make sure there is no leakage. (futur values are not used to compute the mean)
#     .over(list(entity_cols))
#     .alias(f"{target_col}_mean_28d"),
#     )

#     return features


def add_calendar_features(
    features: pl.DataFrame,
    calendar: pl.DataFrame,
    date_col: str = "date",
) -> pl.DataFrame:
    """
    Adds calendar features to a feature table.

    features : a polars DataFrame with columns for the entity (pickup_point, product_concept), the date and the target variable (units)
    calendar : a polars DataFrame with calendar information (with at least weekday, is_weekend, is_public_holiday, is_school_holiday)
    date_col : string, the column that contains the date
    """
    calendar_cols = [
        date_col,
        "weekday",
        "month",
        "is_public_holiday",
        "is_school_holiday"
    ]
    return features.join(calendar.select(*calendar_cols), on=date_col, how="left")


def add_is_top_feature(
    features: pl.DataFrame,
    fact_availability: pl.DataFrame,
    dim_product: pl.DataFrame,
    level_col: str = "product_concept",
    date_col: str = "date",
) -> pl.DataFrame:
    """


    Adds a feature indicating whether the product is in the top 10% of products for that pickup point.

    features : a polars DataFrame with columns for the entity (pickup_point, product_concept), the date and the target variable (units)
    fact_availability : a polars DataFrame with availability information for each product and pickup point
    dim_product : a polars DataFrame with product information
    level_col : string, the column that defines the level (product_concept or main_category
    date_col : string, the column name that contains the date
    entity_cols : tuple of strings, the columns that define a series (pickup_point, product_concept)
    """
    top_by_level = (
        fact_availability
        .select(date_col, "ean_code", "is_top")
        .join(
            dim_product.select("ean_code", level_col),
            on="ean_code",
            how="inner",
        )
        .group_by(date_col, level_col)
        .agg(pl.col("is_top").fill_null(False).any().alias("is_top"))
    )

    return features.join(top_by_level, on=[date_col, level_col], how="left")



def build_feature(
    panel: pl.DataFrame,
    calendar: pl.DataFrame,
    fact_availability: pl.DataFrame | None= None,
    dim_product: pl.DataFrame | None= None,
    entity_cols: tuple[str, ...] = ("pickup_point", "product_concept"),
    level_col: str | None = "product_concept",
    date_col: str = "date",
    target_col: str = "units",
    lags: tuple[int, ...] = (1, 7, 14, 28)
) -> pl.DataFrame:
    """
    Builds a feature table from a panel.

    panel : a polars DataFrame with columns for the entity (pickup_point, product_concept), the date and the target variable (units)
    calendar : a polars DataFrame with calendar information (with at least weekday, is_weekend, is_public_holiday, is_school_holiday)
    fact_availability : a polars DataFrame with availability information for each product and pickup point
    dim_product : a polars DataFrame with product information
    entity_cols : tuple of strings, the columns that define a series (pickup_point, product_concept)
    level_col : string, the column that defines the level (product_concept or main_category) used only if is_top feature is to be added
    date_col : string, the column that contains the date
    target_col : string, the column that contains the target variable (units)
    lags : tuple of integers,  opened-days lags (lag 1 from monday is a saturday since sundays are closed).

    returns : a polars DataFrame with (entity_cols, date, target_col, units_lag_1, units_lag_7, units_lag_14, units_lag_28, units_mean_7d, units_mean_28d,weekday, month, is_public_holiday, is_school_holiday, is_top)
    units_lags_x = units sold on the previous opened days - x.
    units_mean_y = mean of the last y calendar days.
    """
    features = panel_features(panel, entity_cols, date_col, target_col, lags)
    features = add_calendar_features(features, calendar, date_col)
    if fact_availability is not None and dim_product is not None and level_col is not None:
        features = add_is_top_feature(features, fact_availability, dim_product, level_col, date_col)

    return features


def build_city_features(
    city_panel: pl.DataFrame,
    calendar: pl.DataFrame,
    fact_availability: pl.DataFrame | None = None,
    dim_product: pl.DataFrame | None = None,
    level_col: str = "product_concept",
    lags: tuple[int, ...] = (7, 14, 28),
) -> pl.DataFrame:
    """
    Features for the CITY-level model (one series per level, e.g. per product_concept).

    city_panel : (date, level_col, units) from build_city_level_panel (only open days, only days when the level is on sale)
    calendar : (date, weekday, month, is_public_holiday, is_school_holiday)
    fact_availability, dim_product : optional, only used to add the 'is_top' feature
    lags : calendar-day lags (7 = same weekday last week)

    returns : product_concept, date,units, units_lag_1, units_lag_7, units_lag_14, units_lag_28,
           units_mean_7d, units_mean_28d, n_days_on_sale_28d, city_total_lag_1, city_total_mean_7d,
           weekday, month, is_public_holiday, is_school_holiday, is_top

    n_days_on_sale_28d = number of previous calendar days in the 28-day window when the concept had a non-null units value
    city_total_lag_1 = number of units sold in the whole city on the previous opened day
    city_total_mean_7d = mean of the total units sold in the whole city over the last 7 calendar days
"""
    keys = [level_col, "date"]
    assert city_panel.group_by(keys).len()["len"].max() == 1  # one row per level and date
    f = city_panel.select(*keys, "units")

    # --- lag_1 = previous opened day (so monday's lag_1 is saturday and not at the closed Sunday)
    open_days = (city_panel.select("date").unique().sort("date")
                 .with_columns(pl.col("date").shift(1).alias("prev_open_day")))
    f = f.join(open_days, on="date", how="left")
    prev = city_panel.select(level_col, pl.col("date").alias("prev_open_day"),
                             pl.col("units").alias("units_lag_1"))
    f = f.join(prev, on=[level_col, "prev_open_day"], how="left").drop("prev_open_day")

    # --- calendar-day lags
    for lag in lags:
        hist = city_panel.select(level_col, (pl.col("date") + pl.duration(days=lag)).alias("date"),
                                 pl.col("units").alias(f"units_lag_{lag}"))
        f = f.join(hist, on=keys, how="left")

    # --- rolling stats per level (current day excluded -> no leakage)
    f = f.sort(level_col, "date").with_columns(
        pl.col("units").rolling_mean_by("date", window_size="7d", closed="left").over(level_col).alias("units_mean_7d"),
        pl.col("units").rolling_mean_by("date", window_size="28d", closed="left").over(level_col).alias("units_mean_28d"),
        # on how many days the mean is based (the panel only contains days when the level was on sale)
        pl.col("units").is_not_null().cast(pl.Int32).rolling_sum_by("date", window_size="28d", closed="left").over(level_col).alias("n_days_on_sale_28d"),
    )

    # --- whole-city context: total units of the previous open day and mean of last 7 days
    total = (city_panel.group_by("date").agg(pl.col("units").sum().alias("t")).sort("date")
             .with_columns(
                 pl.col("t").shift(1).alias("city_total_lag_1"),
                 pl.col("t").rolling_mean_by("date", window_size="7d", closed="left").alias("city_total_mean_7d"))
             .drop("t"))
    f = f.join(total, on="date", how="left")

    # --- calendar
    f = f.join(calendar.select("date", "weekday", "month", "is_public_holiday", "is_school_holiday"),
               on="date", how="left")

    # --- is_top (optional) : at least one EAN of the level is a 'top' that day
    if fact_availability is not None and dim_product is not None:
        top = (fact_availability.select("date", "ean_code", "is_top")
               .join(dim_product.select("ean_code", level_col), on="ean_code")
               .group_by("date", level_col).agg(pl.col("is_top").fill_null(False).any()))
        f = f.join(top, on=keys, how="left")

    return f

if __name__ == "__main__":
    # Save city x product_concept and PP x product_concept features to parquet to use it in the forcasting pipeline

    from .panel import build_forecast_panels
    from ..config import CLEAN_DATA

    FORECAST_DIR = CLEAN_DATA / "forecast"

    fs, pp = pl.read_parquet(FORECAST_DIR / "fact_sales.parquet"), pl.read_parquet(FORECAST_DIR / "dim_pickup_point.parquet")
    fa, prod = pl.read_parquet(FORECAST_DIR / "fact_availability.parquet"), pl.read_parquet(FORECAST_DIR / "dim_product.parquet")
    
    panel, cat, con, city_con, shares, fs, prod = build_forecast_panels(fs, pp, fa, prod)

    calendar = pl.read_parquet(FORECAST_DIR / "calendar.parquet")

    #features = build_feature(con, calendar, fact_availability=fa, dim_product=prod)
    city_features = build_city_features(city_con, calendar, fact_availability=fa, dim_product=prod)

    # Save features to parquet
    #features.write_parquet(FORECAST_DIR / "PPxConcept_features.parquet")
    city_features.write_parquet(FORECAST_DIR / "city_features.parquet")