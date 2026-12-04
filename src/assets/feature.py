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
    lags : tuple of integers, the lags to create (in days)

    returns : a polars DataFrame with (entity_cols, target_col, units_lag_1, units_lag_7, units_lag_14, units_lag_28)
    """

    assert panel.group_by([*entity_cols, "date"]).len()["len"].max() == 1 # Make sure there is no duplicate entries per entity and date.

    keys = [*entity_cols, date_col] # * means unpacking the tuple into a list, so we get ["pickup_point", "product_concept", "date"] for example

    # Keep only the columns that match the series we want to create features for.
    features = panel.select(*keys, target_col)

    for lag in lags: # Do a left join to add columns for 1, 7, 14 and 28 days lagged units sold
        # Add a column 'units_lag_{lag}'. so for ex on 8th january, we will find a column 'units_lag_7' with the value of units on 1st january (7 days before)
        history = panel.select(
            *entity_cols,
            (pl.col(date_col) + pl.duration(days=lag)).alias(date_col),
            pl.col(target_col).alias(f"{target_col}_lag_{lag}"),
        )
        features = features.join(history, on=keys, how="left")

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
    top_df: pl.DataFrame,
    entity_cols: tuple[str, ...] = ("product_concept",),
    date_col: str = "date",
) -> pl.DataFrame:
    """
    CURRENTLY BROKEN because fact_availability does not have product_concept column, so we cannot join on it.
    Either we need to add product_concept to fact_availability or we need to agregate ean to product_concept


    Adds a feature indicating whether the product is in the top 10% of products for that pickup point.

    features : a polars DataFrame with columns for the entity (pickup_point, product_concept), the date and the target variable (units)
    top_df : a polars DataFrame with columns for the entity (pickup_point, product_concept, date) and a boolean column 'is_top' indicating whether the product is in the top 10% of products for that pickup point
    entity_cols : tuple of strings, the columns that define a series (pickup_point, product_concept)
    """
    join_cols = [*entity_cols, date_col]

    return features.join(top_df.select(*join_cols, "is_top"), on=join_cols, how="left")



def build_feature(
    panel: pl.DataFrame,
    calendar: pl.DataFrame,
    top_df: pl.DataFrame | None= None,
    entity_cols: tuple[str, ...] = ("pickup_point", "product_concept"),
    date_col: str = "date",
    target_col: str = "units",
    lags: tuple[int, ...] = (1, 7, 14, 28)
) -> pl.DataFrame:
    """
    Builds a feature table from a panel.

    panel : a polars DataFrame with columns for the entity (pickup_point, product_concept), the date and the target variable (units)
    calendar : a polars DataFrame with calendar information (with at least weekday, is_weekend, is_public_holiday, is_school_holiday)
    top_df : a polars DataFrame with columns for the entity (pickup_point, product_concept) and a boolean column 'is_top' indicating whether the product is in the top 10% of products for that pickup point
    entity_cols : tuple of strings, the columns that define a series (pickup_point, product_concept)
    date_col : string, the column that contains the date
    target_col : string, the column that contains the target variable (units)
    lags : tuple of integers, the lags to create (in days)

    returns : a polars DataFrame with (entity_cols, target_col, units_lag_1, units_lag_7, units_lag_14, units_lag_28, weekday, month, is_public_holiday, is_school_holiday, is_top (if top_df is not None))
    """
    features = panel_features(panel, entity_cols, date_col, target_col, lags)
    features = add_calendar_features(features, calendar, date_col)
    if top_df is not None :
        features = add_is_top_feature(features, top_df, entity_cols)

    return features