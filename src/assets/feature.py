import polars as pl


def panel_feature(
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
    """

    keys = [*entity_cols, date_col] # * means unpacking the tuple into a list, so we get ["pickup_point", "product_concept", "date"] for example

    # Keep only the columns that match the series we want to create features for and add the weekday + month.
    features = panel.select(*keys, target_col).with_columns(
        pl.col(date_col).dt.weekday().alias("weekday"), # 2 = Tuesday for ex
        pl.col(date_col).dt.month().alias("month"), # 3 = March for ex
    )

    for lag in lags: # Do a left join to add columns for 1, 7, 14 and 28 days lagged units sold
        # Add a column 'units_lag_{lag}'. so for ex on 8th january, we will find a column 'units_lag_7' with the value of units on 1st january (7 days before)
        history = panel.select(
            *entity_cols,
            (pl.col(date_col) + pl.duration(days=lag)).alias(date_col),
            pl.col(target_col).alias(f"{target_col}_lag_{lag}"),
        )
        features = features.join(history, on=keys, how="left")

    return features.sort([*entity_cols, date_col])