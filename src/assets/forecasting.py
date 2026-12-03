"""
Note : The forecast will only be made for a horizon of 1. (We only predict the next day).
"""


import polars as pl
from src.assets.feature import build_feature
from src.assets.panel import build_pp_day_panel, build_pp_concept_panel
from ..config import fs, pp, fa, prod, cal


panel = build_pp_day_panel(fs, pp)
con = build_pp_concept_panel(fs, fa, prod, panel)

def split_data(panel: pl.DataFrame, calendar: pl.DataFrame) -> tuple[pl.DataFrame, pl.Series, pl.DataFrame, pl.Series]:
    """
    Split the data into train and test sets.
    panel : a polars DataFrame with the panel data (pickup_point x product_concept x date)
    calendar : a polars DataFrame with the calendar data (date x weekday x month x is_public_holiday x is_school_holiday)
    """

    data = build_feature(panel, calendar)
    data = data.filter(pl.col("units").is_not_null())

    dates = data.select("date").unique().sort("date")
    split_index = int(dates.height * 0.8)
    cutoff = dates["date"][split_index]

    train = data.filter(pl.col("date") < cutoff)
    test = data.filter(pl.col("date") >= cutoff)

    X_train = train.drop("units", "date")
    y_train = train["units"]

    X_test = test.drop("units", "date")
    y_test = test["units"]

    return X_train, y_train, X_test, y_test

X_train, y_train, X_test, y_test = split_data(con, cal)

# LightGBM requires the categorical features to be encoded as integers so we create a mapping from product_concept to integers
concepts = (
    prod.get_column("product_concept")
    .drop_nulls()
    .unique()
    .sort()
    .to_list()
)
concept_map = {c: i for i, c in enumerate(concepts)}   # à sauvegarder pour la prédiction

def encode(df):
    return df.with_columns(
        pl.col("product_concept")
          .replace_strict(concept_map, return_dtype=pl.Int32)
          .alias("concept_id")).drop("product_concept")
X_train = encode(X_train)
X_test = encode(X_test)