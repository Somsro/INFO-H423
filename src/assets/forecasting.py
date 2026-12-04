"""
Note : The forecast will only be made for a horizon of 1. (We only predict the next day).
"""

from dataclasses import dataclass
from datetime import timedelta

import polars as pl
from lightgbm import LGBMRegressor

from src.assets.feature import build_feature


ENTITY_COLS = ("product_concept",)
SERIES_COLS = ("pickup_point", "product_concept")
CATEGORICAL_FEATURES = ("concept_id", "weekday", "month", "is_public_holiday", "is_school_holiday")


@dataclass
class ForecastModel:
    estimator: LGBMRegressor
    concept_map: dict
    feature_columns: tuple[str, ...]


def _category_maps(data: pl.DataFrame) -> dict:
    """ Creates the map from product_concept to concept_id (int) for LGBM. """
    concepts = data.get_column("product_concept").drop_nulls().unique().sort().to_list()
    return {value: index for index, value in enumerate(concepts)}


def _encode_features(
    features: pl.DataFrame,
    concept_map: dict,
) -> pl.DataFrame:
    """
    LGBM does not support string categorical features so we need to change product_concept into an int (concept_id)
    """
    return features.with_columns(
        pl.col("product_concept")
        .replace_strict(concept_map, default=-1, return_dtype=pl.Int32)
        .alias("concept_id"),
    ).drop("product_concept", "units", "date")


def split_data(
    panel: pl.DataFrame,
    calendar: pl.DataFrame,
    test_size: float = 0.2,
) -> tuple[pl.DataFrame, pl.Series, pl.DataFrame, pl.Series]:
    """Split labeled feature rows chronologically, keeping the newest dates for testing."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    data = build_feature(panel, calendar).filter(pl.col("units").is_not_null())
    dates = data.get_column("date").unique().sort()
    if dates.len() < 2:
        raise ValueError("At least two distinct dates are required for a temporal split")

    split_index = int(dates.len() * (1 - test_size)) # index* % of Test_size .Max(1, int(dates.len() * (1 - test_size))) instead ?
    if split_index == 0 or split_index == dates.len():
        raise ValueError("test_size is too small or too large for the number of distinct dates")
    
    cutoff = dates[split_index]
    train = data.filter(pl.col("date") < cutoff)
    test = data.filter(pl.col("date") >= cutoff)

    return (
        train.drop("units", "date"), #X_train
        train.get_column("units"), #y_train
        test.drop("units", "date"), #X_test
        test.get_column("units"), #y_test
    )


def train_model(
    panel: pl.DataFrame,
    calendar: pl.DataFrame,
    params: dict | None = None,
) -> ForecastModel:
    """Fit a LightGBM regressor on all labeled rows in the panel."""
    data = build_feature(panel, calendar).filter(pl.col("units").is_not_null())
    if data.is_empty():
        raise ValueError("No labeled feature rows are available for training")

    concept_map = _category_maps(data)
    encoded = _encode_features(data, concept_map)
    X = encoded.to_pandas()
    y = data.get_column("units").to_numpy()

    model_params = {
        "objective": "regression",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": 42,
        "verbosity": -1,
    }
    if params:
        model_params.update(params)

    estimator = LGBMRegressor(**model_params)
    estimator.fit(X, y, categorical_feature=list(CATEGORICAL_FEATURES))
    return ForecastModel(
        estimator=estimator,
        concept_map=concept_map,
        feature_columns=tuple(X.columns),
    )


def predict(
    model: ForecastModel,
    panel: pl.DataFrame,
    calendar: pl.DataFrame,
    prediction_date=None,
) -> pl.DataFrame:
    """Predict one day ahead for entities present on the panel's latest date.

    Future availability is not part of this panel, so the candidate entities are
    the pickup-point/concept pairs observed on its latest date. The calendar must
    contain the prediction date.
    """
    last_date = panel.get_column("date").max()
    if prediction_date is None:
        prediction_date = last_date + timedelta(days=1)
    if prediction_date <= last_date:
        raise ValueError("prediction_date must be later than the latest panel date")
    if calendar.filter(pl.col("date") == prediction_date).height != 1:
        raise ValueError("calendar must contain exactly one row for prediction_date")

    candidates = (
        panel.filter(pl.col("date") == last_date)
        .select(*SERIES_COLS)
        .unique()
    )
    future_rows = candidates.with_columns(
        pl.lit(prediction_date).cast(panel.schema["date"]).alias("date"),
        pl.lit(None, dtype=panel.schema["units"]).alias("units"),
    )
    history = panel.select(*SERIES_COLS, "date", "units").vstack(future_rows)
    features = build_feature(history, calendar).filter(pl.col("date") == prediction_date)
    encoded = _encode_features(features, model.concept_map)
    X = encoded.select(model.feature_columns).to_pandas()
    forecasts = model.estimator.predict(X).clip(min=0)

    return features.select(*SERIES_COLS, "date").with_columns(
        pl.Series("prediction", forecasts)
    )