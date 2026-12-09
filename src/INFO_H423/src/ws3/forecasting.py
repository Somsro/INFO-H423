"""
Note : The forecast will only be made for a horizon of 1. (We only predict the next day).
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from config import OUTPUT_DIR

import polars as pl
from lightgbm import LGBMRegressor


POSSIBLE_SERIES_COLS = ("pickup_point", "product_concept") # What defines a series. _series_cols() will return either pickup_point + product_concept, or product_concept only, depending on the feature columns.
CATEGORICAL_FEATURES = (
    "pickup_point",
    "weekday",
    "month",
    "is_public_holiday",
    "is_school_holiday",
)

PP_LEVEL_PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.3,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbosity": -1,
}

CITY_LEVEL_PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.3,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,   # = min_data_in_leaf
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbosity": -1,
}


@dataclass
class ForecastModel:
    estimator: LGBMRegressor
    feature_columns: tuple[str, ...]
    categorical_features: tuple[str, ...]


def _series_cols(features: pl.DataFrame) -> list[str]:
    """Columns that identify a series in this table (pickup_point + product_concept, or product_concept only)."""
    return [c for c in POSSIBLE_SERIES_COLS if c in features.columns]


def _categorical_cols(columns) -> list[str]:
    """Categorical features that really exist in the feature columns (pickup_point does not exist at city level)."""
    return [c for c in CATEGORICAL_FEATURES if c in columns]


def _encode_features(features: pl.DataFrame) -> pl.DataFrame:
    """Drops the columns that are not features. (product_concept, units, date)"""
    encoded = features.drop("product_concept", "units", "date")
    if "is_top" in encoded.columns:
        encoded = encoded.with_columns(pl.col("is_top").fill_null(False)) # There is some is_top with null values because they are not found in snapshot
    return encoded


def get_split_cutoff(features: pl.DataFrame, test_size: float = 0.2) -> date:
    """Return the first date in the chronological holdout set."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    data = features.filter(pl.col("units").is_not_null())
    dates = data.get_column("date").unique().sort()
    if dates.len() < 2:
        raise ValueError("At least two distinct dates are required for a temporal split")

    split_index = int(dates.len() * (1 - test_size)) # index* % of Test_size
    if split_index == 0 or split_index == dates.len():
        raise ValueError("test_size is too small or too large for the number of distinct dates")

    return dates[split_index]


def split_data(features: pl.DataFrame, test_size: float = 0.2):
    """Split labeled feature rows chronologically, keeping the newest dates for testing.

    features is the parquet file created by build_feature().

    Returns:
        X_train, y_train, X_test, y_test, test_series, cutoff
    """
    cutoff = get_split_cutoff(features, test_size)
    data = features.filter(pl.col("units").is_not_null())
    train = data.filter(pl.col("date") < cutoff)
    test = data.filter(pl.col("date") >= cutoff)

    X_train = _encode_features(train).to_pandas()
    y_train = train.get_column("units").to_numpy()
    X_test = _encode_features(test).select(X_train.columns).to_pandas() # .select(X_train.columns) makes sure that the columns are in the same order as in X_train
    y_test = test.get_column("units").to_numpy()
    
    return (
        X_train,
        y_train,
        X_test,
        y_test,
        test.select(
            *_series_cols(data),
            "date",
            pl.col("units").alias("actual"),
        ),
        cutoff, # 1st date of the test set (so it can be used in the backtest)
    )


def train_model(
    features: pl.DataFrame,
    cutoff,
    params: dict | None = PP_LEVEL_PARAMS,
) -> ForecastModel:
    """Fit a LightGBM regressor on all labeled rows in the panel."""

    data = features.filter(
    (pl.col("date") < cutoff) & pl.col("units").is_not_null() # 80% of the data is used for training.
    ) 
    if data.is_empty():
        raise ValueError("No labeled feature rows are available for training")

    encoded = _encode_features(data)
    X = encoded.to_pandas()
    y = data.get_column("units").to_numpy()

    if not params:
        raise ValueError("No model parameters provided for training")

    categorical_features = _categorical_cols(X.columns)
    estimator = LGBMRegressor(**params)
    estimator.fit(X, y, categorical_feature=list(categorical_features))
    return ForecastModel(
        estimator=estimator,
        feature_columns=tuple(X.columns),
        categorical_features=tuple(categorical_features),
    )

def _feature_importance_data(
    model: ForecastModel,
    importance_type: str,
) -> pl.DataFrame:
    """
    importance_type: "gain" or "split".
    "gain" is the average gain of splits which use the feature
    "split" is the number of times a feature is used to separate

    """
    
    if importance_type not in {"gain", "split"}:
        raise ValueError("importance_type must be 'gain' or 'split'")

    booster = getattr(model.estimator, "booster_", None)
    if booster is None:
        raise ValueError("Model has not been trained yet")

    importance = booster.feature_importance(importance_type=importance_type)
    total_importance = sum(importance)
    return (
        pl.DataFrame({
            "feature": model.feature_columns,
            "importance": importance,
        })
        .with_columns(
            pl.Series(
                "importance_pct",
                [value * 100 / total_importance if total_importance else 0 for value in importance],
            )
        )
        .sort("importance", descending=True)
    )


def print_feature_importance(
    model: ForecastModel,
    importance_type: str = "gain",
) -> None:
    """Print model feature importance, using gain by default."""
    print(_feature_importance_data(model, importance_type))


def save_feature_importance(
    model: ForecastModel,
    output_path: str | Path,
    importance_type: str = "gain",
    top_n: int = 20,
) -> pl.DataFrame:
    """Save a bar chart of the top feature importances and return the full table.
    (AI made)"""
    if top_n < 1:
        raise ValueError("top_n must be at least 1")

    importance_df = _feature_importance_data(model, importance_type)
    plot_data = importance_df.head(top_n).sort("importance_pct")

    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(10, max(4, 0.35 * plot_data.height)))
    axis.barh(plot_data["feature"].to_list(), plot_data["importance_pct"].to_list())
    axis.set_xlabel(f"Share of total {importance_type} importance (%)")
    axis.set_title(f"Top {plot_data.height} feature importances")
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return importance_df


def predict_date(
    model: ForecastModel,
    features: pl.DataFrame,
    date_to_predict: date,
) -> pl.DataFrame:
    """Predict units for every pickup point-concept row on a given date."""
    
    # Filter the features for the specified date
    date_features = features.filter(pl.col("date") == date_to_predict)
    if date_features.is_empty():
        raise ValueError(f"No feature rows found for {date_to_predict}")

    X = _encode_features(date_features).select(model.feature_columns).to_pandas()
    forecasts = model.estimator.predict(X).clip(min=0)

    return date_features.select(*_series_cols(date_features), "date").with_columns(
        pl.Series("prediction", forecasts)
    )


def compare_is_top_effect(
    model: ForecastModel,
    feature_rows: pl.DataFrame,
) -> pl.DataFrame:
    """Compare predictions for each row with identical features except is_top."""
    if feature_rows.is_empty():
        raise ValueError("feature_rows must contain at least one row")
    if "is_top" not in model.feature_columns:
        raise ValueError("The trained model does not use the 'is_top' feature")
    if "is_top" not in feature_rows.columns:
        raise ValueError("feature_rows must contain an 'is_top' column")

    encoded = _encode_features(feature_rows)
    predictions = {}
    for is_top in (False, True):
        X = encoded.with_columns(pl.lit(is_top).alias("is_top"))
        X = X.select(model.feature_columns).to_pandas()
        predictions[is_top] = model.estimator.predict(X)

    return feature_rows.select(*_series_cols(feature_rows), "date").with_columns(
        pl.Series("prediction_is_top_false", predictions[False]),
        pl.Series("prediction_is_top_true", predictions[True]),
        pl.Series(
            "difference_true_minus_false",
            predictions[True] - predictions[False],
        ),
    )

def predict_all(
    model: ForecastModel,
    features: pl.DataFrame,
    cutoff: date,
) -> pl.DataFrame:
    """Predict all labeled feature rows from the test cutoff onward."""
    test = features.filter(
        (pl.col("date") >= cutoff) & pl.col("units").is_not_null()
    )
    if test.is_empty():
        raise ValueError(f"No labeled feature rows found on or after {cutoff}")

    X_test = _encode_features(test).select(model.feature_columns).to_pandas()
    forecasts = model.estimator.predict(X_test).clip(min=0)

    return test.select(*_series_cols(test), "date").with_columns(
        pl.Series("prediction", forecasts)
    )


def build_test_results(
    features: pl.DataFrame,
    predictions: pl.DataFrame,
) -> pl.DataFrame:
    """Join test predictions with actual units using the series and date keys."""
    keys = [*_series_cols(features), "date"]
    actuals = (
        features.filter(pl.col("units").is_not_null())
        .select(*keys, pl.col("units").alias("actual"))
    )
    results = actuals.join(
        predictions.select(*keys, pl.col("prediction").alias("predict")),
        on=keys,
        how="inner",
        validate="1:1",
    )
    if results.height != predictions.height:
        raise ValueError(
            "Not every prediction has a matching actual value: "
            f"{results.height} actuals for {predictions.height} predictions"
        )
    return results.sort(keys)


def compute_wape(prediction: pl.DataFrame) -> float:
    """Compute the Weighted Absolute Percentage Error (WAPE) for a set of predictions."""
    if "actual" not in prediction.columns or "prediction" not in prediction.columns:
        raise ValueError("Prediction DataFrame must contain 'actual' and 'prediction' columns")

    actual_sum = prediction.get_column("actual").sum()
    if actual_sum == 0:
        raise ValueError("Sum of actual values is zero, cannot compute WAPE")

    wape = (prediction.get_column("actual") - prediction.get_column("prediction")).abs().sum() / actual_sum
    return wape

def evaluate(test_keys, prediction: pl.DataFrame, group_cols: list[str] | None = None) -> float:
    """Compute the WAPE for a set of predictions.
    group_cols can be None, ["pickup_point"], ["product_concept"], or [] to compute the WAPE at different levels of aggregation (the granularity).
    None means PP x concept x date, ["pickup_point"] means PP x date, ["product_concept"] means concept x date, and [] means date only (so city).
    group_cols cannot be ["pickup_point"] for a model trained with city features because pp column does not exist in it.
    """

    keys = (
        ["pickup_point", "product_concept", "date"]
        if "pickup_point" in test_keys.columns
        else ["product_concept", "date"]
    )

    evaluation = test_keys.join(
        prediction,
        on=keys,
        how="inner",
        validate="1:1",  # makes sure there is no duplicate rows in either table
    )

    if evaluation.height != test_keys.height or evaluation.height != prediction.height:
        raise ValueError("Actual and predicted data do not represent the same set (a line is compared with another one)")

    if group_cols is not None:  # sum before computing the error
        evaluation = evaluation.group_by(["date", *group_cols]).agg(
            pl.col("actual").sum(), pl.col("prediction").sum()
        )


    return compute_wape(evaluation)

if __name__ == "__main__":
    from ...config import CLEAN_DATA

    FORECAST_DIR = CLEAN_DATA / "forecast"

    pp_features = pl.read_parquet(FORECAST_DIR / "PPxConcept_features.parquet")
    city_features = pl.read_parquet(FORECAST_DIR / "city_features.parquet")


    # PP x concept
    X_tr, y_tr, X_te, y_te, test_keys_pp, cutoff_pp = split_data(pp_features)
    _,_,_,_,test_keys_city, cutoff_city = split_data(city_features)
    assert cutoff_pp == cutoff_city

    model_pp = train_model(pp_features, cutoff_pp, PP_LEVEL_PARAMS)
    pred_pp = predict_all(model_pp, pp_features, cutoff_pp)

    # City x concept
    model_city = train_model(city_features, cutoff_city, CITY_LEVEL_PARAMS)
    pred_city = predict_all(model_city, city_features, cutoff_city)

    save_feature_importance(
        model_pp,
        FORECAST_DIR / "PPxConcept_feature_importance.png",
    )
    save_feature_importance(
        model_city,
        FORECAST_DIR / "city_feature_importance.png",
    )

    # WAPE computation
    print("----------------------------------------------\n")
    print("TRAINED ON PP FEATURES")
    wape_pp_pc = evaluate(test_keys_pp, pred_pp, group_cols=None)
    print(f"WAPE for pickup point x concept: {wape_pp_pc:.4f}")
    wape_pp = evaluate(test_keys_pp, pred_pp, group_cols=["pickup_point"])
    print(f"WAPE for pickup point: {wape_pp:.4f}")
    wape_pc = evaluate(test_keys_pp, pred_pp, group_cols=["product_concept"])
    print(f"WAPE for product concept: {wape_pc:.4f}")
    wape_global = evaluate(test_keys_pp, pred_pp, group_cols=[])
    print(f"WAPE for whole city: {wape_global:.4f}")
    print("----------------------------------------------\n")
    print("TRAINED ON CITY FEATURES")
    wape_city_pc = evaluate(test_keys_city, pred_city)
    print(f"WAPE for product_concept: {wape_city_pc:.4f}")
    wape_city_global = evaluate(test_keys_city, pred_city, group_cols=[])
    print(f"WAPE for whole city: {wape_city_global:.4f}")

    print("----------------------------------------------\n")
    print("COMPARING IS_TOP EFFECT")
    # Take a feature row from the test set and compare the prediction with or without is_top.
    feature_rows = pp_features.filter(
        pl.col("date") >= cutoff_pp
    ).head(10)

    print(compare_is_top_effect(model_pp, feature_rows))