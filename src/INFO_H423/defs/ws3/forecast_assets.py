from datetime import date

import dagster as dg
import pandas as pd
import polars as pl

from config import CLEAN_DATA, OUTPUT_DIR
<<<<<<< HEAD
from INFO_H423.src.ws3 import feature
from INFO_H423.src.ws3 import panel
from INFO_H423.src.ws3 import prepare
from INFO_H423.src.ws3 import forecasting
=======
from INFO_H423.ws3 import feature
from INFO_H423.ws3 import panel
from INFO_H423.ws3 import prepare
from INFO_H423.ws3 import forecasting
>>>>>>> ac6086b2691612811088f176fa31198de4e3d587

# Cleaned tables are considered external assets
orders_final = dg.AssetSpec("customer_orders_final", group_name="cleaning")
snapshots_final = dg.AssetSpec("product_snapshots_final", group_name="cleaning")
references_final = dg.AssetSpec("product_references_final", group_name="cleaning")
pp_daily_final = dg.AssetSpec("pickup_point_daily_final", group_name="cleaning")
calendar = dg.AssetSpec(
    "calendar",
    group_name="ws3_sources",
    metadata={"path": str(CLEAN_DATA / "forecast" / "calendar.parquet")},
)


"""
Build the 5 parquets needed for the forecast pipeline 
(fact_sales, fact_availability, dim_product, dim_pickup_point) from the 4 external assets (customer_orders_final, product_snapshots_final, product_references_final, pickup_point_daily_final)
Note : we transform the pandas dataframe into polars dataframe because panel use polars instead of pandas
"""
@dg.asset(deps=[pp_daily_final], group_name="ws3_prepare")
def dim_pickup_point() -> pl.DataFrame:
    df = pd.read_parquet(CLEAN_DATA / "pickup_point_daily_final.parquet",
                         columns=prepare.PP_DAILY_COLS)
    return pl.from_pandas(prepare.build_dim_pickup_point(df))


@dg.asset(deps=[references_final], group_name="ws3_prepare")
def dim_product() -> pl.DataFrame:
    df = pd.read_parquet(CLEAN_DATA / "product_references_final.parquet",
                         columns=prepare.PRODUCT_REFS_COLS)
    return pl.from_pandas(prepare.build_dim_product(df))


@dg.asset(deps=[snapshots_final], group_name="ws3_prepare")
def fact_availability() -> pl.DataFrame:
    df = pd.read_parquet(CLEAN_DATA / "product_snapshots_final.parquet",
                         columns=prepare.SNAPSHOTS_COLS)
    return pl.from_pandas(prepare.build_fact_availability(df))


@dg.asset(deps=[orders_final], group_name="ws3_prepare")
def fact_sales(dim_pickup_point: pl.DataFrame) -> pl.DataFrame:
    df = pd.read_parquet(CLEAN_DATA / "customer_orders_final.parquet",
                         columns=prepare.ORDERS_COLS)
    return pl.from_pandas(prepare.build_fact_sales(df, dim_pickup_point.to_pandas()))

@dg.asset(deps=[calendar], group_name="ws3_sources")
def load_calendar() -> pl.DataFrame:
    """Load the pre-existing calendar Parquet registered as an external asset."""
    return pl.read_parquet(CLEAN_DATA / "forecast" / "calendar.parquet")


"""
Build the panels that the features will use
"""
@dg.asset(group_name="ws3_panels")
def forecast_fact_sales(
    fact_sales: pl.DataFrame,
    fact_availability: pl.DataFrame,
) -> pl.DataFrame:
    return panel.filter_fact_sales_to_availability(fact_sales, fact_availability)


@dg.asset(group_name="ws3_panels")
def forecast_dim_product(dim_product: pl.DataFrame) -> pl.DataFrame:
    return panel.prepare_dim_product_for_panels(dim_product)


@dg.asset(group_name="ws3_panels")
def pp_day_panel(
    forecast_fact_sales: pl.DataFrame,
    dim_pickup_point: pl.DataFrame,
) -> pl.DataFrame:
    return panel.build_pp_day_panel(forecast_fact_sales, dim_pickup_point)


@dg.asset(group_name="ws3_panels")
def pp_category_panel(
    forecast_fact_sales: pl.DataFrame,
    fact_availability: pl.DataFrame,
    forecast_dim_product: pl.DataFrame,
    pp_day_panel: pl.DataFrame,
) -> pl.DataFrame:
    return panel.build_pp_category_panel(
        forecast_fact_sales,
        fact_availability,
        forecast_dim_product,
        pp_day_panel,
    )


@dg.asset(group_name="ws3_panels")
def pp_concept_panel(
    forecast_fact_sales: pl.DataFrame,
    fact_availability: pl.DataFrame,
    forecast_dim_product: pl.DataFrame,
    pp_day_panel: pl.DataFrame,
) -> pl.DataFrame:
    return panel.build_pp_concept_panel(
        forecast_fact_sales,
        fact_availability,
        forecast_dim_product,
        pp_day_panel,
    )


@dg.asset(group_name="ws3_panels")
def city_concept_panel(
    forecast_fact_sales: pl.DataFrame,
    fact_availability: pl.DataFrame,
    forecast_dim_product: pl.DataFrame,
) -> pl.DataFrame:
    return panel.build_city_level_panel(
        forecast_fact_sales,
        fact_availability,
        forecast_dim_product,
        "product_concept",
    )


@dg.asset(group_name="ws3_panels")
def concept_allocation_shares(
    forecast_fact_sales: pl.DataFrame,
    forecast_dim_product: pl.DataFrame,
) -> pl.DataFrame:
    return panel.allocation_shares(
        forecast_fact_sales,
        forecast_dim_product,
        "product_concept",
    )

# Assertion to make sure that the panels did not remove any units from the fact_sales table.
@dg.asset_check(
    asset=pp_concept_panel,
    blocking=True,
    description="Check that the panel preserves all aligned sales units.",
    additional_ins={
        "forecast_fact_sales": dg.AssetIn(key=forecast_fact_sales.key),
    },
)
def pp_concept_units_conserved(
    pp_concept_panel: pl.DataFrame,
    forecast_fact_sales: pl.DataFrame,
) -> dg.AssetCheckResult:
    panel_units = int(pp_concept_panel["units"].sum())
    sales_units = int(forecast_fact_sales["units"].sum())

    return dg.AssetCheckResult(
        passed=panel_units == sales_units,
        metadata={
            "panel_units": panel_units,
            "sales_units": sales_units,
        },
    )


"""
Build the feature tables used by the two models (PP and city scale)
(The features tables are also saved as .parquet-
"""
def _write_feature_output(
    context: dg.AssetExecutionContext,
    features: pl.DataFrame,
    filename: str,
) -> pl.DataFrame:
    output_path = OUTPUT_DIR / "ws3" / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.write_parquet(output_path)
    context.add_output_metadata({"path": str(output_path), "rows": features.height})
    return features


@dg.asset(group_name="ws3_features")
def pp_concept_features(
    context: dg.AssetExecutionContext,
    pp_concept_panel: pl.DataFrame,
    load_calendar: pl.DataFrame,
    fact_availability: pl.DataFrame,
    forecast_dim_product: pl.DataFrame,
) -> pl.DataFrame:
    features = feature.build_feature(
        pp_concept_panel,
        load_calendar,
        fact_availability=fact_availability,
        dim_product=forecast_dim_product,
    )
    return _write_feature_output(context, features, "PPxConcept_features.parquet")


@dg.asset(group_name="ws3_features")
def city_concept_features(
    context: dg.AssetExecutionContext,
    city_concept_panel: pl.DataFrame,
    load_calendar: pl.DataFrame,
    fact_availability: pl.DataFrame,
    forecast_dim_product: pl.DataFrame,
) -> pl.DataFrame:
    features = feature.build_city_features(
        city_concept_panel,
        load_calendar,
        fact_availability=fact_availability,
        dim_product=forecast_dim_product,
    )
    return _write_feature_output(context, features, "city_features.parquet")

# Save the feature impoortances
@dg.asset(group_name="ws3_forecasting")
def pp_feature_importance(
    context: dg.AssetExecutionContext,
    pp_forecast_model: forecasting.ForecastModel,
) -> pl.DataFrame:
    output_path = OUTPUT_DIR / "ws3" / "PPxConcept_feature_importance.png"
    importance = forecasting.save_feature_importance(
        pp_forecast_model,
        output_path,
    )
    context.add_output_metadata(
        {"chart_path": str(output_path), "features": importance.height}
    )
    return importance


@dg.asset(group_name="ws3_forecasting")
def city_feature_importance(
    context: dg.AssetExecutionContext,
    city_forecast_model: forecasting.ForecastModel,
) -> pl.DataFrame:
    output_path = OUTPUT_DIR / "ws3" / "city_feature_importance.png"
    importance = forecasting.save_feature_importance(
        city_forecast_model,
        output_path,
    )
    context.add_output_metadata(
        {"chart_path": str(output_path), "features": importance.height}
    )
    return importance


"""
Prediction of the test set using the two models (PP and city scale)
"""
@dg.asset(group_name="ws3_forecasting")
def forecast_cutoff(
    pp_concept_features: pl.DataFrame,
    city_concept_features: pl.DataFrame,
) -> date:
    pp_cutoff = forecasting.get_split_cutoff(pp_concept_features)
    city_cutoff = forecasting.get_split_cutoff(city_concept_features)
    if pp_cutoff != city_cutoff:
        raise ValueError(
            "The PP and city feature tables produce different test cutoffs: "
            f"{pp_cutoff} != {city_cutoff}"
        )
    return pp_cutoff


@dg.asset(group_name="ws3_forecasting")
def pp_forecast_model(
    pp_concept_features: pl.DataFrame,
    forecast_cutoff: date,
) -> forecasting.ForecastModel:
    return forecasting.train_model(
        pp_concept_features,
        forecast_cutoff,
        params=forecasting.PP_LEVEL_PARAMS,
    )


@dg.asset(group_name="ws3_forecasting")
def city_forecast_model(
    city_concept_features: pl.DataFrame,
    forecast_cutoff: date,
) -> forecasting.ForecastModel:
    return forecasting.train_model(
        city_concept_features,
        forecast_cutoff,
        params=forecasting.CITY_LEVEL_PARAMS,
    )


@dg.asset(group_name="ws3_forecasting")
def pp_test_predictions(
    pp_forecast_model: forecasting.ForecastModel,
    pp_concept_features: pl.DataFrame,
    forecast_cutoff: date,
) -> pl.DataFrame:
    return forecasting.predict_all(
        pp_forecast_model,
        pp_concept_features,
        forecast_cutoff,
    )


@dg.asset(group_name="ws3_forecasting")
def city_test_predictions(
    city_forecast_model: forecasting.ForecastModel,
    city_concept_features: pl.DataFrame,
    forecast_cutoff: date,
) -> pl.DataFrame:
    return forecasting.predict_all(
        city_forecast_model,
        city_concept_features,
        forecast_cutoff,
    )


@dg.asset(group_name="ws3_forecasting")
def pp_test_results(
    context: dg.AssetExecutionContext,
    pp_concept_features: pl.DataFrame,
    pp_test_predictions: pl.DataFrame,
) -> pl.DataFrame:
    results = forecasting.build_test_results(
        pp_concept_features,
        pp_test_predictions,
    )
    output_path = OUTPUT_DIR / "ws3" / "pp_test_results.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.write_parquet(output_path)
    context.add_output_metadata(
        {"path": str(output_path), "rows": results.height}
    )
    return results


@dg.asset(group_name="ws3_forecasting")
def city_test_results(
    context: dg.AssetExecutionContext,
    city_concept_features: pl.DataFrame,
    city_test_predictions: pl.DataFrame,
) -> pl.DataFrame:
    results = forecasting.build_test_results(
        city_concept_features,
        city_test_predictions,
    )
    output_path = OUTPUT_DIR / "ws3" / "city_test_results.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.write_parquet(output_path)
    context.add_output_metadata(
        {"path": str(output_path), "rows": results.height}
    )
<<<<<<< HEAD
    return results
=======
    return results
>>>>>>> ac6086b2691612811088f176fa31198de4e3d587


@dg.asset(group_name="ws3_forecasting")
def pp_is_top_effect(
    context: dg.AssetExecutionContext,
    pp_forecast_model: forecasting.ForecastModel,
    pp_concept_features: pl.DataFrame,
    forecast_cutoff: date,
) -> pl.DataFrame:
    test_rows = (
        pp_concept_features
        .filter(
            (pl.col("date") >= forecast_cutoff)
            & pl.col("units").is_not_null()
        )
        .head(10)
    )
    effect = forecasting.compare_is_top_effect(
        pp_forecast_model,
        test_rows,
    )
    output_path = OUTPUT_DIR / "ws3" / "is_top_effect.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    effect.write_parquet(output_path)
    context.add_output_metadata(
        {"path": str(output_path), "rows": effect.height}
    )
    return effect
