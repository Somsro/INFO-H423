import polars as pl
from config import CLEAN_DATA

FORECAST_DIR = CLEAN_DATA / "forecast"

PRODUCT_CONCEPT = "product_concept"
MAIN_CATEGORY = "main_category"

def _on_sale(fact_availability, fact_sales, dim_product, level_col):
    """(date, level) when at least one EAN is in stock OR at least one sale happened at the level.
    (We cannot simply use fact_availability because some EANs are not in fact_availability but are sold anyway and start_stock = 0 but sales still do happen)
    """
    lvl = dim_product.select("ean_code", level_col)
    from_stock = (fact_availability.filter(pl.col("on_sale"))
                  .join(lvl, on="ean_code").select("date", level_col))
    from_sales = fact_sales.join(lvl, on="ean_code").select("date", level_col)
    return pl.concat([from_stock, from_sales]).unique()

def build_pp_day_panel(fact_sales: pl.DataFrame, dim_pp: pl.DataFrame) -> pl.DataFrame:
    """One line per PP and date in the sales period.
    Columns: pickup_point, date, units, is_open.
    is_open = False when no pickup point in the city sold anything that day.

    Needed formats:
    fact_sales = (date, pickup_point, units)
    dim_pp = (pickup_point (int))
    """

    # Create a complete calendar of days, with a column indicating whether pickup points were open or not (we need this to avoid training on days when pickup points are closed)
    start, end = fact_sales["date"].min(), fact_sales["date"].max()
    cal = pl.DataFrame({"date": pl.date_range(start, end, "1d", eager=True)}) # Make a table with absolutly all dates
    city = fact_sales.group_by("date").agg(pl.col("units").sum().alias("city_units")) # For each date, sum the units sold in all pickup points.
    cal = (cal.join(city, on="date", how="left")
              .with_columns((pl.col("city_units").fill_null(0) > 0).alias("is_open")).drop("city_units")) # If city_units is null, is_open = False, else True.

    # Compute the first sale date for each pickup point (because some PP opened later than others). PP stay open forever after their first sale.
    first_sales = (
        fact_sales
        .filter(pl.col("units") > 0)
        .group_by("pickup_point")
        .agg(pl.col("date").min().alias("first_sale_date"))
    )

    # Create a grid of (pickup_point, date) for each pickup point and each date after its first sale date.
    grid = (
        dim_pp.select("pickup_point").unique()
        .join(first_sales, on="pickup_point", how="inner")
        .join(cal, how="cross")
        .filter(pl.col("date") >= pl.col("first_sale_date"))
        .drop("first_sale_date")
    )

    sales = fact_sales.group_by("date", "pickup_point").agg(pl.col("units").sum())
    
    return (grid.join(sales, on=["date", "pickup_point"], how="left")
                .with_columns(pl.col("units").fill_null(0))
                .sort("pickup_point", "date"))


def build_pp_level_panel(fact_sales, fact_availability, dim_product, pp_day, level_col: str) -> pl.DataFrame:
    """pickup_point x level x date, for day when pickup_point is open AND level is on sale (city scale).
    level_col : "main_category" or "product_concept".
    A 0 in units means that the level was on sale but not sold on that day (in this pickup point).

    Needed formats:
    fact_sales = (date, pickup_point, ean_code, units)
    fact_availability = (date, ean_code, on_sale)
    dim_product = (ean_code, main_category, product_concept)
    """

    # Create a table of (date, level) when at least one EAN of this level is on sale (in any pickup point)
    on_sale = _on_sale(fact_availability, fact_sales, dim_product, level_col)

    # Create (pickup_point, date, level) only for date when the pickup point is open AND the level is on sale.
    grid = (pp_day.filter(pl.col("is_open")).select("pickup_point", "date")
            .join(on_sale, on="date"))
    
    # Create (pickup_point, date, level, units) (if units = 0, it is not shown yet)
    sales = (fact_sales.join(dim_product.select("ean_code", level_col), on="ean_code")
             .group_by("date", "pickup_point", level_col).agg(pl.col("units").sum()))

    # It's the same as sales but lines with units = 0 are added (for days when the pickup point was open but the level was not sold)
    return (grid.join(sales, on=["date", "pickup_point", level_col], how="left")
                .with_columns(pl.col("units").fill_null(0)).sort("pickup_point", level_col, "date"))


def build_city_level_panel(fact_sales, fact_availability, dim_product, level_col: str) -> pl.DataFrame:
    """(date, level, units) on a city scale. (all the pickup points together)
    A 0 in units means that the level was on sale but not sold on that day (in any pickup point)."""

    # Keep only the days when at least one pickup point was open (i.e. at least one pickup point sold something)
    cal_open = fact_sales.group_by("date").agg(pl.col("units").sum().alias("c")).filter(pl.col("c") > 0).select("date")

    # Create a table of (date, level) when, for a date, at least one EAN of this level is on sale (in any pickup point) or sold.
    grid = _on_sale(fact_availability, fact_sales, dim_product, level_col).join(cal_open, on="date")

    # Create (date, level, units) (if units = 0, it is not shown yet)
    sales = (fact_sales.join(dim_product.select("ean_code", level_col), on="ean_code")
             .group_by("date", level_col).agg(pl.col("units").sum()))

    # Join (date, level, units) with (date (all dates !), level) to create a table with (date, level, units) where units = 0 if the level was not sold on that day (but was on sale) 
    return grid.join(sales, on=["date", level_col], how="left").with_columns(pl.col("units").fill_null(0)).sort(level_col, "date")


def allocation_shares(fact_sales, dim_product, level_col: str, window_days: int = 28) -> pl.DataFrame:
    """(pickup_point, level, pp_share). pp_share = % of total sales made by a pickup point in the last 'window_days' days.
    level_col : "main_category" or "product_concept"
    window_days : number of days to consider for the allocation by default 4 weeks.
    """

    # Filter the fact_sales table to keep only the last 'windows_days'
    last = fact_sales["date"].max()
    recent = fact_sales.filter(pl.col("date") > last - pl.duration(days=window_days))

    # Create a table with (pickup_point, level, units) for the last 'window_days' days. Counts how many units of each level got sold at a pickup point.
    s = (recent.join(dim_product.select("ean_code", level_col), on="ean_code")
               .group_by("pickup_point", level_col).agg(pl.col("units").sum()))

    # For each level, compute the share of each pickup point.
    return s.with_columns((pl.col("units") / pl.col("units").sum().over(level_col)).alias("pp_share")).drop("units")



# Easier to call 
def build_pp_category_panel(fs, fa, prod, pp_day): return build_pp_level_panel(fs, fa, prod, pp_day, "main_category")
def build_pp_concept_panel(fs, fa, prod, pp_day):  return build_pp_level_panel(fs, fa, prod, pp_day, "product_concept")


def filter_fact_sales_to_availability(
    fact_sales: pl.DataFrame,
    fact_availability: pl.DataFrame,
) -> pl.DataFrame:
    """Keep sales only through the last date with availability data."""
    return fact_sales.filter(pl.col("date") <= fact_availability["date"].max())


def prepare_dim_product_for_panels(dim_product: pl.DataFrame) -> pl.DataFrame:
    """Replace missing categories so they can be included in category panels."""
    return dim_product.with_columns(pl.col("main_category").fill_null("Unknown"))


def build_forecast_panels(fs, pp, fa, prod):
    fs = filter_fact_sales_to_availability(fs, fa) # We need to remove last date because fact_sales goes 1 day further than fact_availability so it creates inconsistences.
    prod = prepare_dim_product_for_panels(prod) # Some products have no main_category, we replace it by "Unknown" to avoid problems when grouping by main_category.

    panel = build_pp_day_panel(fs, pp)
    cat = build_pp_category_panel(fs, fa, prod, panel)
    con = build_pp_concept_panel(fs, fa, prod, panel)
    city_con = build_city_level_panel(fs, fa, prod, "product_concept")
    shares = allocation_shares(fs, prod, "product_concept")

    return panel, cat, con, city_con, shares, fs, prod



if __name__ == "__main__":
    fs, pp = pl.read_parquet(FORECAST_DIR / "fact_sales.parquet"), pl.read_parquet(FORECAST_DIR / "dim_pickup_point.parquet")
    fa, prod = pl.read_parquet(FORECAST_DIR / "fact_availability.parquet"), pl.read_parquet(FORECAST_DIR / "dim_product.parquet")

    panel, cat, con, city_con, shares, fs, prod = build_forecast_panels(fs, pp, fa, prod)
    print("Pickup point x date:", panel.shape, "| pickup point x category:", cat.shape, "| pickup point x concept:", con.shape, "| city x concept:", city_con.shape)
    print("\nPickup point x concept (sample):"); print(con.filter(pl.col("product_concept") == "mozzarella").head(5))
    print("\nPickup-point shares for 'mozzarella':"); print(shares.filter(pl.col("product_concept") == "mozzarella"))

    # Make sure there are no duplicates or removed units.
    for p in (panel, cat, con):
        assert p.drop("units", strict=False).is_duplicated().sum() == 0
    assert panel["units"].sum() == fs["units"].sum()


    print("fact_sales units:", fs["units"].sum())
    print("concept panel units:", con["units"].sum())
    print("category panel units:", cat["units"].sum())


    assert con["units"].sum() == fs["units"].sum() == cat["units"].sum(), "Units were lost (did an EAN sell on a day when it was not on sale?)"
    assert city_con["units"].sum() == fs["units"].sum()
    assert abs(shares.group_by("product_concept").agg(pl.col("pp_share").sum())["pp_share"] - 1).max() < 1e-9
    print("\nOK: no duplicates, all units preserved, and pickup-point shares sum to 100% per concept")