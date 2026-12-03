import polars as pl
from ..config import CLEAN_DATA

PRODUCT_CONCEPT = "product_concept"
MAIN_CATEGORY = "main_category"

def _on_sale(fact_availability, dim_product, level_col):
    """(date, level) when at least one EAN of this level (level = main_category or product_concept) is on sale."""
    return (fact_availability.filter(pl.col("on_sale")) # Only keep the lines where on_sale = True
            .join(dim_product.select("ean_code", level_col), on="ean_code")
            .select("date", level_col).unique())



def build_pp_day_panel(fact_sales: pl.DataFrame, dim_pp: pl.DataFrame) -> pl.DataFrame:
    """One line per PP and per day it was active.
    Columns : pickup_point, date, units, revenue, n_lines, is_open.
    is_open = False when the whole city (= all pickup points) did not sell anything."""

    # Create a complete calendar of days, with a column indicating whether pickup points were open or not (we need this to avoid training on days when pickup points are closed)
    start, end = fact_sales["date"].min(), fact_sales["date"].max()
    cal = pl.DataFrame({"date": pl.date_range(start, end, "1d", eager=True)}) # Make a table with absolutly all dates
    city = fact_sales.group_by("date").agg(pl.col("units").sum().alias("city_units")) # For each date, sum the units sold in all pickup points.
    cal = (cal.join(city, on="date", how="left")
              .with_columns((pl.col("city_units").fill_null(0) > 0).alias("is_open")).drop("city_units")) # If city_units is null, is_open = False, else True.

    # Create a line for each pickup point and each day they were active (between first_active_date and last_active_date) with a column is_open.
    grid = (dim_pp.select("pickup_point", "first_active_date", "last_active_date")
            .join(cal, how="cross") # Each pickup point x each date in calendar
            .filter((pl.col("date") >= pl.col("first_active_date"))
                    & (pl.col("last_active_date").is_null() | (pl.col("date") <= pl.col("last_active_date"))))  # Keep only the lines where the pickup point was indeed open
            .drop("first_active_date", "last_active_date"))

    sales = fact_sales.group_by("date", "pickup_point").agg(
        pl.col("units").sum(), pl.col("revenue").sum(), pl.col("n_lines").sum())
    
    return (grid.join(sales, on=["date", "pickup_point"], how="left")
                .with_columns(pl.col("units", "revenue", "n_lines").fill_null(0)) # Debatable if we should add revenue & n_lines
                .sort("pickup_point", "date"))


def build_pp_level_panel(fact_sales, fact_availability, dim_product, pp_day, level_col: str) -> pl.DataFrame:
    """pickup_point x level x date, for day when pickup_point is open AND level is on sale (city scale).
    level_col : "main_category" or "product_concept".
    A 0 in units means that the level was on sale but not sold on that day (in this pickup point).
    """

    # Create a table of (date, level) when at least one EAN of this level is on sale (in any pickup point)
    on_sale = _on_sale(fact_availability, dim_product, level_col)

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

    # Create a table of (date, level) when at least one EAN of this level is on sale (in any pickup point)
    grid = _on_sale(fact_availability, dim_product, level_col).join(cal_open, on="date")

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


if __name__ == "__main__":
    fs, pp = pl.read_parquet(CLEAN_DATA / "fact_sales.parquet"), pl.read_parquet(CLEAN_DATA / "dim_pickup_point.parquet")
    fa, prod = pl.read_parquet(CLEAN_DATA / "fact_availability.parquet"), pl.read_parquet(CLEAN_DATA / "dim_product.parquet")

    panel = build_pp_day_panel(fs, pp)
    cat = build_pp_category_panel(fs, fa, prod, panel)
    con = build_pp_concept_panel(fs, fa, prod, panel)
    city_con = build_city_level_panel(fs, fa, prod, "product_concept")
    shares = allocation_shares(fs, prod, "product_concept")
    print("PP x jour:", panel.shape, "| PP x catégorie:", cat.shape, "| PP x concept:", con.shape, "| ville x concept:", city_con.shape)
    print("\nPP x concept (extrait) :"); print(con.filter(pl.col("product_concept") == "mozzarella").head(5))
    print("\nParts PP pour 'mozzarella' :"); print(shares.filter(pl.col("product_concept") == "mozzarella"))

    # Controls (useful in dagster or not ?)
    for p in (panel, cat, con):
        assert p.drop("units", "revenue", "n_lines", strict=False).is_duplicated().sum() == 0
    assert panel["units"].sum() == fs["units"].sum()
    assert con["units"].sum() == fs["units"].sum() == cat["units"].sum(), "unités perdues (EAN vendu un jour où il est hors vente ?)"
    assert city_con["units"].sum() == fs["units"].sum()
    assert abs(shares.group_by("product_concept").agg(pl.col("pp_share").sum())["pp_share"] - 1).max() < 1e-9
    print("\nOK : pas de doublons, unités conservées, parts de PP = 100 % par concept")