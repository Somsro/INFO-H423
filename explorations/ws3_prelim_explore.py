import sys
from pathlib import Path

import polars as pl
import plotly.express as px
from statsmodels.tsa.seasonal import STL
from statsmodels.graphics.tsaplots import plot_acf

sys.path.append("../src")
from config import CLEAN_DATA

EXPLORATIONS_DIR = Path(__file__).resolve().parent
FORECAST_DIR = CLEAN_DATA / "forecast"

sales = pl.read_parquet(FORECAST_DIR / "fact_sales.parquet")

# How much unit sold per day across all pickup points.
## Helps to understand the overall trend of sales for a specific day or holidays.

city = (sales.group_by("date").agg(pl.col("units").sum())
             .sort("date")
             .with_columns(pl.col("units").rolling_mean(7).alias("Average over 7 days")))
fig = px.line(city, x="date", y=["units", "Average over 7 days"])
fig.update_xaxes(tickformat="%b %d")
fig.update_yaxes(title="Units sold")
fig.write_html(EXPLORATIONS_DIR / "ws3_daily_sales.html")

# Average units sold per weekday across all pickup points.
wd = (city.with_columns(pl.col("date").dt.weekday().alias("wd"))
          .group_by("wd").agg(pl.col("units").mean()).sort("wd"))
fig = px.bar(wd, x="wd", y="units")
fig.write_html(EXPLORATIONS_DIR / "ws3_sales_by_weekday.html")

# Seasonal-Trend decomposition using STL
res = STL(city["units"].to_numpy(), period=7).fit()
stl_fig = res.plot()
stl_fig.savefig(
    EXPLORATIONS_DIR / "ws3_sales_stl_decomposition.png",
    bbox_inches="tight",
)

# Autocorrelation function (ACF)
acf_fig = plot_acf(city["units"].to_numpy(), lags=31) #Lag 31 to see if there is a monthly pattern in the data.
acf_fig.savefig(EXPLORATIONS_DIR / "ws3_sales_autocorrelation.png", bbox_inches="tight")