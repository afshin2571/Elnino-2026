# ============================================================
# GLOBAL EL NINO 2026 — DETRENDING & ROLE OF GLOBAL WARMING
# Remove long-term linear trend and compare raw vs detrended anomalies
# ============================================================

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import linregress

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------
PROJECT = Path(r"C:\Users\AFAMI2\OneDrive - Université Laval\Desktop\Super El Nino 2026")
ERA5_DIR = PROJECT / "ERA5"
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Detrending_Analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIABLES = {
    "t2m":  {"file": "temperature.grib", "var": "t2m", "accum": False},
    "z500": {"file": "Geopotential_500_hPa.grib", "var": "z", "accum": False},
    "tp":   {"file": "precipitation.grib", "var": "tp", "accum": True},
}

SEASONS = {
    "JJA": [6, 7, 8],
    "JAS": [7, 8, 9]
}

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def weighted_global_mean(da):
    lat_name = "lat" if "lat" in da.dims else "latitude"
    lon_name = "lon" if "lon" in da.dims else "longitude"
    weights = np.cos(np.deg2rad(da[lat_name]))
    return da.weighted(weights).mean(dim=(lat_name, lon_name))

def load_monthly(var_info):
    path = ERA5_DIR / var_info["file"]
    print(f"  Loading {path.name} ...")
    ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    da = ds[var_info["var"]] if var_info["var"] in ds else list(ds.data_vars.values())[0]

    rename = {}
    if "latitude" in da.dims: rename["latitude"] = "lat"
    if "longitude" in da.dims: rename["longitude"] = "lon"
    if "valid_time" in da.coords and "time" not in da.dims:
        rename["valid_time"] = "time"
    if rename:
        da = da.rename(rename)

    times = pd.to_datetime(da.time.values)
    months = pd.PeriodIndex(times, freq="M")
    da = da.assign_coords(month=("time", months)).swap_dims({"time": "month"})
    da = da.drop_vars("time", errors="ignore")

    if var_info["accum"]:
        da = da.groupby("month").sum(min_count=1)
    else:
        da = da.groupby("month").mean()

    ds.close()
    return da.sortby("month")

def compute_monthly_anomaly(da, baseline=(1991, 2020)):
    month_idx = pd.PeriodIndex(da.month.values, freq="M")
    years = month_idx.year
    cal_month = month_idx.month
    da = da.assign_coords(calendar_month=("month", cal_month), year=("month", years))
    baseline_da = da.isel(month=(years >= baseline[0]) & (years <= baseline[1]))
    clim = baseline_da.groupby("calendar_month").mean("month")
    anom = da.groupby("calendar_month") - clim
    return anom.drop_vars("calendar_month", errors="ignore")

def detrend_series(series):
    """Remove linear trend from a pandas Series (index = year)."""
    y = series.dropna()
    if len(y) < 10:
        return series * np.nan
    x = y.index.values.astype(float)
    slope, intercept, _, _, _ = linregress(x, y.values)
    trend = intercept + slope * series.index.values.astype(float)
    return series - trend

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
records = []

for var_name, var_info in VARIABLES.items():
    print(f"\n{'='*60}")
    print(f"Variable: {var_name.upper()}")

    da = load_monthly(var_info)
    anom = compute_monthly_anomaly(da)          # anomaly relative to 1991-2020
    gmean = weighted_global_mean(anom)

    # Convert to DataFrame
    s = pd.Series(gmean.values, index=pd.PeriodIndex(gmean.month.values, freq="M"))
    df = s.to_frame("anom")
    df["year"] = df.index.year
    df["month"] = df.index.month

    for season_name, months in SEASONS.items():
        print(f"  Season: {season_name}")
        sub = df[df["month"].isin(months)]
        seas = sub.groupby("year")["anom"].mean().sort_index()

        # Detrended version
        seas_dt = detrend_series(seas)

        # Values for 2026
        raw_2026 = seas.get(2026, np.nan)
        dt_2026 = seas_dt.get(2026, np.nan)

        # Historical percentiles (1991-2020)
        hist = seas[(seas.index >= 1991) & (seas.index <= 2020)]
        hist_dt = seas_dt[(seas_dt.index >= 1991) & (seas_dt.index <= 2020)]

        perc_raw = (hist < raw_2026).mean() * 100 if len(hist) > 0 else np.nan
        perc_dt  = (hist_dt < dt_2026).mean() * 100 if len(hist_dt) > 0 else np.nan

        # Contribution of trend (approximate)
        trend_contribution = raw_2026 - dt_2026 if pd.notna(raw_2026) and pd.notna(dt_2026) else np.nan

        records.append({
            "variable": var_name,
            "season": season_name,
            "raw_anomaly_2026": raw_2026,
            "detrended_anomaly_2026": dt_2026,
            "trend_contribution": trend_contribution,
            "percentile_raw": perc_raw,
            "percentile_detrended": perc_dt
        })

        print(f"    Raw 2026: {raw_2026:.4f} (percentile {perc_raw:.1f})")
        print(f"    Detrended 2026: {dt_2026:.4f} (percentile {perc_dt:.1f})")
        print(f"    Trend contribution: {trend_contribution:.4f}")

# Save
result = pd.DataFrame(records)
out_file = OUT_DIR / "Detrending_GlobalWarming_Contribution.xlsx"
result.to_excel(out_file, index=False)

print(f"\nSaved: {out_file}")
print("\nColumns:")
print("  • raw_anomaly_2026          → anomaly without detrending")
print("  • detrended_anomaly_2026    → anomaly after removing long-term trend")
print("  • trend_contribution        → approximate contribution of global warming trend")
print("  • percentile_raw / _detrended")
