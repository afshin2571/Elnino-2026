# ============================================================
# GLOBAL EL NINO 2026 — SPATIAL PATTERN COMPARISON
# Compare 2026 JJA/JAS anomaly patterns with 1982, 1997, 2015
# ============================================================

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------
PROJECT = Path(r"C:\Users\AFAMI2\OneDrive - Université Laval\Desktop\Super El Nino 2026")
ERA5_DIR = PROJECT / "ERA5"
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Spatial_Pattern_Comparison")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIABLES = {
    "t2m":  {"file": "temperature.grib", "var": "t2m", "accum": False},
    "z500": {"file": "Geopotential_500_hPa.grib", "var": "z", "accum": False},
    "tp":   {"file": "precipitation.grib", "var": "tp", "accum": True},
}

EVENTS = {
    "1982": 1982,
    "1997": 1997,
    "2015": 2015,
    "2026": 2026
}

SEASONS = {
    "JJA": [6, 7, 8],
    "JAS": [7, 8, 9]
}

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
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

def compute_anomaly(da, baseline=(1991, 2020)):
    month_idx = pd.PeriodIndex(da.month.values, freq="M")
    years = month_idx.year
    cal_month = month_idx.month
    da = da.assign_coords(calendar_month=("month", cal_month), year=("month", years))
    baseline_da = da.isel(month=(years >= baseline[0]) & (years <= baseline[1]))
    clim = baseline_da.groupby("calendar_month").mean("month")
    anom = da.groupby("calendar_month") - clim
    return anom.drop_vars("calendar_month", errors="ignore")

def seasonal_anomaly_map(anom, year, months):
    month_idx = pd.PeriodIndex(anom.month.values, freq="M")
    mask = (month_idx.year == year) & np.isin(month_idx.month, months)
    if mask.sum() == 0:
        return None
    return anom.isel(month=mask).mean("month")

def pattern_correlation(map1, map2):
    """Cosine-weighted pattern correlation between two 2D maps."""
    # Align
    map1, map2 = xr.align(map1, map2, join="inner")
    weights = np.cos(np.deg2rad(map1.lat))
    w = weights / weights.mean()

    a = map1.values.flatten()
    b = map2.values.flatten()
    w = np.repeat(w.values[:, np.newaxis], map1.sizes["lon"], axis=1).flatten()

    valid = np.isfinite(a) & np.isfinite(b)
    a, b, w = a[valid], b[valid], w[valid]
    if len(a) < 100:
        return np.nan

    # Weighted correlation
    a_mean = np.average(a, weights=w)
    b_mean = np.average(b, weights=w)
    cov = np.average((a - a_mean) * (b - b_mean), weights=w)
    std_a = np.sqrt(np.average((a - a_mean)**2, weights=w))
    std_b = np.sqrt(np.average((b - b_mean)**2, weights=w))
    return cov / (std_a * std_b)

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
results = []

for var_name, var_info in VARIABLES.items():
    print(f"\n{'='*60}")
    print(f"Variable: {var_name.upper()}")

    da = load_monthly(var_info)
    anom = compute_anomaly(da)

    for season_name, months in SEASONS.items():
        print(f"  Season: {season_name}")

        # Get maps for each event
        maps = {}
        for event_name, year in EVENTS.items():
            m = seasonal_anomaly_map(anom, year, months)
            if m is not None:
                maps[event_name] = m
                # Save the map for later figure use
                m.name = f"{var_name}_{season_name}_{event_name}"
                m.rio.write_crs("EPSG:4326", inplace=True)
                m.rio.to_raster(OUT_DIR / f"{var_name}_{season_name}_{event_name}_anomaly.tif")

        # Pattern correlation of 2026 vs each historical event
        if "2026" in maps:
            for hist in ["1982", "1997", "2015"]:
                if hist in maps:
                    r = pattern_correlation(maps["2026"], maps[hist])
                    results.append({
                        "variable": var_name,
                        "season": season_name,
                        "comparison": f"2026_vs_{hist}",
                        "pattern_correlation": r
                    })
                    print(f"    Pattern corr 2026 vs {hist}: {r:.3f}")

# Save summary
df = pd.DataFrame(results)
out_xlsx = OUT_DIR / "Spatial_Pattern_Correlations.xlsx"
df.to_excel(out_xlsx, index=False)

print(f"\nSaved summary: {out_xlsx}")
print(f"Anomaly maps saved in: {OUT_DIR}")
