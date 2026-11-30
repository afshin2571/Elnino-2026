# ============================================================
# GLOBAL EL NINO 2026 — SENSITIVITY TO BASELINE PERIOD
# Compare anomalies using 1991-2020 vs 1981-2010 baselines
# ============================================================

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------
PROJECT = Path(r"C:\Users\AFAMI2\OneDrive - Université Laval\Desktop\Super El Nino 2026")
ERA5_DIR = PROJECT / "ERA5"
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Sensitivity_Analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIABLES = {
    "tp":  {"file": "precipitation.grib", "var": "tp",  "accum": True},
    "t2m": {"file": "temperature.grib",   "var": "t2m", "accum": False},
    "z500":{"file": "Geopotential_500_hPa.grib", "var": "z", "accum": False},
}

BASELINES = {
    "1991-2020": (1991, 2020),
    "1981-2010": (1981, 2010),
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
    weights = np.cos(np.deg2rad(da[lat_name]))
    return da.weighted(weights).mean(dim=(lat_name, "lon" if "lon" in da.dims else "longitude"))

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

def compute_global_anom(da, baseline_years):
    month_idx = pd.PeriodIndex(da.month.values, freq="M")
    years = month_idx.year
    cal_month = month_idx.month

    da = da.assign_coords(calendar_month=("month", cal_month), year=("month", years))
    baseline = da.isel(month=(years >= baseline_years[0]) & (years <= baseline_years[1]))
    clim = baseline.groupby("calendar_month").mean("month")
    anom = da.groupby("calendar_month") - clim
    gmean = weighted_global_mean(anom)
    return gmean

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
records = []

for var_name, var_info in VARIABLES.items():
    print(f"\n{'='*60}")
    print(f"Variable: {var_name.upper()}")
    da = load_monthly(var_info)

    for base_name, base_years in BASELINES.items():
        print(f"  Baseline: {base_name}")
        gmean_anom = compute_global_anom(da, base_years)

        # Convert to DataFrame
        s = pd.Series(gmean_anom.values, index=pd.PeriodIndex(gmean_anom.month.values, freq="M"))
        s = s.to_frame("anom")
        s["year"] = s.index.year
        s["month"] = s.index.month

        for season_name, months in SEASONS.items():
            sub = s[s["month"].isin(months)]
            seas = sub.groupby("year")["anom"].mean()

            val_2026 = seas.get(2026, np.nan)
            hist = seas[(seas.index >= 1991) & (seas.index <= 2020)]
            percentile = (hist < val_2026).mean() * 100 if len(hist) > 0 else np.nan

            records.append({
                "variable": var_name,
                "baseline": base_name,
                "season": season_name,
                "anomaly_2026": val_2026,
                "percentile_vs_1991_2020": percentile,
                "mean_1991_2020": hist.mean() if len(hist) > 0 else np.nan
            })

# Save results
df = pd.DataFrame(records)

# Difference between baselines
pivot = df.pivot_table(
    index=["variable", "season"],
    columns="baseline",
    values="anomaly_2026"
).reset_index()
pivot["diff_1991_2020_minus_1981_2010"] = pivot["1991-2020"] - pivot["1981-2010"]

out_file = OUT_DIR / "Sensitivity_Baseline_Period.xlsx"
with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="All_Results", index=False)
    pivot.to_excel(writer, sheet_name="Baseline_Difference", index=False)

print(f"\nSaved: {out_file}")
print("Sheets: All_Results | Baseline_Difference")
