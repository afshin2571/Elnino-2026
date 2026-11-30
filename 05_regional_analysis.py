# ============================================================
# GLOBAL EL NINO 2026 — REGIONAL SPATIAL ANALYSIS
# Key regions for physical interpretation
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
INDEX_FILE = PROJECT / "Climate_Indices_Monthly_Harmonized.xlsx"
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Regional_Analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# REGIONS (lon in 0-360 or -180-180 depending on data)
# ------------------------------------------------------------
REGIONS = {
    "Nino34":          {"lat": slice(5, -5),   "lon": slice(190, 240)},   # 170W-120W
    "Maritime_Continent": {"lat": slice(10, -10), "lon": slice(90, 150)},
    "Amazon":          {"lat": slice(5, -15),  "lon": slice(280, 310)},  # 80W-50W
    "Sahel":           {"lat": slice(20, 10),  "lon": slice(340, 10)},   # crosses 0
    "Southern_US":     {"lat": slice(40, 20),  "lon": slice(240, 280)}, # 120W-80W
    "East_Asia":       {"lat": slice(40, 20),  "lon": slice(100, 140)},
}

VARIABLES = {
    "tp":  {"file": "precipitation.grib", "var": "tp",  "accum": True},
    "t2m": {"file": "temperature.grib",   "var": "t2m", "accum": False},
    "z500":{"file": "Geopotential_500_hPa.grib", "var": "z", "accum": False},
}

SEASONS = {
    "JJA": [6, 7, 8],
    "JAS": [7, 8, 9]
}

# ------------------------------------------------------------
# LOAD NINO3.4
# ------------------------------------------------------------
idx = pd.read_excel(INDEX_FILE)
idx["date"] = pd.to_datetime(idx["date"])
idx["month"] = idx["date"].dt.to_period("M")
nino = idx.drop_duplicates("month").set_index("month")["nino34"]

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

    # Make lon 0-360 if needed
    if da.lon.min() < 0:
        da = da.assign_coords(lon=(da.lon % 360)).sortby("lon")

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


def monthly_anomalies(da):
    month_idx = pd.PeriodIndex(da.month.values, freq="M")
    years = month_idx.year
    cal_month = month_idx.month
    da = da.assign_coords(calendar_month=("month", cal_month))
    baseline = da.isel(month=(years >= 1991) & (years <= 2020))
    clim = baseline.groupby("calendar_month").mean("month")
    anom = da.groupby("calendar_month") - clim
    return anom.drop_vars("calendar_month", errors="ignore")


def regional_mean(da, region):
    """Robust regional average with cosine weighting."""
    lat_slice = region["lat"]
    lon_slice = region["lon"]

    # Handle Sahel that crosses 0°
    if lon_slice.start > lon_slice.stop:  # crosses Greenwich
        da_reg = da.sel(lat=lat_slice)
        da_reg = xr.concat([
            da_reg.sel(lon=slice(lon_slice.start, 360)),
            da_reg.sel(lon=slice(0, lon_slice.stop))
        ], dim="lon")
    else:
        da_reg = da.sel(lat=lat_slice, lon=lon_slice)

    weights = np.cos(np.deg2rad(da_reg.lat))
    return da_reg.weighted(weights).mean(dim=("lat", "lon"))


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
all_records = []

for var_name, var_info in VARIABLES.items():
    print(f"\n{'='*60}")
    print(f"Variable: {var_name.upper()}")
    da = load_monthly(var_info)
    anom = monthly_anomalies(da)

    for season_name, months in SEASONS.items():
        print(f"  Season {season_name}")

        # Seasonal mean of anomalies
        month_idx = pd.PeriodIndex(anom.month.values, freq="M")
        mask = np.isin(month_idx.month, months)
        da_seas = anom.isel(month=mask)
        years = pd.PeriodIndex(da_seas.month.values, freq="M").year
        da_seas = da_seas.assign_coords(year=("month", years))
        seas_anom = da_seas.groupby("year").mean("month")

        # Nino3.4 seasonal
        nino_df = nino.reset_index()
        nino_df["year"] = nino_df["month"].dt.year
        nino_df["mon"] = nino_df["month"].dt.month
        nino_seas = nino_df[nino_df["mon"].isin(months)].groupby("year")["nino34"].mean()

        for reg_name, reg in REGIONS.items():
            try:
                reg_ts = regional_mean(seas_anom, reg)
                common = sorted(set(reg_ts.year.values) & set(nino_seas.index))
                if len(common) < 15:
                    continue

                y = reg_ts.sel(year=common).values
                x = nino_seas.loc[common].values
                r, p = pearsonr(x, y)

                # 2026 value
                val_2026 = reg_ts.sel(year=2026).item() if 2026 in reg_ts.year else np.nan

                all_records.append({
                    "variable": var_name,
                    "season": season_name,
                    "region": reg_name,
                    "corr_nino34": r,
                    "pval": p,
                    "anomaly_2026": val_2026,
                    "n_years": len(common)
                })
                print(f"    {reg_name}: r={r:.3f}, 2026 anom={val_2026:.4f}")
            except Exception as e:
                print(f"    {reg_name}: failed ({e})")

# Save
df = pd.DataFrame(all_records)
out_file = OUT_DIR / "Regional_Analysis_JJA_JAS.xlsx"
df.to_excel(out_file, index=False)
print(f"\nSaved: {out_file}")
