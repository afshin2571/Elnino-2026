# ============================================================
# GLOBAL EL NINO 2026 — SEASONAL GLOBAL-MEAN STATISTICS
# Seasons: AMJ, MJJ, JJA, JAS
# Fixed: PeriodIndex + September supplement handling
# ============================================================

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------
PROJECT = Path(
    r"C:\Users\AFAMI2\OneDrive - Université Laval"
    r"\Desktop\Super El Nino 2026"
)
ERA5_DIR = PROJECT / "ERA5"
INDEX_FILE = PROJECT / "Climate_Indices_Monthly_Harmonized.xlsx"

OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUT_DIR / "Global_ElNino_2026_Seasonal_Statistics.xlsx"

# ------------------------------------------------------------
# 2. SEASONS & VARIABLES
# ------------------------------------------------------------
SEASONS = {
    "AMJ": [4, 5, 6],
    "MJJ": [5, 6, 7],
    "JJA": [6, 7, 8],
    "JAS": [7, 8, 9]
}

MAIN_FILES = {
    "z500": ("Geopotential_500_hPa.grib", "z", False),
    "msl":  ("Mean_sea_level_pressure.grib", "msl", False),
    "t2m":  ("temperature.grib", "t2m", False),
    "u250": ("U_component_of_wind.grib", None, False),
    "v250": ("V_component_of_wind.grib", None, False),
    "swvl1":("Volumetric_soil_water_layer_1.grib", None, False),
    "tp":   ("precipitation.grib", "tp", True),
    "sro":  ("Surface_runoff.grib", "sro", True),
}

SUPPLEMENT = {
    "tp": "precipitation_sep_2026.grib",
    "sro": "Surface_runoff_sep_2026.grib"
}

INDEX_COLUMNS = ["AAO", "AO", "DMI", "NAO", "PDO", "PNA", "nino34"]

# ------------------------------------------------------------
# 3. LOAD CLIMATE INDICES
# ------------------------------------------------------------
indices = pd.read_excel(INDEX_FILE)
indices["date"] = pd.to_datetime(indices["date"])
indices["month"] = indices["date"].dt.to_period("M")
indices = indices.drop_duplicates("month", keep="last").set_index("month")

print("Climate indices loaded.")

# ------------------------------------------------------------
# 4. Weighted global mean
# ------------------------------------------------------------
def weighted_global_mean(da):
    lat_name = "lat" if "lat" in da.dims else "latitude"
    lon_name = "lon" if "lon" in da.dims else "longitude"
    weights = np.cos(np.deg2rad(da[lat_name]))
    return da.weighted(weights).mean(dim=(lat_name, lon_name))

# ------------------------------------------------------------
# 5. Load one variable → monthly global mean as pandas Series
# ------------------------------------------------------------
def load_monthly_global(var_code, filename, varname, is_accum):
    path = ERA5_DIR / filename
    print(f"  Loading {filename} ...")

    ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})

    if varname and varname in ds:
        da = ds[varname]
    else:
        da = list(ds.data_vars.values())[0]

    # Standardize coordinates
    rename = {}
    if "latitude" in da.dims: rename["latitude"] = "lat"
    if "longitude" in da.dims: rename["longitude"] = "lon"
    if "valid_time" in da.coords and "time" not in da.dims:
        rename["valid_time"] = "time"
    if rename:
        da = da.rename(rename)

    times = pd.to_datetime(da["time"].values)
    months = pd.PeriodIndex(times, freq="M")
    da = da.assign_coords(month=("time", months)).swap_dims({"time": "month"})
    da = da.drop_vars("time", errors="ignore")

    if is_accum:
        monthly = da.groupby("month").sum(min_count=1)
    else:
        monthly = da.groupby("month").mean()

    gmean = weighted_global_mean(monthly)
    ds.close()

    # Convert to clean pandas Series
    series = pd.Series(gmean.values, index=pd.PeriodIndex(gmean["month"].values, freq="M"))
    series = series[~series.index.duplicated(keep="last")].sort_index()

    # September supplement
    if var_code in SUPPLEMENT:
        supp_path = ERA5_DIR / SUPPLEMENT[var_code]
        if supp_path.exists():
            print(f"    + September supplement")
            ds_s = xr.open_dataset(supp_path, engine="cfgrib", backend_kwargs={"indexpath": ""})
            da_s = ds_s[varname] if varname and varname in ds_s else list(ds_s.data_vars.values())[0]

            if "latitude" in da_s.dims:
                da_s = da_s.rename({"latitude": "lat", "longitude": "lon"})
            for d in list(da_s.dims):
                if d not in ("lat", "lon") and da_s.sizes[d] == 1:
                    da_s = da_s.isel({d: 0})

            val = float(weighted_global_mean(da_s).values)
            september = pd.Period("2026-09", freq="M")
            series[september] = val          # replace or add
            ds_s.close()

    return series.sort_index()

# ------------------------------------------------------------
# 6. Build monthly global means
# ------------------------------------------------------------
print("\nBuilding monthly global means...")
monthly_gmeans = {}
for var, (fname, vname, accum) in MAIN_FILES.items():
    monthly_gmeans[var] = load_monthly_global(var, fname, vname, accum)

# Create DataFrame
df = pd.DataFrame(monthly_gmeans)
df = df.join(indices[INDEX_COLUMNS], how="inner")
df["year"] = df.index.year
df["month_num"] = df.index.month

print(f"Monthly dataframe shape: {df.shape}")

# ------------------------------------------------------------
# 7. Monthly anomalies relative to 1991-2020
# ------------------------------------------------------------
baseline = df[df["year"].between(1991, 2020)]
clim = baseline.groupby("month_num")[list(MAIN_FILES.keys())].mean()

for var in MAIN_FILES:
    df[f"{var}_anom"] = df[var] - df["month_num"].map(clim[var])

# ------------------------------------------------------------
# 8. Seasonal means
# ------------------------------------------------------------
print("\nBuilding seasonal means...")
seasonal_records = []

for season_name, months_list in SEASONS.items():
    sub = df[df["month_num"].isin(months_list)]
    seas = sub.groupby("year").mean(numeric_only=True)
    seas["season"] = season_name
    seas = seas.reset_index()
    seasonal_records.append(seas)

seasonal = pd.concat(seasonal_records, ignore_index=True)

# ------------------------------------------------------------
# 9. Correlations per season
# ------------------------------------------------------------
print("Calculating seasonal correlations...")
corr_rows = []
anom_vars = [f"{v}_anom" for v in MAIN_FILES]

for season_name in SEASONS:
    sub = seasonal[seasonal["season"] == season_name]
    for idx in INDEX_COLUMNS:
        for resp in anom_vars:
            pair = sub[[idx, resp]].dropna()
            n = len(pair)
            r = p = rho = ps = np.nan
            if n >= 12 and pair[idx].nunique() > 1 and pair[resp].nunique() > 1:
                r, p = pearsonr(pair[idx], pair[resp])
                rho, ps = spearmanr(pair[idx], pair[resp])
            corr_rows.append({
                "season": season_name,
                "index": idx,
                "response": resp,
                "n_years": n,
                "pearson_r": r,
                "pearson_p": p,
                "spearman_rho": rho,
                "spearman_p": ps
            })

corr_df = pd.DataFrame(corr_rows)

# FDR by season
corr_df["pearson_FDR_q"] = np.nan
corr_df["spearman_FDR_q"] = np.nan
for season_name in SEASONS:
    mask = corr_df["season"] == season_name
    for pcol, qcol in [("pearson_p", "pearson_FDR_q"), ("spearman_p", "spearman_FDR_q")]:
        valid = mask & corr_df[pcol].notna()
        if valid.any():
            corr_df.loc[valid, qcol] = multipletests(
                corr_df.loc[valid, pcol], method="fdr_bh"
            )[1]

# ------------------------------------------------------------
# 10. 2026 vs Historical
# ------------------------------------------------------------
print("Creating 2026 comparison...")
summary_rows = []
for season_name in SEASONS:
    sub = seasonal[seasonal["season"] == season_name]
    row_2026 = sub[sub["year"] == 2026]
    hist = sub[sub["year"].between(1991, 2020)]

    if row_2026.empty:
        continue
    row_2026 = row_2026.iloc[0]

    for var in anom_vars:
        val2026 = row_2026[var]
        hist_mean = hist[var].mean()
        hist_std = hist[var].std()
        percentile = (hist[var] < val2026).mean() * 100
        summary_rows.append({
            "season": season_name,
            "variable": var,
            "value_2026": val2026,
            "mean_1991_2020": hist_mean,
            "std_1991_2020": hist_std,
            "anomaly_vs_baseline": val2026 - hist_mean,
            "percentile_rank": percentile
        })

summary_df = pd.DataFrame(summary_rows)

# ------------------------------------------------------------
# 11. Save
# ------------------------------------------------------------
print("Saving results...")
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    seasonal.to_excel(writer, sheet_name="Seasonal_Means", index=False)
    corr_df.to_excel(writer, sheet_name="Seasonal_Correlations_FDR", index=False)
    summary_df.to_excel(writer, sheet_name="2026_vs_Historical", index=False)

    nino_corr = corr_df[corr_df["index"] == "nino34"].sort_values(
        ["season", "pearson_r"], ascending=[True, False]
    )
    nino_corr.to_excel(writer, sheet_name="NINO34_Correlations", index=False)

print("\n" + "="*70)
print("SEASONAL GLOBAL-MEAN STATISTICS FINISHED")
print("="*70)
print(f"Output saved to:\n  {OUTPUT_FILE}")
