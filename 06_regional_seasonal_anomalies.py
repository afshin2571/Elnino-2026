# ============================================================
# Regional seasonal anomalies – tp, t2m, z500
# Full time series + boxplots (JJA & JAS)
# Includes September 2026 precipitation supplement
# ============================================================

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# -------------------- Paths --------------------
PROJECT = Path(r"C:\Users\AFAMI2\OneDrive - Université Laval\Desktop\Super El Nino 2026")
ERA5_DIR = PROJECT / "ERA5"
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Regional_Analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# -------------------- Regions (lat_min, lat_max, lon_min, lon_max) --------------------
REGIONS = {
    "Nino34":              (-5, 5, -170, -120),
    "Maritime_Continent":  (-10, 10, 90, 150),
    "Amazon":              (-15, 5, -80, -45),
    "Sahel":               (10, 20, -20, 10),
    "Southern_US":         (25, 40, -120, -80),
    "East_Asia":           (20, 45, 100, 145),
}
REGION_ORDER = list(REGIONS.keys())

# -------------------- Variable files --------------------
VARS = {
    "tp":   {"file": "precipitation.grib",        "name": "tp",  "accum": True},
    "t2m":  {"file": "temperature.grib",          "name": "t2m", "accum": False},
    "z500": {"file": "Geopotential_500_hPa.grib", "name": "z",   "accum": False},
}
SEP_SUPPLEMENT = {
    "tp": ERA5_DIR / "precipitation_sep_2026.grib",
}

# -------------------- Helpers --------------------
def open_grib(path, short_name=None):
    ds = xr.open_dataset(
        path, engine="cfgrib",
        backend_kwargs={"indexpath": "", "errors": "ignore"},
        decode_timedelta=False,
    )
    if short_name and short_name in ds:
        da = ds[short_name]
    else:
        data_vars = [v for v in ds.data_vars if ds[v].ndim >= 2]
        da = ds[data_vars[0]]
    return da

def normalize_lon(da):
    if "longitude" in da.coords:
        lon = da["longitude"]
    elif "lon" in da.coords:
        da = da.rename({"lon": "longitude"})
        lon = da["longitude"]
    else:
        return da
    if float(lon.max()) > 180:
        da = da.assign_coords(
            longitude=(((da["longitude"] + 180) % 360) - 180)
        ).sortby("longitude")
    return da

def monthly_field(da, accum=False):
    if "time" in da.dims:
        pass
    elif "valid_time" in da.dims:
        da = da.rename({"valid_time": "time"})
    else:
        raise ValueError("No time coordinate")

    da = da.sortby("time")
    time_index = pd.to_datetime(da["time"].values)
    periods = pd.PeriodIndex(time_index, freq="M")
    da = da.assign_coords(month=("time", periods))

    if accum:
        out = da.groupby("month").sum(skipna=True)
    else:
        out = da.groupby("month").mean(skipna=True)
    return out

def region_mean(da, lat_min, lat_max, lon_min, lon_max):
    if "latitude" not in da.coords and "lat" in da.coords:
        da = da.rename({"lat": "latitude"})
    if "longitude" not in da.coords and "lon" in da.coords:
        da = da.rename({"lon": "longitude"})

    lat = da["latitude"]
    if float(lat[0]) > float(lat[-1]):
        da = da.sel(latitude=slice(lat_max, lat_min),
                    longitude=slice(lon_min, lon_max))
    else:
        da = da.sel(latitude=slice(lat_min, lat_max),
                    longitude=slice(lon_min, lon_max))

    weights = np.cos(np.deg2rad(da["latitude"]))
    return da.weighted(weights).mean(dim=("latitude", "longitude"), skipna=True)

def seasonal_from_monthly(series, months):
    """series: pandas Series with PeriodIndex (freq=M)."""
    df = series.to_frame(name="val").reset_index()
    col = df.columns[0]
    df["year"] = df[col].apply(
        lambda x: x.year if hasattr(x, "year") else pd.Period(x, freq="M").year
    )
    df["mon"] = df[col].apply(
        lambda x: x.month if hasattr(x, "month") else pd.Period(x, freq="M").month
    )
    df = df[df["mon"].isin(months)]
    return df.groupby("year")["val"].mean()

# -------------------- Main computation --------------------
records = []

for var, meta in VARS.items():
    print(f"\n=== {var.upper()} ===")
    fpath = ERA5_DIR / meta["file"]
    if not fpath.exists():
        print(f"  Missing: {fpath}")
        continue

    print(f"  Loading {fpath.name} ...")
    da = open_grib(fpath, meta["name"])
    da = normalize_lon(da)
    mon = monthly_field(da, accum=meta["accum"])

    # September 2026 supplement field (tp only)
    sep_field = None
    if var == "tp" and SEP_SUPPLEMENT.get("tp") and SEP_SUPPLEMENT["tp"].exists():
        print("  + September 2026 supplement")
        sep_da = open_grib(SEP_SUPPLEMENT["tp"], meta["name"])
        sep_da = normalize_lon(sep_da)
        extra_dims = [d for d in sep_da.dims if d not in ("latitude", "longitude")]
        if extra_dims:
            sep_da = sep_da.mean(dim=extra_dims, skipna=True)
        sep_field = sep_da

    for reg_name, (la1, la2, lo1, lo2) in REGIONS.items():
        print(f"  Region: {reg_name}")
        ts = region_mean(mon, la1, la2, lo1, lo2)

        # Monthly series with Period index
        s = pd.Series(
            np.asarray(ts.values).ravel(),
            index=pd.PeriodIndex(list(ts["month"].values), freq="M"),
        )

        # Replace/insert September 2026 for precipitation
        if sep_field is not None:
            sep_val = float(region_mean(sep_field, la1, la2, lo1, lo2).values)
            s[pd.Period("2026-09", freq="M")] = sep_val
            s = s.sort_index()

        # Monthly climatology 1991–2020 and anomalies
        clim = {}
        for m in range(1, 13):
            vals = s[(s.index.month == m) & (s.index.year >= 1991) & (s.index.year <= 2020)]
            clim[m] = vals.mean() if len(vals) else np.nan

        anom = s.copy()
        for p in anom.index:
            anom[p] = s[p] - clim.get(p.month, np.nan)

        for season_name, months in [("JJA", [6, 7, 8]), ("JAS", [7, 8, 9])]:
            seas = seasonal_from_monthly(anom, months)
            for year, val in seas.items():
                records.append({
                    "variable": var,
                    "season": season_name,
                    "region": reg_name,
                    "year": int(year),
                    "anomaly": float(val) if np.isfinite(val) else np.nan,
                })

# Save long table
out_df = pd.DataFrame(records)
out_xlsx = OUT_DIR / "Regional_Seasonal_Anomalies_FullTimeSeries.xlsx"
out_df.to_excel(out_xlsx, index=False)
print(f"\nSaved time series: {out_xlsx}")

# -------------------- Boxplots --------------------
def plot_boxplots(var, ylabel, filename):
    sub = out_df[out_df["variable"] == var].copy()
    if sub.empty:
        print(f"No data for {var}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, season in zip(axes, ["JJA", "JAS"]):
        data, pos, labels, v26 = [], [], [], []
        for i, reg in enumerate(REGION_ORDER):
            r = sub[(sub["season"] == season) & (sub["region"] == reg)]
            hist = r[r["year"].between(1991, 2020)]["anomaly"].dropna().values
            y26 = r[r["year"] == 2026]["anomaly"].dropna().values
            if len(hist) == 0:
                continue
            data.append(hist)
            pos.append(i)
            labels.append(reg.replace("_", "\n"))
            v26.append(y26[0] if len(y26) else np.nan)

        bp = ax.boxplot(
            data, positions=pos, widths=0.55, patch_artist=True, showfliers=True,
            flierprops=dict(marker="o", markersize=2.5, alpha=0.4),
        )
        for box in bp["boxes"]:
            box.set(facecolor="#D0D0D0", edgecolor="black", linewidth=0.8)
        for m in bp["medians"]:
            m.set(color="black", linewidth=1.3)

        for i, v in enumerate(v26):
            if np.isfinite(v):
                ax.scatter(pos[i], v, color="#C44E52", s=55, zorder=5,
                           edgecolor="black", linewidth=0.5)

        ax.axhline(0, color="gray", lw=0.7, ls="--")
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(season, fontsize=12)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    axes[0].set_ylabel(ylabel)
    fig.suptitle(f"{var.upper()} regional seasonal anomalies", y=1.02, fontsize=12)
    plt.tight_layout()
    out = FIG_DIR / filename
    plt.savefig(out, dpi=1000, bbox_inches="tight", facecolor="white")
    plt.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()

plot_boxplots("tp",   "tp anomaly (m)",        "Fig_Regional_Boxplots_tp.jpg")
plot_boxplots("t2m",  "t2m anomaly (K)",       "Fig_Regional_Boxplots_t2m.jpg")
plot_boxplots("z500", "Z500 anomaly (m² s⁻²)", "Fig_Regional_Boxplots_z500.jpg")

print("\nDone.")
