# ============================================================
# Detrended 2026 vs historical mean, in units of interannual SD
# ============================================================
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

SEASONAL_FILE = Path(
    r"C:\ElNino2026_Outputs\05_Paper_Ready\Global_ElNino_2026_Seasonal_Statistics.xlsx"
)
OUT = Path(
    r"C:\ElNino2026_Outputs\05_Paper_Ready\Detrending_Sensitivity"
    r"\Detrended_vs_Historical_in_SD.xlsx"
)
OUT.parent.mkdir(parents=True, exist_ok=True)

seas = pd.read_excel(SEASONAL_FILE, sheet_name="Seasonal_Means")
seas["year"] = seas["year"].astype(int)

VARS = {
    "t2m": "t2m_anom",   # °C
    "z500": "z500_anom", # m² s⁻²  (if you report height in m, divide by 9.80665 later)
}
HIST_YEARS = [1982, 1997, 2015]
SEASONS = ["JJA", "JAS"]
# SD period: interannual variability of detrended series over baseline years
SD_YEARS = range(1981, 2021)  # 1991–2020 also OK; 1981–2020 matches detrending fit

rows = []
for var, col in VARS.items():
    if col not in seas.columns:
        alts = [c for c in seas.columns if var in c.lower() and "anom" in c.lower()]
        col = alts[0]
        print(f"{var}: using {col}")

    for season in SEASONS:
        sub = seas[seas["season"] == season].dropna(subset=[col, "year"]).copy()
        sub = sub.sort_values("year")

        # Fit linear trend on 1981–2020 only
        fit = sub[sub["year"].between(1981, 2020)]
        slope, intercept, *_ = stats.linregress(fit["year"].astype(float), fit[col].astype(float))

        # Detrended residual for every year: y - (a + b*year)
        sub["trend"] = intercept + slope * sub["year"].astype(float)
        sub["detrended"] = sub[col] - sub["trend"]

        # Interannual SD of detrended series (baseline years)
        sd_sample = sub[sub["year"].isin(SD_YEARS)]["detrended"].dropna()
        sd = float(sd_sample.std(ddof=1))

        d26 = float(sub.loc[sub["year"] == 2026, "detrended"].iloc[0])
        d_hist = sub[sub["year"].isin(HIST_YEARS)]["detrended"]
        hist_mean = float(d_hist.mean())
        diff = d26 - hist_mean
        diff_in_sd = diff / sd if sd > 0 else np.nan

        # optional: Z500 as geopotential height (m)
        if var == "z500":
            g = 9.80665
            sd_m = sd / g
            diff_m = diff / g
            diff_in_sd_m = diff_m / sd_m
        else:
            sd_m = diff_m = diff_in_sd_m = np.nan

        rows.append({
            "variable": var,
            "season": season,
            "detrended_2026": d26,
            "detrended_hist_mean_1982_1997_2015": hist_mean,
            "diff_2026_minus_hist": diff,
            "sd_detrended_1981_2020": sd,
            "diff_in_SD": diff_in_sd,
            "diff_m_if_z500": diff_m,
            "sd_m_if_z500": sd_m,
            "diff_in_SD_height": diff_in_sd_m,
            "slope_1981_2020": slope,
        })
        print(
            f"{var:4s} {season}: diff={diff:.4f}, SD={sd:.4f}, "
            f"diff/SD={diff_in_sd:.2f}"
        )
        if var == "z500":
            print(f"      (as m): diff={diff_m:.2f} m, SD={sd_m:.2f} m, diff/SD={diff_in_sd_m:.2f}")

df = pd.DataFrame(rows)
df.to_excel(OUT, index=False)
print("\nSaved:", OUT)
print(df.to_string(index=False))
