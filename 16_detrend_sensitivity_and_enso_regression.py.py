# ============================================================
# Detrending sensitivity + OLS time + lagged Nino
# Uses seasonal workbook + monthly workbook (no separate index file)
# ============================================================
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

SEASONAL_FILE = Path(
    r"C:\ElNino2026_Outputs\05_Paper_Ready\Global_ElNino_2026_Seasonal_Statistics.xlsx"
)
# اگر نام فایل ماهانه فرق دارد، همین یک خط را درست کنید:
MONTHLY_FILE = Path(
    r"C:\ElNino2026_Outputs\04_Statistical_Analysis\Global_ElNino_2026_Statistical_Results.xlsx"
)
# اگر ماهانه را جای دیگر ذخیره کرده‌اید، مثلاً:
# MONTHLY_FILE = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Global_ElNino_2026_Statistical_Results_monthly.xlsx")

OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Detrending_Sensitivity")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEASONS = ["JJA", "JAS"]
VAR_COLS = {"t2m": "t2m_anom", "z500": "z500_anom"}
SEASON_MONTHS = {"JJA": [6, 7, 8], "JAS": [7, 8, 9]}

seas = pd.read_excel(SEASONAL_FILE, sheet_name="Seasonal_Means")
seas["year"] = seas["year"].astype(int)

# --- monthly for Nino3.4 ---
xl = pd.ExcelFile(MONTHLY_FILE)
print("Monthly sheets:", xl.sheet_names)
mon = pd.read_excel(MONTHLY_FILE, sheet_name="Monthly_Global_Data")
print("Monthly columns:", list(mon.columns))

# find nino column
nino_candidates = [c for c in mon.columns if "nino" in str(c).lower()]
if not nino_candidates:
    raise SystemExit(
        "No nino34 column in Monthly_Global_Data. "
        "Print columns above and tell me the name, or fix INDEX path."
    )
nino_col = nino_candidates[0]
print("Using Nino column:", nino_col)

# build year, month
if "date" in mon.columns:
    mon["date"] = pd.to_datetime(mon["date"])
    mon["year"] = mon["date"].dt.year
    mon["month"] = mon["date"].dt.month
elif "month" in mon.columns and np.issubdtype(mon["month"].dtype, np.datetime64):
    mon["year"] = pd.to_datetime(mon["month"]).dt.year
    mon["month"] = pd.to_datetime(mon["month"]).dt.month
elif {"year", "month"}.issubset(mon.columns):
    pass
else:
    # period-like string
    for c in mon.columns:
        if "month" in str(c).lower() or "date" in str(c).lower() or "time" in str(c).lower():
            try:
                dt = pd.to_datetime(mon[c])
                mon["year"] = dt.dt.year
                mon["month"] = dt.dt.month
                break
            except Exception:
                continue
    if "year" not in mon.columns:
        raise SystemExit("Could not parse year/month from Monthly_Global_Data")

mon = mon.rename(columns={nino_col: "nino34"})
idx = mon[["year", "month", "nino34"]].dropna().copy()
idx["year"] = idx["year"].astype(int)
idx["month"] = idx["month"].astype(int)

def seasonal_nino(year, season, lag_months=0):
    months = SEASON_MONTHS[season]
    vals = []
    for m in months:
        y, mm = year, m - lag_months
        while mm <= 0:
            mm += 12
            y -= 1
        v = idx.loc[(idx["year"] == y) & (idx["month"] == mm), "nino34"]
        if len(v):
            vals.append(float(v.iloc[0]))
    return np.nanmean(vals) if vals else np.nan

def fit_linear(years, y):
    x = np.asarray(years, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 5:
        return None
    slope, intercept, r, p, se = stats.linregress(x, y)
    return {"slope": slope, "intercept": intercept, "n": len(x)}

def predict_linear(model, year):
    return model["intercept"] + model["slope"] * year

def fit_quadratic(years, y):
    x = np.asarray(years, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 6:
        return None
    X = np.column_stack([np.ones(len(x)), x, x**2])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return {"a": coef[0], "b": coef[1], "c": coef[2], "n": len(x)}

def predict_quadratic(model, year):
    return model["a"] + model["b"] * year + model["c"] * (year**2)

# resolve variable columns
resolved = {}
for var, col in VAR_COLS.items():
    if col in seas.columns:
        resolved[var] = col
    else:
        alts = [c for c in seas.columns if var in c.lower() and "anom" in c.lower()]
        if not alts:
            alts = [c for c in seas.columns if var in c.lower()]
        if alts:
            resolved[var] = alts[0]
            print(f"{var}: using {alts[0]}")
        else:
            print(f"Skip {var}: no column")
print("Seasonal columns sample:", list(seas.columns)[:20])

sens_rows = []
for var, col in resolved.items():
    for season in SEASONS:
        sub = seas[seas["season"] == season].dropna(subset=[col, "year"]).sort_values("year")
        y2026 = sub.loc[sub["year"] == 2026, col]
        if y2026.empty:
            print(f"No 2026 for {var} {season}")
            continue
        obs_2026 = float(y2026.iloc[0])
        s20 = sub[sub["year"].between(1981, 2020)]
        s25 = sub[sub["year"].between(1981, 2025)]
        m_lin20 = fit_linear(s20["year"], s20[col])
        m_lin25 = fit_linear(s25["year"], s25[col])
        m_quad = fit_quadratic(s25["year"], s25[col])
        row = {"variable": var, "season": season, "obs_2026": obs_2026}
        if m_lin20:
            tr = predict_linear(m_lin20, 2026)
            row.update({
                "trend_lin_1981_2020": tr,
                "resid_lin_1981_2020": obs_2026 - tr,
                "slope_lin_1981_2020": m_lin20["slope"],
                "n_1981_2020": m_lin20["n"],
            })
        if m_lin25:
            tr = predict_linear(m_lin25, 2026)
            row.update({
                "trend_lin_1981_2025": tr,
                "resid_lin_1981_2025": obs_2026 - tr,
                "slope_lin_1981_2025": m_lin25["slope"],
                "n_1981_2025": m_lin25["n"],
            })
        if m_quad:
            tr = predict_quadratic(m_quad, 2026)
            row.update({
                "trend_quad_1981_2025": tr,
                "resid_quad_1981_2025": obs_2026 - tr,
            })
        sens_rows.append(row)
        print(f"\n{var} {season} obs={obs_2026:.4f}")
        if m_lin20:
            print(f"  resid lin 1981-2020: {row['resid_lin_1981_2020']:.4f}")
        if m_lin25:
            print(f"  resid lin 1981-2025: {row['resid_lin_1981_2025']:.4f}")
        if m_quad:
            print(f"  resid quad 1981-2025: {row['resid_quad_1981_2025']:.4f}")

sens_df = pd.DataFrame(sens_rows)

reg_rows = []
for var, col in resolved.items():
    for season in SEASONS:
        for lag in [0, 3, 4]:
            records = []
            sub = seas[seas["season"] == season]
            for _, r in sub.iterrows():
                yr = int(r["year"])
                if yr < 1981 or yr > 2026:
                    continue
                records.append({
                    "year": yr,
                    "y": float(r[col]),
                    "nino_lag": seasonal_nino(yr, season, lag),
                })
            d = pd.DataFrame(records).dropna()
            train = d[d["year"] <= 2025].copy()
            if len(train) < 20:
                continue
            train["time"] = train["year"] - 1981.0
            X = sm.add_constant(train[["time", "nino_lag"]])
            model = sm.OLS(train["y"], X).fit()
            row26 = d[d["year"] == 2026]
            if row26.empty:
                continue
            y_obs = float(row26["y"].iloc[0])
            nino26 = float(row26["nino_lag"].iloc[0])
            t26 = 2026 - 1981.0
            b0 = model.params["const"]
            b_time = model.params["time"]
            b_nino = model.params["nino_lag"]
            se_nino = model.bse["nino_lag"]
            trend_2026 = b0 + b_time * t26
            enso_2026 = b_nino * nino26
            enso_se = abs(nino26) * se_nino
            y_hat = trend_2026 + enso_2026
            reg_rows.append({
                "variable": var,
                "season": season,
                "lag_months": lag,
                "n_train": int(model.nobs),
                "R2": model.rsquared,
                "coef_nino": b_nino,
                "coef_nino_se": se_nino,
                "coef_nino_p": model.pvalues["nino_lag"],
                "nino_2026": nino26,
                "enso_contrib_2026": enso_2026,
                "enso_contrib_se": enso_se,
                "trend_component_2026": trend_2026,
                "y_obs_2026": y_obs,
                "y_hat_2026": y_hat,
                "residual_2026": y_obs - y_hat,
            })
            print(
                f"{var} {season} lag={lag}: ENSO={enso_2026:.4f}±{enso_se:.4f} "
                f"R2={model.rsquared:.3f}"
            )

reg_df = pd.DataFrame(reg_rows)
out = OUT_DIR / "Detrend_Sensitivity_and_ENSO_Regression.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as w:
    sens_df.to_excel(w, sheet_name="Trend_Sensitivity", index=False)
    reg_df.to_excel(w, sheet_name="OLS_Time_LagNino", index=False)
    if not reg_df.empty:
        reg_df[(reg_df["variable"] == "t2m") & (reg_df["lag_months"].isin([3, 4]))].to_excel(
            w, sheet_name="Focus_t2m_lag3_4", index=False
        )
print("\nSaved:", out)
