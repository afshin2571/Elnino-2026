# ============================================================
# 4) Regression: global anomaly ~ linear trend + lagged Niño3.4
#    Main result requested by Homayouni
# ============================================================
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

MONTHLY_FILE = Path(
    r"C:\ElNino2026_Outputs\04_Statistical_Analysis\Global_ElNino_2026_Statistical_Results.xlsx"
)
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Homayouni_Revisions")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_excel(MONTHLY_FILE, sheet_name="Monthly_Global_Data")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

need = {
    "nino34": "nino34",
    "t2m_global_anom": "t2m",
    "z500_global_anom": "z500",
    "u250_global_anom": "u250",
    "sro_global_anom": "sro",
}
work = df[["date"] + list(need.keys())].rename(columns=need)
for c in need.values():
    work[c] = pd.to_numeric(work[c], errors="coerce")

# زمان عددی برای روند (سال اعشاری)
work["t"] = work["date"].dt.year + (work["date"].dt.month - 1) / 12.0

# lagهای بهینه از پردازش ۳
LAGS = {
    "t2m": 2,
    "z500": 3,
    "u250": 1,
    "sro": 0,
}

def fit_trend_nino(y, nino, t, lag):
    """
    y_t = b0 + b1 * t + b2 * nino_{t-lag} + e
    """
    y = np.asarray(y, float).ravel()
    nino = np.asarray(nino, float).ravel()
    t = np.asarray(t, float).ravel()

    if lag > 0:
        y_u = y[lag:]
        t_u = t[lag:]
        x_n = nino[:-lag]
    else:
        y_u, t_u, x_n = y, t, nino

    m = np.isfinite(y_u) & np.isfinite(t_u) & np.isfinite(x_n)
    y_u, t_u, x_n = y_u[m], t_u[m], x_n[m]

    X = sm.add_constant(np.column_stack([t_u, x_n]))  # const, trend, nino
    model = sm.OLS(y_u, X).fit()

    return {
        "n": int(m.sum()),
        "lag": lag,
        "b_trend": float(model.params[1]),
        "se_trend": float(model.bse[1]),
        "p_trend": float(model.pvalues[1]),
        "b_nino": float(model.params[2]),
        "se_nino": float(model.bse[2]),
        "p_nino": float(model.pvalues[2]),
        "ci95_nino_low": float(model.conf_int()[2, 0]),
        "ci95_nino_high": float(model.conf_int()[2, 1]),
        "r2": float(model.rsquared),
        "r2_adj": float(model.rsquared_adj),
        "model": model,
        "t_u": t_u,
        "x_n": x_n,
        "y_u": y_u,
        "mask_index": np.where(m)[0],
    }

coef_rows = []
contrib_rows = []

for var, lag in LAGS.items():
    res = fit_trend_nino(work[var].values, work["nino34"].values, work["t"].values, lag)

    coef_rows.append({
        "variable": var,
        "lag_months": lag,
        "n": res["n"],
        "b_trend_per_year": res["b_trend"],
        "se_trend": res["se_trend"],
        "p_trend": res["p_trend"],
        "b_nino_per_degC": res["b_nino"],
        "se_nino": res["se_nino"],
        "p_nino": res["p_nino"],
        "ci95_nino_low": res["ci95_nino_low"],
        "ci95_nino_high": res["ci95_nino_high"],
        "r2": res["r2"],
        "r2_adj": res["r2_adj"],
    })

    # سهم ENSO در ماه‌های ۲۰۲۶ (و در صورت وجود تا سپتامبر)
    # nino_{t-lag} * b_nino
    nino = work["nino34"].to_numpy(float)
    dates = work["date"]
    y = work[var].to_numpy(float)

    for i in range(len(work)):
        if dates.iloc[i].year != 2026:
            continue
        j = i - lag
        if j < 0 or not np.isfinite(nino[j]) or not np.isfinite(y[i]):
            continue
        enso_part = res["b_nino"] * nino[j]
        # روند نسبت به میانگین t نمونه
        t0 = res["t_u"].mean()
        trend_part = res["b_trend"] * (work["t"].iloc[i] - t0)
        contrib_rows.append({
            "variable": var,
            "date": dates.iloc[i],
            "year": dates.iloc[i].year,
            "month": dates.iloc[i].month,
            "obs_anomaly": float(y[i]),
            "nino_lagged": float(nino[j]),
            "enso_contribution": float(enso_part),
            "trend_contribution_centered": float(trend_part),
            "residual_approx": float(y[i] - enso_part - trend_part),
        })

    print(f"\n=== {var}  (lag={lag}) ===")
    print(f"  n={res['n']}  R2={res['r2']:.3f}")
    print(f"  trend: {res['b_trend']:.5f} /year  (p={res['p_trend']:.2e})")
    print(f"  Nino : {res['b_nino']:.5f} per °C  "
          f"95% CI [{res['ci95_nino_low']:.5f}, {res['ci95_nino_high']:.5f}]  "
          f"p={res['p_nino']:.2e}")

coef_df = pd.DataFrame(coef_rows)
contrib_df = pd.DataFrame(contrib_rows)

# خلاصه فصلی ۲۰۲۶ (میانگین سهم ENSO در JJA و JAS)
def season_of(month):
    if month in (6, 7, 8):
        return "JJA"
    if month in (7, 8, 9):
        return "JAS"
    if month in (4, 5, 6):
        return "AMJ"
    if month in (5, 6, 7):
        return "MJJ"
    return None

if not contrib_df.empty:
    contrib_df["season_JJA"] = contrib_df["month"].isin([6, 7, 8])
    contrib_df["season_JAS"] = contrib_df["month"].isin([7, 8, 9])

    summary = []
    for var in LAGS:
        for sname, maskcol in [("JJA", "season_JJA"), ("JAS", "season_JAS")]:
            sub = contrib_df[(contrib_df["variable"] == var) & (contrib_df[maskcol])]
            if sub.empty:
                continue
            summary.append({
                "variable": var,
                "season": sname,
                "mean_obs_anomaly": sub["obs_anomaly"].mean(),
                "mean_enso_contribution": sub["enso_contribution"].mean(),
                "mean_nino_lagged": sub["nino_lagged"].mean(),
                "enso_fraction_of_obs": (
                    sub["enso_contribution"].mean() / sub["obs_anomaly"].mean()
                    if sub["obs_anomaly"].mean() != 0 else np.nan
                ),
            })
    summary_df = pd.DataFrame(summary)
else:
    summary_df = pd.DataFrame()

out = OUT_DIR / "Regression_Trend_plus_Lagged_Nino.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as w:
    coef_df.to_excel(w, sheet_name="Coefficients", index=False)
    contrib_df.to_excel(w, sheet_name="Monthly_2026_Attribution", index=False)
    summary_df.to_excel(w, sheet_name="Seasonal_2026_Summary", index=False)

print("\nSaved:", out)
print("\n=== Coefficients ===")
print(coef_df.to_string(index=False))
print("\n=== 2026 seasonal ENSO contribution ===")
print(summary_df.to_string(index=False))
