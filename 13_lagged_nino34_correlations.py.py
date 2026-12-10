# ============================================================
# 3) Lagged correlation — fixed column mapping
# ============================================================
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

MONTHLY_FILE = Path(
    r"C:\ElNino2026_Outputs\04_Statistical_Analysis\Global_ElNino_2026_Statistical_Results.xlsx"
)
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Homayouni_Revisions")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_excel(MONTHLY_FILE, sheet_name="Monthly_Global_Data")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

# فقط anomalyهای جهانی + nino34
need = {
    "nino34": "nino34",
    "t2m_global_anom": "t2m",
    "z500_global_anom": "z500",
    "u250_global_anom": "u250",
    "sro_global_anom": "sro",
}
missing = [k for k in need if k not in df.columns]
if missing:
    raise SystemExit(f"Missing columns: {missing}")

work = df[["date"] + list(need.keys())].copy()
work = work.rename(columns=need)

# اطمینان از یک‌بعدی بودن
for c in ["nino34", "t2m", "z500", "u250", "sro"]:
    if isinstance(work[c], pd.DataFrame):
        raise SystemExit(f"Duplicate column: {c}")
    work[c] = pd.to_numeric(work[c], errors="coerce")

print(work.head())
print("N months:", len(work))

def lag_corr(y, x, max_lag=8):
    y = np.asarray(y, float).ravel()
    x = np.asarray(x, float).ravel()
    rows = []
    for lag in range(0, max_lag + 1):
        if lag == 0:
            yy, xx = y, x
        else:
            yy, xx = y[lag:], x[:-lag]
        m = np.isfinite(yy) & np.isfinite(xx)
        n = int(m.sum())
        if n < 40:
            rows.append({"lag_months": lag, "r": np.nan, "p": np.nan, "n": n})
            continue
        r, p = pearsonr(xx[m], yy[m])
        rows.append({"lag_months": lag, "r": float(r), "p": float(p), "n": n})
    return pd.DataFrame(rows)

results = []
for var in ["t2m", "z500", "u250", "sro"]:
    tab = lag_corr(work[var].values, work["nino34"].values, max_lag=8)
    tab["variable"] = var
    results.append(tab)
    i = tab["r"].abs().idxmax()
    best = tab.loc[i]
    print(f"{var}: best |r| at lag {int(best['lag_months'])}  "
          f"r={best['r']:.3f}  p={best['p']:.2e}  n={int(best['n'])}")

lag_df = pd.concat(results, ignore_index=True)
out = OUT_DIR / "Lagged_Correlation_Nino34.xlsx"
lag_df.to_excel(out, index=False)
print("\nSaved:", out)
print(lag_df.to_string(index=False))
