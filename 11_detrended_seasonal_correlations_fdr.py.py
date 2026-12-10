# ============================================================
# 1) Seasonal correlations on linearly detrended series + FDR
# ============================================================
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

SEASONAL_FILE = Path(
    r"C:\ElNino2026_Outputs\05_Paper_Ready\Global_ElNino_2026_Seasonal_Statistics.xlsx"
)
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Homayouni_Revisions")
OUT_DIR.mkdir(parents=True, exist_ok=True)

seas = pd.read_excel(SEASONAL_FILE, sheet_name="Seasonal_Means")
print("Columns:", list(seas.columns))

# فقط حروف‌کوچک کردن شاخص‌ها بدون ساختن ستون تکراری
for src, dst in [
    ("PDO", "pdo"), ("DMI", "dmi"), ("PNA", "pna"),
    ("NAO", "nao"), ("AO", "ao"), ("AAO", "aao"),
]:
    if src in seas.columns and dst not in seas.columns:
        seas[dst] = seas[src]

# nino34 از قبل هست؛ اگر نام دیگری بود:
for c in list(seas.columns):
    if c.lower().replace(" ", "") in ["nino3.4", "nino_3.4", "nina34"] and "nino34" not in seas.columns:
        seas["nino34"] = seas[c]

INDEX_COLS = [c for c in ["nino34", "pdo", "dmi", "pna", "nao", "ao", "aao"] if c in seas.columns]
RESP_COLS = [c for c in [
    "z500_anom", "t2m_anom", "u250_anom", "v250_anom",
    "msl_anom", "swvl1_anom", "tp_anom", "sro_anom"
] if c in seas.columns]

print("Indices:", INDEX_COLS)
print("Responses:", RESP_COLS)

# بررسی یک‌بعدی بودن
for col in INDEX_COLS + RESP_COLS + ["year"]:
    v = seas[col]
    if isinstance(v, pd.DataFrame):
        raise SystemExit(f"Duplicate column name: {col} -> shape {v.shape}")
print("All selected columns are 1-D. OK.")

def linear_detrend(y, t):
    y = np.asarray(y, dtype=float).ravel()
    t = np.asarray(t, dtype=float).ravel()
    m = np.isfinite(y) & np.isfinite(t)
    out = np.full(y.shape, np.nan, dtype=float)
    if m.sum() < 5:
        return out
    coef = np.polyfit(t[m], y[m], 1)
    out[m] = y[m] - np.polyval(coef, t[m])
    return out

SEASONS = ["AMJ", "MJJ", "JJA", "JAS"]
rows = []

for season in SEASONS:
    sub = seas[seas["season"] == season].copy().sort_values("year")
    if sub.empty:
        print("No data for", season)
        continue
    t = sub["year"].to_numpy(dtype=float)

    dt = {}
    for col in INDEX_COLS + RESP_COLS:
        dt[col] = linear_detrend(sub[col].to_numpy(dtype=float), t)

    pair_stats = []
    for idx in INDEX_COLS:
        for resp in RESP_COLS:
            x, y = dt[idx], dt[resp]
            m = np.isfinite(x) & np.isfinite(y)
            n = int(m.sum())
            if n < 10:
                continue
            r_p, p_p = pearsonr(x[m], y[m])
            r_s, p_s = spearmanr(x[m], y[m])
            pair_stats.append({
                "season": season,
                "index": idx,
                "response": resp,
                "n": n,
                "pearson_r": r_p,
                "pearson_p": p_p,
                "spearman_rho": r_s,
                "spearman_p": p_s,
            })

    if not pair_stats:
        continue

    pdf = pd.DataFrame(pair_stats)
    _, q_p, _, _ = multipletests(pdf["pearson_p"].values, method="fdr_bh")
    _, q_s, _, _ = multipletests(pdf["spearman_p"].values, method="fdr_bh")
    pdf["pearson_FDR_q"] = q_p
    pdf["spearman_FDR_q"] = q_s
    pdf["pearson_sig"] = pdf["pearson_FDR_q"] < 0.05
    pdf["spearman_sig"] = pdf["spearman_FDR_q"] < 0.05
    rows.append(pdf)
    print(f"{season}: {len(pdf)} pairs")

corr_dt = pd.concat(rows, ignore_index=True)
nino_dt = corr_dt[corr_dt["index"] == "nino34"].sort_values(
    ["season", "pearson_r"], ascending=[True, False]
)

out = OUT_DIR / "Seasonal_Correlations_Detrended_FDR.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as w:
    corr_dt.to_excel(w, sheet_name="All_Detrended", index=False)
    nino_dt.to_excel(w, sheet_name="NINO34_Detrended", index=False)

print("Saved:", out)
print("\n=== NINO34 (detrended) ===")
print(nino_dt[["season", "response", "n", "pearson_r", "pearson_FDR_q", "pearson_sig"]]
      .to_string(index=False))
