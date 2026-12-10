# ============================================================
# 2) Rank 2026 in full record + compare with 2023 & 2024
# ============================================================
from pathlib import Path
import numpy as np
import pandas as pd

SEASONAL_FILE = Path(
    r"C:\ElNino2026_Outputs\05_Paper_Ready\Global_ElNino_2026_Seasonal_Statistics.xlsx"
)
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Homayouni_Revisions")
OUT_DIR.mkdir(parents=True, exist_ok=True)

seas = pd.read_excel(SEASONAL_FILE, sheet_name="Seasonal_Means")

VARS = [c for c in [
    "t2m_anom", "z500_anom", "u250_anom", "sro_anom", "tp_anom", "swvl1_anom"
] if c in seas.columns]

SEASONS = ["JJA", "JAS"]
FOCUS_YEARS = [1982, 1997, 2015, 2023, 2024, 2026]

rows = []
for season in SEASONS:
    sub = seas[seas["season"] == season].copy()
    for var in VARS:
        s = sub.dropna(subset=[var, "year"]).sort_values("year")
        if s.empty or (s["year"] == 2026).sum() == 0:
            continue
        vals = s[var].to_numpy(float)
        years = s["year"].to_numpy(int)
        v2026 = float(s.loc[s["year"] == 2026, var].iloc[0])

        pct_full = (vals < v2026).mean() * 100.0
        order = np.argsort(-vals)  # descending
        rank = int(np.where(years[order] == 2026)[0][0]) + 1

        row = {
            "season": season,
            "variable": var,
            "value_2026": v2026,
            "n_years": len(vals),
            "percentile_full_record": round(pct_full, 2),
            "rank_desc_1_is_highest": rank,
        }
        for y in FOCUS_YEARS:
            yy = s.loc[s["year"] == y, var]
            row[f"y{y}"] = float(yy.iloc[0]) if len(yy) else np.nan
        rows.append(row)

rank_df = pd.DataFrame(rows)
out = OUT_DIR / "Rank_2026_FullRecord_vs_2023_2024.xlsx"
rank_df.to_excel(out, index=False)
print("Saved:", out)
print(rank_df.to_string(index=False))
