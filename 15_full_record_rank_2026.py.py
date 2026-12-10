# ============================================================
# Rank of 2026 within FULL record (all years in Seasonal_Means)
# ============================================================
from pathlib import Path
import pandas as pd
import numpy as np

STAT_FILE = Path(
    r"C:\ElNino2026_Outputs\05_Paper_Ready"
    r"\Global_ElNino_2026_Seasonal_Statistics.xlsx"
)

df = pd.read_excel(STAT_FILE, sheet_name="Seasonal_Means")

# anomaly columns (adjust names if different in your sheet)
VAR_MAP = {
    "t2m": "t2m_anom",
    "z500": "z500_anom",
}
SEASONS = ["JJA", "JAS"]

print("Columns:", list(df.columns))
print("Year range:", int(df["year"].min()), "–", int(df["year"].max()))
print("N years total:", df["year"].nunique())
print()

rows = []
for season in SEASONS:
    sub = df[df["season"] == season].copy()
    years_available = sorted(sub["year"].dropna().unique())
    n = len(years_available)
    y0, y1 = int(min(years_available)), int(max(years_available))

    for short, col in VAR_MAP.items():
        if col not in sub.columns:
            print(f"MISSING column: {col}")
            continue
        s = sub[["year", col]].dropna()
        # rank: 1 = highest anomaly
        s = s.sort_values(col, ascending=False).reset_index(drop=True)
        s["rank"] = np.arange(1, len(s) + 1)
        row26 = s[s["year"] == 2026]
        if row26.empty:
            print(f"{short} {season}: 2026 not found")
            continue
        rank = int(row26["rank"].iloc[0])
        val = float(row26[col].iloc[0])
        # also 1991-2020 percentile for comparison
        base = sub[sub["year"].between(1991, 2020)][col].dropna()
        pct = (base < val).mean() * 100 if len(base) else np.nan

        print(f"{short:5s}  {season}  value={val:10.4f}  "
              f"rank={rank} of {len(s)}  "
              f"(full record {y0}–{y1})  "
              f"1991–2020 percentile={pct:.1f}%")
        rows.append({
            "variable": short,
            "season": season,
            "value_2026": val,
            "rank_full": rank,
            "n_years": len(s),
            "year_start": y0,
            "year_end": y1,
            "percentile_1991_2020": pct,
        })

print("\n--- paste-friendly ---")
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_excel(
    Path(r"C:\ElNino2026_Outputs\05_Paper_Ready")
    / "Rank_2026_FullRecord.xlsx",
    index=False,
)
print("\nSaved: Rank_2026_FullRecord.xlsx")
