# ============================================================
# GLOBAL EL NINO 2026 — COMPARISON WITH HISTORICAL STRONG EVENTS
# Events: 1982/83, 1997/98, 2015/16 vs 2026
# All global-mean anomaly variables + percentile ranks
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np

# Paths
STAT_FILE = Path(
    r"C:\ElNino2026_Outputs\05_Paper_Ready\Global_ElNino_2026_Seasonal_Statistics.xlsx"
)
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Historical_Comparison")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load seasonal means
seas = pd.read_excel(STAT_FILE, sheet_name="Seasonal_Means")

# Developing-phase year for each event
EVENTS = {
    "1982/83": 1982,
    "1997/98": 1997,
    "2015/16": 2015,
    "2026": 2026,
}

# All anomaly variables available in Seasonal_Means
VARS = [
    "z500_anom",
    "t2m_anom",
    "u250_anom",
    "v250_anom",
    "msl_anom",
    "sro_anom",
    "tp_anom",
    "swvl1_anom",
]

SEASONS = ["AMJ", "MJJ", "JJA", "JAS"]
BASELINE_YEARS = range(1991, 2021)

# ------------------------------------------------------------
# 1. Extract values for each event and season
# ------------------------------------------------------------
records = []
for event_name, year in EVENTS.items():
    for season in SEASONS:
        row = seas[(seas["year"] == year) & (seas["season"] == season)]
        if row.empty:
            continue
        row = row.iloc[0]
        for var in VARS:
            if var not in seas.columns:
                continue
            records.append({
                "event": event_name,
                "year": year,
                "season": season,
                "variable": var,
                "value": row[var],
            })

comp = pd.DataFrame(records)

# ------------------------------------------------------------
# 2. Percentile rank of each event year within 1991–2020
# ------------------------------------------------------------
pct_rows = []
for season in SEASONS:
    for var in VARS:
        if var not in seas.columns:
            continue
        hist = seas[
            (seas["season"] == season) &
            (seas["year"].between(1991, 2020))
        ][var].dropna()
        if hist.empty:
            continue
        for event_name, year in EVENTS.items():
            val_row = seas[(seas["year"] == year) & (seas["season"] == season)]
            if val_row.empty:
                continue
            val = val_row.iloc[0][var]
            if pd.isna(val):
                continue
            # percentile: fraction of baseline years strictly below this value
            pct = (hist < val).mean() * 100.0
            pct_rows.append({
                "event": event_name,
                "year": year,
                "season": season,
                "variable": var,
                "value": val,
                "percentile_1991_2020": pct,
            })

comp_pct = pd.DataFrame(pct_rows)

# ------------------------------------------------------------
# 3. Wide format for easy comparison (raw values)
# ------------------------------------------------------------
comp_wide = comp.pivot_table(
    index=["season", "variable"],
    columns="event",
    values="value",
).reset_index()

# Rank of 2026 among the four events (1 = highest value)
def rank_2026(row):
    vals = [row.get("1982/83"), row.get("1997/98"), row.get("2015/16"), row.get("2026")]
    vals_clean = [v for v in vals if pd.notna(v)]
    if len(vals_clean) < 2 or pd.isna(row.get("2026")):
        return np.nan
    sorted_vals = sorted(vals_clean, reverse=True)
    return sorted_vals.index(row["2026"]) + 1

comp_wide["rank_2026"] = comp_wide.apply(rank_2026, axis=1)

hist_cols = ["1982/83", "1997/98", "2015/16"]
comp_wide["hist_mean"] = comp_wide[hist_cols].mean(axis=1)
comp_wide["diff_2026_minus_hist"] = comp_wide["2026"] - comp_wide["hist_mean"]

# ------------------------------------------------------------
# 4. Wide format for percentiles
# ------------------------------------------------------------
pct_wide = comp_pct.pivot_table(
    index=["season", "variable"],
    columns="event",
    values="percentile_1991_2020",
).reset_index()

# ------------------------------------------------------------
# 5. Save
# ------------------------------------------------------------
out_file = OUT_DIR / "Historical_Strong_Events_Comparison.xlsx"
with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
    comp.to_excel(writer, sheet_name="Long_Format", index=False)
    comp_pct.to_excel(writer, sheet_name="Long_Format_Percentile", index=False)
    comp_wide.to_excel(writer, sheet_name="Wide_Comparison", index=False)
    pct_wide.to_excel(writer, sheet_name="Wide_Percentile", index=False)
    for season in ["JJA", "JAS"]:
        comp_wide[comp_wide["season"] == season].to_excel(
            writer, sheet_name=f"Focus_{season}", index=False
        )
        pct_wide[pct_wide["season"] == season].to_excel(
            writer, sheet_name=f"Focus_{season}_Percentile", index=False
        )

print("Historical comparison saved to:")
print(out_file)
print("\nSheets:")
print("  • Long_Format")
print("  • Long_Format_Percentile")
print("  • Wide_Comparison")
print("  • Wide_Percentile")
print("  • Focus_JJA / Focus_JAS")
print("  • Focus_JJA_Percentile / Focus_JAS_Percentile")
print("\nVariables included:")
print(" ", VARS)
