# ============================================================
# GLOBAL EL NINO 2026 — UNIFIED STATISTICAL ANALYSIS
# Corrected: climate DataFrame construction, September 2-D layers,
# strict failure on supplement read errors, Period-based month alignment
# ============================================================
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------
PROJECT = Path(
    r"C:\Users\AFAMI2\OneDrive - Université Laval"
    r"\Desktop\Super El Nino 2026"
)
ERA5_DIR = PROJECT / "ERA5"
INDEX_FILE = PROJECT / "Climate_Indices_Monthly_Harmonized.xlsx"
OUTPUT_DIR = Path(r"C:\ElNino2026_Outputs\04_Statistical_Analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "Global_ElNino_2026_Statistical_Results.xlsx"

INDEX_COLUMNS = ["AAO", "AO", "DMI", "NAO", "PDO", "PNA", "nino34"]

# Exact main filenames and their GRIB variable names
MAIN_FILES = {
    "z500": ("Geopotential_500_hPa.grib", "z"),
    "msl": ("Mean_sea_level_pressure.grib", "msl"),
    "t2m": ("temperature.grib", "t2m"),
    "u250": ("U_component_of_wind.grib", None),
    "v250": ("V_component_of_wind.grib", None),
    "swvl1": ("Volumetric_soil_water_layer_1.grib", None),
    "tp": ("precipitation.grib", "tp"),
    "sro": ("Surface_runoff.grib", "sro"),
}

# Actual September supplement filenames
SUPPLEMENT_FILES = {
    "tp": [
        "precipitation_sep_2026.grib",
        "Total_precipitation_September_2026.grib",
    ],
    "sro": [
        "Surface_runoff_sep_2026.grib",
        "Surface_runoff_September_2026.grib",
    ],
}

ACCUMULATED_VARIABLES = {"tp", "sro"}

# ------------------------------------------------------------
# 2. CHECK INPUTS
# ------------------------------------------------------------
if not ERA5_DIR.exists():
    raise FileNotFoundError(f"ERA5 folder not found: {ERA5_DIR}")
if not INDEX_FILE.exists():
    raise FileNotFoundError(f"Index workbook not found: {INDEX_FILE}")

indices = pd.read_excel(INDEX_FILE)
indices.columns = [str(c).strip() for c in indices.columns]
required = ["date"] + INDEX_COLUMNS
missing = [c for c in required if c not in indices.columns]
if missing:
    raise ValueError(f"Missing columns in index workbook: {missing}")

indices["date"] = pd.to_datetime(indices["date"], errors="coerce")
indices = indices.dropna(subset=["date"]).copy()
for col in INDEX_COLUMNS:
    indices[col] = pd.to_numeric(indices[col], errors="coerce")

indices["month"] = indices["date"].dt.to_period("M")
duplicate_mask = indices["month"].duplicated(keep=False)
duplicate_report = indices.loc[duplicate_mask].copy()
indices = (
    indices.sort_values("date")
    .drop_duplicates("month", keep="last")
    [["month"] + INDEX_COLUMNS]
)

# ------------------------------------------------------------
# 3. LOCATE FILES BY EXACT NAME
# ------------------------------------------------------------
all_gribs = [
    p for p in ERA5_DIR.rglob("*")
    if p.is_file()
    and p.suffix.lower() in {".grib", ".grb", ".grib2"}
]
files_by_name = {}
for p in all_gribs:
    files_by_name.setdefault(p.name.lower(), []).append(p)

def find_exact_file(filename):
    matches = files_by_name.get(filename.lower(), [])
    if len(matches) == 0:
        return None
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple files named {filename}: "
            + "; ".join(str(p) for p in matches)
        )
    return matches[0]

selected_files = []
for var, (filename, expected_var) in MAIN_FILES.items():
    path = find_exact_file(filename)
    if path is None:
        selected_files.append({
            "file": filename,
            "variable": var,
            "role": "main",
            "status": "MISSING",
            "details": "Exact filename not found in ERA5 folder",
        })
    else:
        selected_files.append({
            "file": str(path),
            "variable": var,
            "role": "main",
            "status": "FOUND",
            "details": "",
        })

for var, names in SUPPLEMENT_FILES.items():
    found = []
    for filename in names:
        path = find_exact_file(filename)
        if path is not None:
            found.append(path)
    if len(found) > 1:
        raise RuntimeError(
            f"More than one September supplement found for {var}: "
            + "; ".join(str(p) for p in found)
            + "\nKeep only the intended September supplement in the folder "
              "or edit SUPPLEMENT_FILES to select the correct one."
        )
    if found:
        selected_files.append({
            "file": str(found[0]),
            "variable": var,
            "role": "supplement",
            "status": "FOUND",
            "details": "Expected to contribute September 2026 only",
        })
    else:
        selected_files.append({
            "file": " OR ".join(names),
            "variable": var,
            "role": "supplement",
            "status": "MISSING",
            "details": "No matching September supplement found",
        })

# ------------------------------------------------------------
# 4. READ GRIB AND CALCULATE WEIGHTED GLOBAL MEANS
# Supports both time-varying main files and 2-D September layers
# ------------------------------------------------------------
def weighted_global_mean(da, latitudes, lat_name, lon_name):
    weights_1d = np.cos(np.deg2rad(latitudes))
    weights_1d = np.clip(weights_1d, 0, None)
    weights = xr.DataArray(
        weights_1d,
        dims=[lat_name],
        coords={lat_name: da[lat_name]}
    )
    numerator = (da * weights).sum(
        dim=[lat_name, lon_name], skipna=True
    )
    denominator = weights.where(da.notnull()).sum(
        dim=[lat_name, lon_name], skipna=True
    )
    return numerator / denominator

def extract_monthly_global_mean(path, expected_variable, var_code):
    ds = xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={"indexpath": ""}
    )
    try:
        lat_name = next(
            (n for n in ("latitude", "lat") if n in ds.coords), None
        )
        lon_name = next(
            (n for n in ("longitude", "lon") if n in ds.coords), None
        )
        if lat_name is None or lon_name is None:
            raise ValueError("Latitude/longitude coordinates not found.")

        if expected_variable and expected_variable in ds.data_vars:
            variable_name = expected_variable
        else:
            candidates = [
                name for name, da0 in ds.data_vars.items()
                if lat_name in da0.dims and lon_name in da0.dims
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Cannot identify variable uniquely: {candidates}"
                )
            variable_name = candidates[0]

        da = ds[variable_name].astype("float64")

        # Remove singleton dimensions unrelated to the spatial grid.
        for dim in list(da.dims):
            if dim not in (lat_name, lon_name, "time", "valid_time"):
                if da.sizes[dim] == 1:
                    da = da.isel({dim: 0})
                else:
                    raise ValueError(
                        f"Unexpected non-singleton dimension: "
                        f"{dim}={da.sizes[dim]}"
                    )

        # CASE A: 2-D layer (September supplements)
        if lat_name in da.dims and lon_name in da.dims and da.ndim == 2:
            mean_value = weighted_global_mean(
                da, ds[lat_name].values, lat_name, lon_name
            ).item()
            month = pd.Period("2026-09", freq="M")
            monthly = pd.Series([mean_value], index=[month], dtype=float)
            attrs = ds[variable_name].attrs
            metadata = {
                "variable_name": variable_name,
                "units": str(attrs.get("units", "unknown")),
                "long_name": str(attrs.get("long_name", variable_name)),
                "start_timestamp": (
                    str(ds["valid_time"].values)
                    if "valid_time" in ds.coords else ""
                ),
                "end_timestamp": (
                    str(ds["valid_time"].values)
                    if "valid_time" in ds.coords else ""
                ),
                "start_month": "2026-09",
                "end_month": "2026-09",
                "n_records": 1,
                "n_months": 1,
                "months_with_multiple_records": 0,
                "max_records_in_month": 1,
                "aggregation": (
                    "2-D September layer; cosine(latitude)-weighted "
                    "global mean; temporal accumulation NOT inferred "
                    "from filename alone — verify valid_time / units / "
                    "accumulation semantics before publication"
                ),
            }
            return monthly, metadata

        # CASE B: time-varying main file
        time_dim = next(
            (n for n in ("time", "valid_time") if n in da.dims), None
        )
        if time_dim is None:
            raise ValueError(
                f"No usable time dimension. Dimensions: {dict(ds.sizes)}"
            )

        if (
            "valid_time" in ds.coords
            and ds["valid_time"].dims == (time_dim,)
        ):
            timestamps = ds["valid_time"].values
        elif time_dim in ds.coords:
            timestamps = ds[time_dim].values
        else:
            raise ValueError("No timestamp coordinate available.")

        da = da.transpose(time_dim, lat_name, lon_name)
        global_mean = weighted_global_mean(
            da, ds[lat_name].values, lat_name, lon_name
        )
        values = np.asarray(global_mean.values).reshape(-1)
        timestamps = pd.to_datetime(
            np.asarray(timestamps).reshape(-1), errors="coerce"
        )
        if len(values) != len(timestamps):
            raise ValueError("Timestamp/value count mismatch.")

        frame = pd.DataFrame({
            "timestamp": timestamps,
            "value": values
        }).dropna(subset=["timestamp", "value"])
        frame["month"] = frame["timestamp"].dt.to_period("M")
        timestamp_counts = frame.groupby("month").size()

        if var_code in ACCUMULATED_VARIABLES:
            monthly = frame.groupby("month")["value"].sum(min_count=1)
            aggregation = (
                "sum of main-file records by valid-time month; "
                "confirm records are non-overlapping accumulated amounts"
            )
        else:
            monthly = frame.groupby("month")["value"].mean()
            aggregation = "mean of records by valid-time month"

        attrs = ds[variable_name].attrs
        metadata = {
            "variable_name": variable_name,
            "units": str(attrs.get("units", "unknown")),
            "long_name": str(attrs.get("long_name", variable_name)),
            "start_timestamp": str(frame["timestamp"].min()),
            "end_timestamp": str(frame["timestamp"].max()),
            "start_month": str(monthly.index.min()) if len(monthly) else "",
            "end_month": str(monthly.index.max()) if len(monthly) else "",
            "n_records": len(frame),
            "n_months": len(monthly),
            "months_with_multiple_records": int(
                (timestamp_counts > 1).sum()
            ),
            "max_records_in_month": int(timestamp_counts.max())
                if len(timestamp_counts) else 0,
            "aggregation": aggregation,
        }
        return monthly, metadata
    finally:
        ds.close()

# ------------------------------------------------------------
# 5. READ FILES AND REPLACE SEPTEMBER WITH THE 2-D LAYERS
# ------------------------------------------------------------
audit_rows = []
metadata_rows = []
series_parts = {}

for item in selected_files:
    var = item["variable"]
    role = item["role"]
    if item["status"] == "MISSING":
        audit_rows.append(item.copy())
        continue

    path = Path(item["file"])
    try:
        expected_var = {
            "tp": "tp",
            "sro": "sro",
            "z500": "z",
            "msl": "msl",
            "t2m": "t2m",
        }.get(var)

        monthly, meta = extract_monthly_global_mean(
            path=path,
            expected_variable=expected_var,
            var_code=var
        )

        if role == "supplement":
            september = pd.Period("2026-09", freq="M")
            if september not in monthly.index:
                raise ValueError(
                    "Supplement did not produce the September 2026 value."
                )
            monthly = monthly.loc[[september]]

        series_parts.setdefault(var, {})
        if role in series_parts[var]:
            raise ValueError(
                f"Duplicate {role} input for variable {var}."
            )
        series_parts[var][role] = monthly

        audit_rows.append({
            **item,
            "status": "READ",
            "details": (
                f"Variable={meta['variable_name']}; "
                f"units={meta['units']}; "
                f"months={meta['start_month']} to {meta['end_month']}; "
                f"records={meta['n_records']}; "
                f"aggregation={meta['aggregation']}"
            )
        })
        metadata_rows.append({
            "file": path.name,
            "variable": var,
            "role": role,
            **meta,
            "status": "READ",
        })
    except Exception as exc:
        audit_rows.append({
            **item,
            "status": "ERROR",
            "details": repr(exc),
        })
        # Strict requirement: any failure reading a September supplement
        # must stop the entire analysis with a clear error.
        if role == "supplement":
            raise RuntimeError(
                f"Failed to read September supplement for variable '{var}' "
                f"from file '{path}'. Analysis stopped to avoid using "
                f"incomplete or unsubstituted data.\nOriginal error: {exc}"
            ) from exc

file_audit = pd.DataFrame(audit_rows)

monthly_series = {}
for var, parts in series_parts.items():
    main = parts.get("main", pd.Series(dtype=float)).copy()
    supplement = parts.get("supplement", pd.Series(dtype=float))
    if len(supplement):
        september = pd.Period("2026-09", freq="M")
        # Replace September only; never add the supplement to the main value.
        main = main[main.index != september]
        main = pd.concat([main, supplement])
    monthly_series[var] = main.sort_index()
    monthly_series[var] = monthly_series[var][
        ~monthly_series[var].index.duplicated(keep="last")
    ]

print("\nFILE AUDIT")
print(file_audit.to_string(index=False))

if not monthly_series:
    raise RuntimeError(
        "No ERA5 series were read successfully. See FILE AUDIT."
    )

# ------------------------------------------------------------
# 6. JOIN WITH CLIMATE INDICES
# (Fixed: construct climate DataFrame from monthly_series)
# ------------------------------------------------------------
climate = pd.DataFrame(monthly_series)
climate.index.name = "month"
climate = climate.reset_index()
# Guarantee consistent Period[M] dtype
climate["month"] = pd.PeriodIndex(climate["month"], freq="M")

data = indices.merge(climate, on="month", how="inner")
data = data.sort_values("month").reset_index(drop=True)

if data.empty:
    raise RuntimeError(
        "No overlapping months between the climate index workbook and ERA5. "
        "Check month labels in both datasets."
    )

data["date"] = data["month"].dt.to_timestamp()
data["year"] = data["date"].dt.year
data["calendar_month"] = data["date"].dt.month
climate_variables = list(monthly_series.keys())

# ------------------------------------------------------------
# 7. MONTH-OF-YEAR ANOMALIES RELATIVE TO 1991-2020
# ------------------------------------------------------------
baseline_rows = data[data["year"].between(1991, 2020)]
if baseline_rows.empty:
    raise RuntimeError(
        "No overlapping data in baseline period 1991-2020."
    )
baseline = baseline_rows.groupby("calendar_month")[
    climate_variables
].mean()

for var in climate_variables:
    data[var + "_global_anom"] = (
        data[var] - data["calendar_month"].map(baseline[var])
    )
anomaly_variables = [v + "_global_anom" for v in climate_variables]

# ------------------------------------------------------------
# 8. PEARSON / SPEARMAN CORRELATIONS AND FDR
# ------------------------------------------------------------
correlation_rows = []
for index_name in INDEX_COLUMNS:
    for response in anomaly_variables:
        pair = data[[index_name, response]].dropna()
        n = len(pair)
        r = p = rho = p_s = np.nan
        if (
            n >= 10
            and pair[index_name].nunique() > 1
            and pair[response].nunique() > 1
        ):
            r, p = pearsonr(pair[index_name], pair[response])
            rho, p_s = spearmanr(pair[index_name], pair[response])
        correlation_rows.append({
            "index": index_name,
            "response": response,
            "n_months": n,
            "pearson_r": r,
            "pearson_p": p,
            "spearman_rho": rho,
            "spearman_p": p_s,
        })

correlations = pd.DataFrame(correlation_rows)
for p_col, q_col in [
    ("pearson_p", "pearson_FDR_q"),
    ("spearman_p", "spearman_FDR_q"),
]:
    correlations[q_col] = np.nan
    valid = correlations[p_col].notna()
    if valid.any():
        correlations.loc[valid, q_col] = multipletests(
            correlations.loc[valid, p_col],
            method="fdr_bh"
        )[1]

# ------------------------------------------------------------
# 9. EXPLORATORY MULTIVARIABLE OLS
# ------------------------------------------------------------
regression_rows = []
for response in anomaly_variables:
    sub = data[[response] + INDEX_COLUMNS].dropna()
    if len(sub) < 30:
        regression_rows.append({
            "response": response,
            "status": "Skipped: fewer than 30 complete months",
            "n_months": len(sub),
        })
        continue
    X = sm.add_constant(sub[INDEX_COLUMNS], has_constant="add")
    y = sub[response]
    try:
        model = sm.OLS(y, X).fit()
        for term in model.params.index:
            regression_rows.append({
                "response": response,
                "term": term,
                "n_months": int(model.nobs),
                "coefficient": model.params[term],
                "standard_error": model.bse[term],
                "p_value": model.pvalues[term],
                "R_squared": model.rsquared,
                "adjusted_R_squared": model.rsquared_adj,
                "model_p_value": model.f_pvalue,
                "status": (
                    "Exploratory OLS; serial dependence and "
                    "multicollinearity not corrected"
                ),
            })
    except Exception as exc:
        regression_rows.append({
            "response": response,
            "n_months": len(sub),
            "status": f"ERROR: {exc}",
        })
regression = pd.DataFrame(regression_rows)

# ------------------------------------------------------------
# 10. JUNE-SEPTEMBER HISTORICAL SUMMARY
# ------------------------------------------------------------
season = data[data["calendar_month"].isin([6, 7, 8, 9])].copy()
season_summary = (
    season.groupby("year")[anomaly_variables]
    .mean()
    .reset_index()
)
season_summary["period_label"] = np.select(
    [
        season_summary["year"].eq(2026),
        season_summary["year"].between(1991, 2020),
    ],
    ["2026", "1991-2020"],
    default="Other historical years",
)
year_2026 = data[data["year"] == 2026].copy()

# ------------------------------------------------------------
# 11. DATA QUALITY AND MONTH COVERAGE
# ------------------------------------------------------------
quality_rows = []
for col in INDEX_COLUMNS + climate_variables + anomaly_variables:
    if col not in data.columns:
        continue
    s = data[col]
    quality_rows.append({
        "column": col,
        "n_rows": len(s),
        "n_valid": int(s.notna().sum()),
        "n_missing": int(s.isna().sum()),
        "minimum": s.min(),
        "mean": s.mean(),
        "maximum": s.max(),
    })
quality = pd.DataFrame(quality_rows)

expected_months = pd.period_range(
    data["month"].min(),
    data["month"].max(),
    freq="M"
)
observed_months = set(pd.PeriodIndex(data["month"], freq="M"))
missing_months = sorted(set(expected_months) - observed_months)
missing_month_report = pd.DataFrame({
    "missing_month": [str(m) for m in missing_months]
})

coverage_rows = []
for var, s in monthly_series.items():
    valid_months = set(s.dropna().index)
    absent = sorted(set(expected_months) - valid_months)
    coverage_rows.append({
        "variable": var,
        "first_month": str(s.index.min()) if len(s) else "",
        "last_month": str(s.index.max()) if len(s) else "",
        "n_months": int(s.notna().sum()),
        "missing_months_in_full_range": len(absent),
        "missing_month_list": ", ".join(str(m) for m in absent),
    })
coverage = pd.DataFrame(coverage_rows)

# ------------------------------------------------------------
# 12. METHODS AND QC NOTES
# ------------------------------------------------------------
methods = pd.DataFrame([
    ["Scope",
     "Temporal correlations and exploratory OLS using cosine(latitude)-"
     "weighted global monthly means."],
    ["Spatial analysis",
     "This workbook does not calculate historical pixel-by-pixel "
     "correlations from gridded TIFFs."],
    ["Anomalies",
     "Global-mean monthly anomalies use calendar-month means from "
     "the overlapping 1991-2020 baseline."],
    ["Existing TIFFs",
     "Existing anomaly TIFFs are not modified or reprocessed."],
    ["Time labels",
     "The GRIB valid_time coordinate is used when available along the "
     "time dimension to assign observations to calendar months."],
    ["TP/SRO aggregation",
     "Multiple records in a calendar month are summed for tp/sro. "
     "Confirm that records are non-overlapping accumulated amounts; "
     "do not use inferential results until verified."],
    ["September supplements",
     "Only September 2026 is taken from each 2-D supplement and replaces "
     "that month in the corresponding main series. Accumulation "
     "semantics are NOT inferred from the filename alone."],
    ["FDR",
     "Benjamini-Hochberg FDR is applied across the reported correlation "
     "tests."],
    ["Temporal dependence",
     "Ordinary Pearson and OLS p-values do not correct for temporal "
     "autocorrelation."],
    ["Regression",
     "The climate indices may be collinear; inspect multicollinearity "
     "before interpreting individual coefficients."],
    ["Causality",
     "Correlation does not establish causal attribution to El Niño."],
    ["Publication status",
     "Exploratory results require QC of GRIB accumulation semantics, "
     "coverage, and temporal dependence before manuscript use."],
], columns=["topic", "note"])

# ------------------------------------------------------------
# 13. WRITE WORKBOOK
# ------------------------------------------------------------
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    data.to_excel(writer, sheet_name="Monthly_Global_Data", index=False)
    correlations.to_excel(writer, sheet_name="Correlations_FDR", index=False)
    regression.to_excel(writer, sheet_name="OLS_Regression", index=False)
    season_summary.to_excel(writer, sheet_name="Jun_Sep_History", index=False)
    year_2026.to_excel(writer, sheet_name="Year_2026", index=False)
    file_audit.to_excel(writer, sheet_name="File_Audit", index=False)
    pd.DataFrame(metadata_rows).to_excel(
        writer, sheet_name="GRIB_Metadata", index=False
    )
    quality.to_excel(writer, sheet_name="Data_Quality", index=False)
    coverage.to_excel(writer, sheet_name="Variable_Coverage", index=False)
    missing_month_report.to_excel(
        writer, sheet_name="Missing_Months", index=False
    )
    duplicate_report.to_excel(
        writer, sheet_name="Duplicate_Index_Months", index=False
    )
    methods.to_excel(writer, sheet_name="Methods_Notes", index=False)

    for ws in writer.book.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cells in ws.columns:
            max_length = max(
                len(str(cell.value)) if cell.value is not None else 0
                for cell in cells
            )
            ws.column_dimensions[
                cells[0].column_letter
            ].width = min(max(max_length + 2, 12), 48)

# ------------------------------------------------------------
# 14. SUMMARY
# ------------------------------------------------------------
print("\n" + "=" * 68)
print("GLOBAL EL NINO 2026 STATISTICAL ANALYSIS FINISHED")
print("=" * 68)
print("Output:", OUTPUT_FILE)
print("Joined months:", len(data))
print("Variables read:", climate_variables)
print("Index columns:", INDEX_COLUMNS)
print("Missing months in joined range:", len(missing_months))
print("\nReview these sheets first:")
print("1. File_Audit")
print("2. GRIB_Metadata")
print("3. Variable_Coverage")
print("4. Data_Quality")
print("5. Methods_Notes")
print("\nIMPORTANT: Verify TP/SRO accumulation semantics before publication.")
