# Early atmospheric extremes of the developing 2026 El Niño

Analysis code supporting the study:

Early atmospheric extremes of the developing 2026 El Niño

## Summary

The developing 2026 El Niño produced unusually large global atmospheric anomalies by boreal summer and early autumn. This repository contains the Python workflows used to quantify its global footprint with ERA5 reanalysis and climate indices, compare it with the developing phases of 1982, 1997 and 2015, separate long-term warming from interannual variability, and produce revision analyses (full-record ranks, detrended correlations, lagged Niño regressions).

The analyses address:

- Extreme global-mean 2-m temperature and 500-hPa geopotential height anomalies in JJA and JAS relative to 1991–2020
- Ranks of 2026 over the full seasonal series, including comparison with 2023–2024 as a thermal-context benchmark
- Links between Niño 3.4 and circulation / land-surface variables, including concurrent correlations after linear detrending
- Grid-cell correlations and Benjamini–Hochberg FDR masking
- Regional anomalies in canonical El Niño-sensitive domains
- Comparison with the developing phases of 1982/83, 1997/98 and 2015/16
- Linear detrending and exploratory regressions of a linear trend plus lagged Niño 3.4
- Sensitivity to the climatological baseline period

## Scripts (recommended run order)

| File | Description |
|------|-------------|
| 01_monthly_global_statistics.py | Monthly global means, correlations, FDR, OLS |
| 02_seasonal_global_statistics.py | Seasonal global-mean statistics (AMJ–JAS) |
| 03_spatial_FDR_seasonal.py | Pixel-wise seasonal correlations vs Niño 3.4 and spatial FDR |
| 04_spatial_FDR_monthly.py | Pixel-wise monthly correlations vs Niño 3.4 and spatial FDR |
| 05_regional_analysis.py | Regional analysis (Niño 3.4, Maritime Continent, Amazon, Sahel, southern US, East Asia) |
| 06_regional_seasonal_anomalies.py | Regional seasonal anomaly time series |
| 07_historical_strong_events.py | Comparison with 1982, 1997 and 2015 |
| 08_spatial_pattern_comparison.py | Spatial pattern correlations vs historical events |
| 09_detrending_global_warming.py | Linear detrending / global-warming contribution |
| 10_sensitivity_baseline.py | Sensitivity to 1981–2010 vs 1991–2020 baseline |
| 11_detrended_seasonal_correlations_fdr.py | Seasonal correlations on linearly detrended series + FDR |
| 12_full_record_rank_with_2023_2024.py | Rank of 2026 in the full seasonal record and comparison with 2023–2024 |
| 13_lagged_nino34_correlations.py | Lagged correlations between Niño 3.4 and global-mean anomalies |
| 14_regression_trend_plus_lagged_nino.py | Regression of global anomalies on linear trend + lagged Niño 3.4; ENSO contribution |
| 15_full_record_rank_2026.py | Simpler full-record rank of 2026 t2m and Z500 |

Scripts 01–10 form the core analysis pipeline. Scripts 11–15 support manuscript revisions and supplementary tables on detrended associations, lag structure and full-record ranking. Script 15 overlaps conceptually with 12; 12 is preferred when 2023–2024 context is needed.

## Data sources

- ERA5 — Copernicus Climate Data Store: https://cds.climate.copernicus.eu/
- Climate indices (Niño 3.4, PDO, PNA, NAO, AO, AAO, DMI, etc.) — NOAA Climate Prediction Center and NOAA Physical Sciences Laboratory

Raw GRIB files are not redistributed here because of size and licensing. Obtain ERA5 from the CDS. Harmonized monthly index tables and statistical workbooks generated in this study are available from the corresponding author upon reasonable request.

## Requirements

- Python 3.10+
- numpy, pandas, xarray, scipy, statsmodels, matplotlib, openpyxl
- cfgrib / eccodes (for GRIB)

```bash
pip install numpy pandas xarray scipy statsmodels matplotlib cfgrib openpyxl
