# Elnino-2026
Analysis code for “Early atmospheric extremes of the developing 2026 El Niño”
# Early atmospheric extremes of the developing 2026 El Niño

Analysis code supporting the study:

Early atmospheric extremes of the developing 2026 El Niño

## Summary

The developing 2026 El Niño produced unusually large global atmospheric anomalies by boreal summer and early autumn. This repository contains the Python workflows used to quantify its global footprint with ERA5 reanalysis and climate indices, compare it with the developing phases of 1982, 1997 and 2015, and separate long-term warming from interannual variability.

The analyses address:

- Extreme global-mean 2-m temperature and 500-hPa geopotential height anomalies in JJA and JAS relative to 1991–2020
- Links between Niño 3.4 and upper-level zonal wind and surface runoff, with a weak global-mean precipitation signal
- Spatial comparison of 2026 anomaly patterns with previous strong El Niño events
- Linear detrending to estimate the contribution of long-term warming

## Scripts (recommended run order)

| File | Description |
|------|-------------|
| 01_monthly_global_statistics.py | Monthly global means, correlations, FDR, OLS |
| 02_seasonal_global_statistics.py | Seasonal global-mean statistics (AMJ–JAS) |
| 03_spatial_FDR_seasonal.py | Spatial FDR correction (seasonal) |
| 04_spatial_FDR_monthly.py | Spatial FDR correction (monthly) |
| 05_regional_analysis.py | Regional analysis (Niño 3.4, Amazon, Sahel, etc.) |
| 06_regional_seasonal_anomalies.py | Regional seasonal anomaly time series |
| 07_historical_strong_events.py | Comparison with 1982, 1997 and 2015 |
| 08_spatial_pattern_comparison.py | Spatial pattern correlations vs historical events |
| 09_detrending_global_warming.py | Linear detrending / global-warming contribution |
| 10_sensitivity_baseline.py | Sensitivity to climatological baseline period |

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

## Citation

Code archived at Zenodo:https://doi.org/10.5281/zenodo.24670560

## Contact

Afshin Amiri — corresponding author  
afshin2571@gmail.com
