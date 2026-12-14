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
- Trend-fit sensitivity (1981–2020 vs 1981–2025; linear vs quadratic) and 2026 residuals after detrending
- Detrended 2026 anomalies compared with the mean of 1982, 1997 and 2015, expressed in interannual standard deviations

## Scripts (recommended run order)

| File | Description |
|------|-------------|
| 01_monthly_global_statistics.py | Monthly global means, correlations, FDR, OLS |
| 02_seasonal_global_statistics.py | Seasonal global-mean statistics (AMJ–JAS) |
| 03_spatial_FDR_seasonal.py | Pixel-wise seasonal correlations vs Niño 3.4 and spatial FDR |
| 04_spatial_FDR_monthly.py | Pixel-wise monthly correlations vs Niño 3.4 and spatial FDR |
| 05_regional_analysis.py | Regional analysis (Niño 3.4, Maritime Continent, Amazon, Sahel, southern North America, East Asia) |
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
| 16_detrend_sensitivity_and_enso_regression.py | Trend-fit sensitivity (linear 1981–2020 / 1981–2025; quadratic 1981–2025) and OLS of seasonal anomalies on time + lagged Niño 3.4 |
| 17_detrended_2026_vs_historical_sd.py | Detrended 2026 vs mean of 1982/1997/2015 in units of interannual SD |

Scripts 01–10 form the core analysis pipeline.  
Scripts 11–15 support manuscript revisions and supplementary tables on detrended associations, lag structure and full-record ranking. Script 15 overlaps conceptually with 12; 12 is preferred when 2023–2024 context is needed.  
Scripts 16–17 extend the detrending / historical-comparison block: sensitivity of the residual to the trend specification, and a standardised (SD-unit) comparison of the 2026 residual with earlier strong events.

### Details for scripts 16 and 17

16_detrend_sensitivity_and_enso_regression.py
- Fits linear trends on 1981–2020 and 1981–2025, and a quadratic trend on 1981–2025, separately for JJA and JAS global-mean t2m and z500 anomalies.
- Strong El Niño onset years (1982, 1997, 2015) are retained in the fits.
- Evaluates each fitted trend at 2026 and reports the residual (observed − trend).
- Runs OLS of seasonal anomalies on a linear time term plus Niño 3.4 at lags 0, 3 and 4 months (training through 2025) and reports the 2026 ENSO contribution (± SE), R² and residual.
- Inputs:  
  - Seasonal workbook — sheet Seasonal_Means  
  - Monthly workbook — sheet Monthly_Global_Data (must contain a Niño 3.4 column and parseable year/month or date)
- Output:  
  Detrending_Sensitivity/Detrend_Sensitivity_and_ENSO_Regression.xlsx  
  Sheets: Trend_Sensitivity, OLS_Time_LagNino, Focus_t2m_lag3_4

17_detrended_2026_vs_historical_sd.py

- Removes the 1981–2020 linear trend from JJA/JAS t2m and z500 series.
- Compares the 2026 residual with the mean residual of 1982, 1997 and 2015.
- Expresses the difference in units of the interannual standard deviation of the detrended series (1981–2020).
- For z500, also reports the same quantities after conversion to geopotential height (m) using \(g = 9.80665\,\mathrm{m\,s^{-2}}\).
- Input: seasonal workbook — sheet Seasonal_Means
- Output:  
  Detrending_Sensitivity/Detrended_vs_Historical_in_SD.xlsx

Suggested run order after the core pipeline:

```bash
python 16_detrend_sensitivity_and_enso_regression.py
python 17_detrended_2026_vs_historical_sd.py
