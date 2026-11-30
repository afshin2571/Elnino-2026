# ============================================================
# GLOBAL EL NINO 2026 — SPATIAL FDR CORRECTION
# Applies Benjamini-Hochberg FDR on existing seasonal p-value maps
# Output folder: Pixel_Correlation_Seasonal_FDR
# ============================================================

from pathlib import Path
import numpy as np
import xarray as xr
import rioxarray
from statsmodels.stats.multitest import multipletests
import warnings

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------
IN_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Pixel_Correlation_Seasonal")
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Pixel_Correlation_Seasonal_FDR")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIABLES = ["tp", "t2m", "z500"]
SEASONS = ["AMJ", "MJJ", "JJA", "JAS"]

print("Starting spatial FDR correction...")
print(f"Input folder : {IN_DIR}")
print(f"Output folder: {OUT_DIR}\n")

for var in VARIABLES:
    for season in SEASONS:
        print(f"Processing {var.upper()} — {season}")

        # File names from previous seasonal run
        corr_file = IN_DIR / f"{var}_{season}_corr_NINO34.tif"
        pval_file = IN_DIR / f"{var}_{season}_pval_NINO34.tif"

        if not corr_file.exists() or not pval_file.exists():
            print(f"  ⚠️  Missing files for {var} {season} — skipped")
            continue

        # Load data
        r_map = rioxarray.open_rasterio(corr_file).squeeze()
        p_map = rioxarray.open_rasterio(pval_file).squeeze()

        # Flatten for FDR (ignore NaNs)
        p_flat = p_map.values.flatten()
        valid_mask = np.isfinite(p_flat)
        p_valid = p_flat[valid_mask]

        if len(p_valid) == 0:
            print("  No valid p-values — skipped")
            continue

        # Benjamini-Hochberg FDR
        reject, q_values, _, _ = multipletests(p_valid, method="fdr_bh", alpha=0.05)

        # Reconstruct q-value map
        q_flat = np.full_like(p_flat, np.nan)
        q_flat[valid_mask] = q_values
        q_map = p_map.copy(data=q_flat.reshape(p_map.shape))
        q_map.name = f"{var}_{season}_FDR_q"

        # Significant correlation map (only where FDR q < 0.05)
        r_sig_fdr = r_map.where(q_map < 0.05)
        r_sig_fdr.name = f"{var}_{season}_corr_NINO34_sigFDR"

        # Save outputs
        q_map.rio.to_raster(OUT_DIR / f"{var}_{season}_FDR_q.tif")
        r_sig_fdr.rio.to_raster(OUT_DIR / f"{var}_{season}_corr_NINO34_sigFDR.tif")

        n_sig = int(np.sum(q_map.values < 0.05))
        print(f"  → Significant cells after FDR: {n_sig:,}")
        print(f"  → Saved: {var}_{season}_FDR_q.tif")
        print(f"  → Saved: {var}_{season}_corr_NINO34_sigFDR.tif\n")

print("=" * 70)
print("SPATIAL FDR CORRECTION FINISHED")
print(f"All new files are in:\n  {OUT_DIR}")
print("=" * 70)
print("\nFiles created for each variable & season:")
print("  • *_FDR_q.tif               → map of FDR q-values")
print("  • *_corr_NINO34_sigFDR.tif  → correlation map (only FDR-significant cells)")
