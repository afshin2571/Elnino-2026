# ============================================================
# GLOBAL EL NINO 2026 — SPATIAL FDR CORRECTION (MONTHLY)
# Applies Benjamini-Hochberg FDR on the 9 monthly correlation maps
# ============================================================

from pathlib import Path
import numpy as np
import rioxarray
from statsmodels.stats.multitest import multipletests
import warnings

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------
IN_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Pixel_Correlation")
OUT_DIR = Path(r"C:\ElNino2026_Outputs\05_Paper_Ready\Pixel_Correlation_Monthly_FDR")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIABLES = ["tp", "t2m", "z500"]

print("Starting spatial FDR correction for MONTHLY maps...")
print(f"Input folder : {IN_DIR}")
print(f"Output folder: {OUT_DIR}\n")

for var in VARIABLES:
    print(f"Processing {var.upper()}")

    corr_file = IN_DIR / f"{var}_corr_NINO34.tif"
    pval_file = IN_DIR / f"{var}_pval_NINO34.tif"

    if not corr_file.exists() or not pval_file.exists():
        print(f"  ⚠️  Missing files for {var} — skipped")
        continue

    # Load
    r_map = rioxarray.open_rasterio(corr_file).squeeze()
    p_map = rioxarray.open_rasterio(pval_file).squeeze()

    # Flatten p-values
    p_flat = p_map.values.flatten()
    valid_mask = np.isfinite(p_flat)
    p_valid = p_flat[valid_mask]

    if len(p_valid) == 0:
        print("  No valid p-values — skipped")
        continue

    # Benjamini-Hochberg FDR
    reject, q_values, _, _ = multipletests(p_valid, method="fdr_bh", alpha=0.05)

    # Reconstruct q-map
    q_flat = np.full_like(p_flat, np.nan)
    q_flat[valid_mask] = q_values
    q_map = p_map.copy(data=q_flat.reshape(p_map.shape))
    q_map.name = f"{var}_monthly_FDR_q"

    # Significant correlation after FDR
    r_sig_fdr = r_map.where(q_map < 0.05)
    r_sig_fdr.name = f"{var}_corr_NINO34_sigFDR"

    # Save
    q_map.rio.to_raster(OUT_DIR / f"{var}_monthly_FDR_q.tif")
    r_sig_fdr.rio.to_raster(OUT_DIR / f"{var}_corr_NINO34_sigFDR.tif")

    n_sig = int(np.sum(q_map.values < 0.05))
    print(f"  → Significant cells after FDR: {n_sig:,}")
    print(f"  → Saved: {var}_monthly_FDR_q.tif")
    print(f"  → Saved: {var}_corr_NINO34_sigFDR.tif\n")

print("=" * 70)
print("MONTHLY SPATIAL FDR CORRECTION FINISHED")
print(f"All new files are in:\n  {OUT_DIR}")
print("=" * 70)
print("\nFiles created:")
print("  • *_monthly_FDR_q.tif          → map of FDR q-values")
print("  • *_corr_NINO34_sigFDR.tif     → correlation (only FDR-significant cells)")
