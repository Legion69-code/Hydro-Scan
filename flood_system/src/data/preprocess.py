"""
Phase 2 — Preprocessing pipeline
- Sentinel-1 SAR: radiometric calibration, Lee speckle filter, dB conversion
- Sentinel-2 Optical: cloud masking (SCL band), band selection, normalisation
- Common: reproject to EPSG:4326, tile to 256×256 patches with overlap
"""

import os
import json
import yaml
import numpy as np
import rasterio
import cv2
from pathlib import Path
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.windows import Window
import logging

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

TARGET_CRS = "EPSG:4326"


# ─── Utility ───────────────────────────────────────────────────────────────────

def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def reproject_raster(src_path: str, dst_path: str, target_crs: str = TARGET_CRS) -> None:
    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, target_crs, src.width, src.height, *src.bounds
        )
        meta = src.meta.copy()
        meta.update({"crs": target_crs, "transform": transform,
                      "width": width, "height": height})

        with rasterio.open(dst_path, "w", **meta) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=Resampling.bilinear,
                )
    log.info(f"Reprojected → {dst_path}")


# ─── Sentinel-1 SAR Processing ─────────────────────────────────────────────────

def lee_filter(band: np.ndarray, size: int = 7) -> np.ndarray:
    """Lee speckle filter using local statistics."""
    mean = cv2.boxFilter(band, -1, (size, size))
    sqr_mean = cv2.boxFilter(band ** 2, -1, (size, size))
    variance = sqr_mean - mean ** 2
    noise_var = np.mean(variance)
    weight = variance / (variance + noise_var + 1e-10)
    return mean + weight * (band - mean)


def process_sentinel1_array(bands: np.ndarray, already_db: bool = False) -> np.ndarray:
    """
    Core SAR processing on an in-memory (C, H, W) array: Lee filter + normalise
    to [0, 1] per band, converting linear backscatter to dB first unless the
    source already provides dB values.

    Pulled out of process_sentinel1() so any other ingestion path (e.g. GEE,
    whose COPERNICUS/S1_GRD collection already serves calibrated dB values —
    already_db=True there) produces numerically consistent input to the model
    instead of quietly drifting from what it was trained on.
    """
    processed = np.zeros_like(bands, dtype=np.float32)
    for i, b in enumerate(bands):
        if already_db:
            b_db = b
        else:
            b = np.clip(b, 1e-6, None)
            b_db = 10 * np.log10(b)          # linear → dB
        b_filtered = lee_filter(b_db)
        b_norm = (b_filtered - b_filtered.min()) / (
            b_filtered.max() - b_filtered.min() + 1e-10
        )
        processed[i] = b_norm
    return processed


def process_sentinel1(tif_path: str, out_path: str) -> None:
    """
    Read VV + VH bands, apply Lee filter, convert to dB,
    normalise to [0, 1], save as 2-band GeoTIFF.
    """
    with rasterio.open(tif_path) as src:
        bands = src.read().astype(np.float32)  # shape: (C, H, W)
        meta  = src.meta.copy()

    processed = process_sentinel1_array(bands, already_db=False)

    if processed.shape[0] < 2:
        processed = np.repeat(processed, 2, axis=0)

    meta.update({"count": 2, "dtype": "float32"})
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(processed[:2])
    log.info(f"SAR processed → {out_path}")


# ─── Sentinel-2 Optical Processing ─────────────────────────────────────────────

SCL_VALID = {4, 5, 6, 7}  # Vegetation, bare soil, water, unclassified (cloud-free)

def cloud_mask_s2(scl_band: np.ndarray) -> np.ndarray:
    """Return boolean mask: True = valid (cloud-free) pixel."""
    mask = np.zeros(scl_band.shape, dtype=bool)
    for val in SCL_VALID:
        mask |= (scl_band == val)
    return mask


def process_sentinel2(tif_path: str, scl_path: str, out_path: str,
                       band_indices: list = None) -> None:
    """
    Select bands B2,B3,B4,B8 (indices 1,2,3,7 in 0-based),
    apply SCL cloud mask, normalise to [0,1].
    """
    if band_indices is None:
        band_indices = [1, 2, 3, 7]   # B2 B3 B4 B8

    with rasterio.open(tif_path) as src:
        bands = src.read(
            [i + 1 for i in band_indices]
        ).astype(np.float32)
        meta = src.meta.copy()

    with rasterio.open(scl_path) as scl_src:
        scl = scl_src.read(1)

    valid = cloud_mask_s2(scl)
    bands[:, ~valid] = np.nan

    # Per-band normalise ignoring NaN
    for i in range(bands.shape[0]):
        b = bands[i]
        lo, hi = np.nanmin(b), np.nanmax(b)
        bands[i] = (b - lo) / (hi - lo + 1e-10)

    meta.update({"count": len(band_indices), "dtype": "float32", "nodata": np.nan})
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(bands)
    log.info(f"Optical processed → {out_path}")


# ─── Tiling ─────────────────────────────────────────────────────────────────────

def tile_raster(
    src_path: str,
    out_dir: str,
    tile_size: int = 256,
    overlap: int = 32,
    prefix: str = "tile",
) -> list:
    """
    Slice a GeoTIFF into overlapping tiles.
    Returns list of tile metadata dicts (path, row, col, window).
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tile_meta = []

    with rasterio.open(src_path) as src:
        meta  = src.meta.copy()
        H, W  = src.height, src.width
        step  = tile_size - overlap
        rows  = range(0, H - tile_size + 1, step)
        cols  = range(0, W - tile_size + 1, step)

        for r, row_off in enumerate(rows):
            for c, col_off in enumerate(cols):
                win  = Window(col_off, row_off, tile_size, tile_size)
                data = src.read(window=win)

                # Skip tiles that are mostly NaN/no-data
                if np.isnan(data).mean() > 0.5:
                    continue

                fname = f"{prefix}_r{r:04d}_c{c:04d}.tif"
                fpath = os.path.join(out_dir, fname)

                tile_transform = src.window_transform(win)
                tile_meta_dict = meta.copy()
                tile_meta_dict.update({
                    "height": tile_size,
                    "width":  tile_size,
                    "transform": tile_transform,
                })
                with rasterio.open(fpath, "w", **tile_meta_dict) as dst:
                    dst.write(data)

                tile_meta.append({
                    "path": fpath,
                    "row": r, "col": c,
                    "row_off": row_off, "col_off": col_off,
                })

    log.info(f"Tiled {len(tile_meta)} patches → {out_dir}")

    # Save catalogue
    catalogue_path = os.path.join(out_dir, "tile_catalogue.json")
    with open(catalogue_path, "w") as f:
        json.dump(tile_meta, f, indent=2)

    return tile_meta


# ─── Main pipeline ──────────────────────────────────────────────────────────────

def run_preprocessing_pipeline(config_path="config.yaml") -> None:
    cfg       = load_config(config_path)
    raw_dir   = cfg["paths"]["raw_data"]
    proc_dir  = cfg["paths"]["processed_data"]
    tile_cfg  = cfg["tile"]
    Path(proc_dir).mkdir(parents=True, exist_ok=True)

    # --- SAR ---
    s1_raw_dir  = Path(raw_dir) / "sentinel1"
    s1_proc_dir = Path(proc_dir) / "sentinel1"
    s1_proc_dir.mkdir(parents=True, exist_ok=True)

    for sar_tif in s1_raw_dir.glob("**/*.tif"):
        proc_path = s1_proc_dir / sar_tif.name
        process_sentinel1(str(sar_tif), str(proc_path))
        tile_raster(
            str(proc_path),
            str(s1_proc_dir / "tiles"),
            tile_size=tile_cfg["size"],
            overlap=tile_cfg["overlap"],
            prefix=sar_tif.stem,
        )

    # --- Optical ---
    s2_raw_dir  = Path(raw_dir) / "sentinel2"
    s2_proc_dir = Path(proc_dir) / "sentinel2"
    s2_proc_dir.mkdir(parents=True, exist_ok=True)

    for opt_tif in s2_raw_dir.glob("**/*B02*.tif"):
        scl_path = str(opt_tif).replace("B02", "SCL")
        if not Path(scl_path).exists():
            log.warning(f"SCL not found for {opt_tif.name}, skipping.")
            continue
        proc_path = s2_proc_dir / opt_tif.name
        process_sentinel2(str(opt_tif), scl_path, str(proc_path))
        tile_raster(
            str(proc_path),
            str(s2_proc_dir / "tiles"),
            tile_size=tile_cfg["size"],
            overlap=tile_cfg["overlap"],
            prefix=opt_tif.stem,
        )


if __name__ == "__main__":
    run_preprocessing_pipeline()
