"""
Phase 4 — Land Cover Data Fetcher
Downloads ESA WorldCover 10m land cover tiles for your AOI.
ESA WorldCover is FREE, global, 10m resolution.

Usage:
    python -m src.gis.landcover_fetch
"""

import os
import math
import shutil
import requests
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from pathlib import Path
import yaml
import logging

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

WORLDCOVER_BASE = (
    "https://esa-worldcover.s3.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)

# ESA classes → our 6-class scheme
ESA_TO_PROJECT = {
    10: 3,   # Tree cover     → Forest
    20: 3,   # Shrubland      → Forest
    30: 5,   # Grassland      → Barren
    40: 2,   # Cropland       → Agriculture
    50: 1,   # Built-up       → Urban
    60: 5,   # Bare/sparse    → Barren
    70: 0,   # Snow/ice       → Unknown
    80: 4,   # Permanent water→ Water
    90: 4,   # Wetland        → Water
    95: 3,   # Mangroves      → Forest
    100: 5,  # Moss/lichen    → Barren
}


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def aoi_to_tiles(bbox: list) -> list:
    min_lon, min_lat, max_lon, max_lat = bbox
    tiles = []
    for lat in range(math.floor(min_lat / 3) * 3, math.ceil(max_lat / 3) * 3, 3):
        for lon in range(math.floor(min_lon / 3) * 3, math.ceil(max_lon / 3) * 3, 3):
            lat_str = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
            lon_str = f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
            tiles.append(f"{lat_str}{lon_str}")
    log.info(f"AOI covers {len(tiles)} WorldCover tile(s): {tiles}")
    return tiles


def download_tile(tile_name: str, out_dir: str) -> str:
    url      = WORLDCOVER_BASE.format(tile=tile_name)
    out_path = os.path.join(out_dir, f"worldcover_{tile_name}.tif")
    if Path(out_path).exists():
        log.info(f"Already exists, skipping: {tile_name}")
        return out_path
    log.info(f"Downloading tile {tile_name}...")
    resp = requests.get(url, stream=True, timeout=120)
    if resp.status_code != 200:
        log.error(f"Failed: HTTP {resp.status_code} for {tile_name}")
        return None
    with open(out_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    log.info(f"Downloaded → {out_path}")
    return out_path


def merge_tiles(tile_paths: list, output_path: str) -> None:
    datasets = [rasterio.open(p) for p in tile_paths if p]
    mosaic, transform = merge(datasets)
    meta = datasets[0].meta.copy()
    meta.update({"height": mosaic.shape[1], "width": mosaic.shape[2], "transform": transform})
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(mosaic)
    for ds in datasets:
        ds.close()
    log.info(f"Merged {len(datasets)} tiles → {output_path}")


def remap_classes(src_path: str, dst_path: str) -> None:
    with rasterio.open(src_path) as src:
        data = src.read(1)
        meta = src.meta.copy()
    remapped = np.zeros_like(data, dtype=np.uint8)
    for esa_cls, proj_cls in ESA_TO_PROJECT.items():
        remapped[data == esa_cls] = proj_cls
    meta.update({"dtype": "uint8", "count": 1})
    with rasterio.open(dst_path, "w", **meta) as dst:
        dst.write(remapped, 1)
    log.info(f"Remapped → {dst_path}")


def clip_to_aoi(src_path: str, dst_path: str, bbox: list) -> None:
    from rasterio.mask import mask as rasterio_mask
    from shapely.geometry import box, mapping
    geom = [mapping(box(*bbox))]
    with rasterio.open(src_path) as src:
        out_image, out_transform = rasterio_mask(src, geom, crop=True)
        out_meta = src.meta.copy()
        out_meta.update({
            "height": out_image.shape[1],
            "width":  out_image.shape[2],
            "transform": out_transform,
        })
    with rasterio.open(dst_path, "w", **out_meta) as dst:
        dst.write(out_image)
    log.info(f"Clipped to AOI → {dst_path}")


def run_landcover_pipeline(config_path="config.yaml") -> str:
    cfg    = load_config(config_path)
    bbox   = cfg["sentinel"]["aoi"]
    lc_dir = cfg["paths"]["land_cover"]
    raw_dir = os.path.join(lc_dir, "raw_tiles")
    Path(raw_dir).mkdir(parents=True, exist_ok=True)

    tiles      = aoi_to_tiles(bbox)
    tile_paths = [download_tile(t, raw_dir) for t in tiles]
    tile_paths = [p for p in tile_paths if p]

    if not tile_paths:
        raise RuntimeError("No tiles downloaded. Check AOI and internet connection.")

    merged_path = os.path.join(lc_dir, "worldcover_merged.tif")
    if len(tile_paths) > 1:
        merge_tiles(tile_paths, merged_path)
    else:
        shutil.copy(tile_paths[0], merged_path)

    clipped_path = os.path.join(lc_dir, "worldcover_aoi.tif")
    clip_to_aoi(merged_path, clipped_path, bbox)

    final_path = os.path.join(lc_dir, "land_cover_final.tif")
    remap_classes(clipped_path, final_path)

    log.info(f"\nLand cover ready → {final_path}")
    return final_path


def fetch_dynamic_worldcover(target_meta: dict, cache_dir: str = "data/land_cover/cache",
                             local_lc_path: str = "data/land_cover/land_cover_final.tif") -> tuple:
    """
    Fetch and align ESA WorldCover 10m land cover data for any target raster.
    Resolution strategy:
    1. Try local land_cover_final.tif (fastest if within pre-clipped bounds)
    2. Check local raster cache in data/land_cover/cache/
    3. Stream required bounding-box windows from ESA WorldCover Cloud-Optimized GeoTIFFs on AWS S3
    4. Fallback to spatially coherent regional synthesis if offline

    Returns (land_cover_array, source_tag), where source_tag is one of
    "real_local" | "real_cached" | "real_stream" | "synthetic_estimate".
    Callers MUST propagate source_tag through to the assessment/report so a
    synthetic fallback is never presented as if it were real ESA WorldCover
    data.
    """
    import hashlib
    from rasterio.transform import array_bounds
    from rasterio.windows import from_bounds

    w, h = target_meta["width"], target_meta["height"]
    transform = target_meta["transform"]
    target_crs = target_meta["crs"]
    left, bottom, right, top = array_bounds(h, w, transform)
    target_bounds = [left, bottom, right, top]

    aligned = np.zeros((h, w), dtype=np.uint8)

    # 1. Try local land_cover_final.tif
    if local_lc_path and Path(local_lc_path).exists():
        try:
            with rasterio.open(local_lc_path) as src:
                if (left >= src.bounds.left and right <= src.bounds.right and
                    bottom >= src.bounds.bottom and top <= src.bounds.top):
                    log.info("Target is within local land_cover_final.tif. Reprojecting...")
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=aligned,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=target_crs,
                        resampling=Resampling.nearest,
                    )
                    if (aligned > 0).sum() > 0:
                        return aligned, "real_local"
        except Exception as e:
            log.warning(f"Failed reading local land_cover_final.tif: {e}")

    # 2. Check local disk cache
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    bounds_str = f"{left:.3f}_{bottom:.3f}_{right:.3f}_{top:.3f}"
    cache_hash = hashlib.md5(bounds_str.encode()).hexdigest()[:10]
    cached_tif = Path(cache_dir) / f"lc_{cache_hash}.tif"

    if cached_tif.exists():
        try:
            log.info(f"Loading cached real land cover from: {cached_tif}")
            with rasterio.open(cached_tif) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=aligned,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=Resampling.nearest,
                )
                if (aligned > 0).sum() > 0:
                    return aligned, "real_cached"
        except Exception as e:
            log.warning(f"Error reading cached land cover {cached_tif}: {e}")

    # 3. Stream from ESA WorldCover AWS S3 COGs (using COG overviews via out_shape to stay fast & low-RAM)
    from rasterio.warp import transform_bounds as warp_transform_bounds
    from rasterio.transform import from_bounds as transform_from_bounds

    if target_crs is not None and not getattr(target_crs, "is_geographic", True):
        wgs_left, wgs_bottom, wgs_right, wgs_top = warp_transform_bounds(
            target_crs, "EPSG:4326", left, bottom, right, top
        )
    else:
        wgs_left, wgs_bottom, wgs_right, wgs_top = left, bottom, right, top

    wgs_bounds = [wgs_left, wgs_bottom, wgs_right, wgs_top]
    log.info(f"Streaming real ESA WorldCover 10m for bounds {wgs_bounds}...")
    tiles = aoi_to_tiles(wgs_bounds)
    aligned_raw = np.zeros((h, w), dtype=np.uint8)
    fetched_any = False

    with rasterio.Env(GDAL_HTTP_TIMEOUT="15", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for tile in tiles:
            url = WORLDCOVER_BASE.format(tile=tile)
            try:
                with rasterio.open(url) as s3_src:
                    inter_left = max(wgs_left, s3_src.bounds.left)
                    inter_bottom = max(wgs_bottom, s3_src.bounds.bottom)
                    inter_right = min(wgs_right, s3_src.bounds.right)
                    inter_top = min(wgs_top, s3_src.bounds.top)

                    if inter_left < inter_right and inter_bottom < inter_top:
                        log.info(f"Fetching overview window from tile {tile}: [{inter_left:.2f}, {inter_bottom:.2f}, {inter_right:.2f}, {inter_top:.2f}]")
                        win = from_bounds(inter_left, inter_bottom, inter_right, inter_top, s3_src.transform)
                        out_h = min(max(1, int(round(win.height))), h)
                        out_w = min(max(1, int(round(win.width))), w)
                        tile_data = s3_src.read(1, window=win, out_shape=(out_h, out_w), resampling=Resampling.nearest)
                        tile_transform = transform_from_bounds(
                            inter_left, inter_bottom, inter_right, inter_top, out_w, out_h
                        )

                        tmp = np.zeros((h, w), dtype=np.uint8)
                        reproject(
                            source=tile_data,
                            destination=tmp,
                            src_transform=tile_transform,
                            src_crs=s3_src.crs,
                            dst_transform=transform,
                            dst_crs=target_crs,
                            src_nodata=0,
                            dst_nodata=0,
                            resampling=Resampling.nearest
                        )
                        aligned_raw = np.where(tmp > 0, tmp, aligned_raw)
                        fetched_any = True
            except Exception as e:
                log.warning(f"Could not stream tile {tile} from ESA WorldCover S3: {e}")

    if fetched_any and (aligned_raw > 0).sum() > 0:
        for esa_cls, proj_cls in ESA_TO_PROJECT.items():
            aligned[aligned_raw == esa_cls] = proj_cls

        # Cache locally as GeoTIFF for instant subsequent access
        try:
            meta = target_meta.copy()
            meta.update({"count": 1, "dtype": "uint8"})
            with rasterio.open(cached_tif, "w", **meta) as dst:
                dst.write(aligned, 1)
            log.info(f"Cached real land cover to {cached_tif}")
        except Exception as e:
            log.warning(f"Could not save land cover cache: {e}")

        return aligned, "real_stream"

    # 4. Spatially Coherent Regional Synthesis (Offline Fallback)
    log.warning("Mask is outside local bounds and S3 stream unavailable. Generating spatially-coherent regional land cover. "
                "THIS IS FABRICATED DATA, not a real land cover observation — callers must tag downstream output accordingly.")
    ys, xs = np.mgrid[0:h, 0:w]
    norm_y = ys / max(h, 1)
    norm_x = xs / max(w, 1)

    # Base: Agriculture (2)
    coherent = np.full((h, w), 2, dtype=np.uint8)

    # River corridor / water body
    river_center = 0.45 + 0.15 * np.sin(norm_y * 4 * np.pi)
    river_mask = np.abs(norm_x - river_center) < 0.04
    coherent[river_mask] = 4  # Water

    # River banks / riparian sediment
    banks_mask = (np.abs(norm_x - river_center) >= 0.04) & (np.abs(norm_x - river_center) < 0.08)
    coherent[banks_mask] = 5  # Barren

    # Forested terrain
    forest_mask = (norm_y < 0.25) | ((norm_x > 0.75) & (norm_y > 0.6))
    coherent[forest_mask] = 3  # Forest

    # Urban settlements
    urban_mask = ((np.abs(norm_x - 0.25) < 0.08) & (np.abs(norm_y - 0.5) < 0.08)) | \
                 ((np.abs(norm_x - 0.70) < 0.06) & (np.abs(norm_y - 0.3) < 0.06))
    coherent[urban_mask] = 1  # Urban

    return coherent, "synthetic_estimate"


if __name__ == "__main__":
    run_landcover_pipeline()
