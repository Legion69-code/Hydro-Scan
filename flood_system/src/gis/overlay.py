"""
Phase 4 — Land Cover GIS Overlay
Overlays the flood mask with land cover data to determine
how much of each category (Urban, Agriculture, Forest, Water, Barren)
is affected by flooding.
"""

import os
import yaml
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import shapes
import geopandas as gpd
import pandas as pd
from shapely.geometry import shape, mapping
from pathlib import Path
import logging

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_flood_mask(mask_path: str) -> tuple:
    with rasterio.open(mask_path) as src:
        if src.count >= 2:
            binary = src.read(2)
        else:
            binary = src.read(1)
        meta = src.meta.copy()
    binary = np.where(binary > 0, 1, 0).astype(np.uint8)
    log.info(f"Flood mask loaded: {binary.shape}, flood pixels: {binary.sum()}")
    return binary, meta


def load_land_cover(lc_path: str, target_meta: dict) -> tuple:
    """Returns (land_cover_array, source_tag) — see fetch_dynamic_worldcover."""
    from src.gis.landcover_fetch import fetch_dynamic_worldcover
    aligned, source = fetch_dynamic_worldcover(target_meta, local_lc_path=lc_path)
    log.info(f"Land cover ready ({source}): {aligned.shape}, non-zero pixels: {(aligned > 0).sum()}")
    if source == "synthetic_estimate":
        log.warning("Land cover for this event is a SYNTHETIC ESTIMATE, not real ESA WorldCover data.")
    return aligned, source


def pixel_area_km2(transform) -> float:
    pixel_deg  = abs(transform[0])
    km_per_deg = 111.0
    return (pixel_deg * km_per_deg) ** 2


def overlay_analysis(flood_mask, land_cover, transform, class_map) -> pd.DataFrame:
    px_area = pixel_area_km2(transform)
    rows = []
    for class_id, class_name in class_map.items():
        class_id    = int(class_id)
        lc_mask     = (land_cover == class_id)
        total_px    = int(lc_mask.sum())
        flooded_px  = int((lc_mask & (flood_mask == 1)).sum())
        total_km2   = round(total_px  * px_area, 4)
        flooded_km2 = round(flooded_px * px_area, 4)
        flood_pct   = round((flooded_px / total_px * 100) if total_px > 0 else 0, 2)
        rows.append({
            "class_id":    class_id,
            "class_name":  class_name,
            "total_px":    total_px,
            "flooded_px":  flooded_px,
            "total_km2":   total_km2,
            "flooded_km2": flooded_km2,
            "flood_pct":   flood_pct,
        })

    df = pd.DataFrame(rows).sort_values("flooded_km2", ascending=False)
    log.info(f"\n{df.to_string(index=False)}")
    return df


def vectorise_flood_mask(flood_mask, meta, land_cover=None, class_map=None, colors=None, simplify_tolerance=0.0001):
    """
    Vectorise flood pixels classified by the underlying land cover type.
    Produces polygons with class_id, class_name, color, and risk_level attributes
    for multi-colored GIS mapping.
    """
    if class_map is None:
        class_map = {0: "Unknown", 1: "Urban", 2: "Agriculture", 3: "Forest", 4: "Water", 5: "Barren"}
    if colors is None:
        colors = {0: "#888888", 1: "#E05C2D", 2: "#F5C842", 3: "#2D8A3E", 4: "#2B7DD6", 5: "#C8A96E"}

    c_map = {int(k): v for k, v in colors.items()}
    c_map.update({str(k): v for k, v in colors.items()})

    cls_map = {int(k): v for k, v in class_map.items()}
    cls_map.update({str(k): v for k, v in class_map.items()})

    risk_lookup = {
        1: "Critical",
        2: "High",
        3: "Medium",
        4: "High",
        5: "Low",
        0: "Low",
    }

    geometries = []
    class_ids = []
    class_names = []
    feature_colors = []
    risk_levels = []

    if land_cover is not None:
        # Intersect flood mask with land cover: only pixels with flood_mask == 1 keep their land cover class ID
        inundated_lc = np.where(flood_mask == 1, land_cover, 0).astype(np.uint8)

        for geom, val in shapes(inundated_lc, mask=(flood_mask == 1), transform=meta["transform"]):
            cid = int(val)
            cname = cls_map.get(cid, "Unknown")
            poly = shape(geom).simplify(simplify_tolerance)
            if not poly.is_empty:
                geometries.append(poly)
                class_ids.append(cid)
                class_names.append(cname)
                feature_colors.append(c_map.get(cid, "#2B7DD6"))
                risk_levels.append(risk_lookup.get(cid, "Medium"))
    else:
        for geom, val in shapes(flood_mask, transform=meta["transform"]):
            if val == 1:
                poly = shape(geom).simplify(simplify_tolerance)
                if not poly.is_empty:
                    geometries.append(poly)
                    class_ids.append(4)
                    class_names.append("Water")
                    feature_colors.append("#2B7DD6")
                    risk_levels.append("High")

    gdf = gpd.GeoDataFrame({
        "class_id": class_ids,
        "class_name": class_names,
        "color": feature_colors,
        "risk_level": risk_levels,
        "geometry": geometries
    }, crs=meta["crs"])

    log.info(f"Vectorised: {len(gdf)} raw flood polygons across {len(set(class_names))} land cover categories")

    # High-Performance Web GIS Optimization:
    # Filter sub-pixel speckles and retain top significant flood bodies per land cover class
    if len(gdf) > 3500:
        log.info(f"Optimizing {len(gdf)} raw polygons for high-performance browser rendering...")
        gdf["_area"] = gdf.geometry.area
        max_per_class = max(500, 3500 // max(len(gdf["class_id"].unique()), 1))
        balanced = []
        for cid, group in gdf.groupby("class_id"):
            sorted_g = group.sort_values("_area", ascending=False).head(max_per_class)
            balanced.append(sorted_g)
        gdf = gpd.GeoDataFrame(pd.concat(balanced, ignore_index=True), crs=gdf.crs)
        gdf["geometry"] = gdf.geometry.simplify(0.0002)
        gdf = gdf[~gdf.geometry.is_empty].drop(columns=["_area"])
        log.info(f"Optimized to {len(gdf)} clean, significant flood polygons for instantaneous web rendering")

    return gdf


def save_overlay_results(df, flood_gdf, output_dir, event_id="event_001"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    csv_path     = os.path.join(output_dir, f"{event_id}_impact_stats.csv")
    geojson_path = os.path.join(output_dir, f"{event_id}_flood_polygons.geojson")
    gpkg_path    = os.path.join(output_dir, f"{event_id}_flood_overlay.gpkg")

    df.to_csv(csv_path, index=False)
    flood_gdf.to_file(geojson_path, driver="GeoJSON")
    flood_gdf.to_file(gpkg_path, driver="GPKG", layer="flood_mask")

    log.info(f"CSV     → {csv_path}")
    log.info(f"GeoJSON → {geojson_path}")
    log.info(f"GPKG    → {gpkg_path}")
    return {"csv": csv_path, "geojson": geojson_path, "gpkg": gpkg_path}


def run_overlay_pipeline(flood_mask_path, land_cover_path, output_dir,
                          event_id="event_001", config_path="config.yaml"):
    cfg       = load_config(config_path)
    class_map = cfg["land_cover"]["classes"]
    colors    = cfg["land_cover"].get("colors")

    flood_mask, flood_meta       = load_flood_mask(flood_mask_path)
    land_cover, land_cover_source = load_land_cover(land_cover_path, flood_meta)
    df         = overlay_analysis(flood_mask, land_cover, flood_meta["transform"], class_map)
    flood_gdf  = vectorise_flood_mask(
        flood_mask, flood_meta, land_cover=land_cover,
        class_map=class_map, colors=colors
    )
    paths      = save_overlay_results(df, flood_gdf, output_dir, event_id)
    return df, flood_gdf, paths, land_cover_source


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask",      required=True)
    parser.add_argument("--landcover", required=True)
    parser.add_argument("--output",    default="outputs/overlay")
    parser.add_argument("--event_id",  default="event_001")
    parser.add_argument("--config",    default="config.yaml")
    args = parser.parse_args()
    df, gdf, paths, land_cover_source = run_overlay_pipeline(
        args.mask, args.landcover,
        args.output, args.event_id, args.config
    )
    print(df.to_string(index=False))
    print(f"Land cover source: {land_cover_source}")
