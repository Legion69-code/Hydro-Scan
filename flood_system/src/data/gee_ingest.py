"""
Phase 1b — Google Earth Engine multi-period ingestion.

Given an AOI and three requested dates (before / during / after a flood),
this module:
  1. Searches Earth Engine for a usable Sentinel-1 SAR scene near each date,
     widening the search window on a miss (never a single fixed date).
  2. If no SAR scene is found, falls back to a cloud-filtered Sentinel-2
     scene and an NDWI water threshold instead — a different real method on
     real data, clearly labeled, not a fabricated placeholder.
  3. If NEITHER sensor has anything usable after exhausting the widest
     search window, that period is reported as "no_data" — nothing is
     invented to fill the gap (see landcover_fetch.py's synthetic fallback
     for the failure mode this deliberately avoids).
  4. Feeds the 'during' period's flood/water mask into the *existing*
     overlay -> assessment -> map -> report pipeline unchanged, so every fix
     already made to that pipeline (channel-shape sanity check, synthetic
     land-cover disclosure, etc.) applies automatically here too.

One-time local setup required before this will run (see check_gee_auth.py
in the project root):
  1. earthengine-api is already in requirements.txt.
  2. Register/select a Google Cloud project with the Earth Engine API
     enabled, and put its ID in config.yaml under gee.project.
  3. Run `earthengine authenticate` (or `python -c "import ee; ee.Authenticate()"`)
     once on this machine — this opens a browser OAuth flow tied to your
     Google account and cannot be done from an automated script.

Known limitations (not fixed here, flagged so they're not mistaken for bugs
elsewhere):
  - Uses ee.Image.getDownloadURL() for direct pixel downloads, which is
    fine for AOIs up to roughly city/tile scale at 10 m resolution but will
    raise an error from Earth Engine for very large AOIs — shrink the AOI
    or raise gee.download_scale_m in config.yaml if that happens. A very
    large AOI would need the async Export.image.toDrive/toCloudStorage
    flow instead, which is NOT implemented here.
  - The trained model's sliding-window inference (src/model/inference.py)
    needs the input raster to be at least one tile (config tile.size, e.g.
    256 px) in each dimension — an AOI smaller than roughly
    tile.size * download_scale_m metres across (default ~2.56 km) will
    silently produce an all-zero prediction rather than erroring. A guard
    below raises instead, so this shows up as a clear error, not a quiet
    empty result.
"""

import os
import json
import logging
import tempfile
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import requests
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import array_bounds
import yaml

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


# ─── Earth Engine session ───────────────────────────────────────────────────

_ee_ready = False


def ensure_ee(cfg: dict):
    """Initialise the Earth Engine Python API once per process. See the
    module docstring for the one-time local setup this depends on."""
    global _ee_ready
    import ee

    if _ee_ready:
        return ee

    project = (cfg.get("gee") or {}).get("project") or None
    try:
        ee.Initialize(project=project)
    except Exception as e:
        raise RuntimeError(
            "Local Earth Engine authentication is not active. "
            f"Error: {e}. Run `python check_gee_auth.py` to authenticate your Google Cloud account, "
            "or use the Web Code Editor copy script."
        )
    _ee_ready = True
    log.info(f"Earth Engine initialised (project={project or 'default'}).")
    return ee


# ─── Windowed scene search ───────────────────────────────────────────────────

def _date_window(center_date: str, days: int) -> tuple:
    center = datetime.strptime(center_date, "%Y-%m-%d")
    start = (center - timedelta(days=days)).strftime("%Y-%m-%d")
    end = (center + timedelta(days=days)).strftime("%Y-%m-%d")
    return start, end


def find_s1_image(ee, aoi, center_date: str, window_days_list: list):
    """Expanding-window search for a Sentinel-1 GRD IW VV+VH scene.
    Returns (ee.Image or None, window_info dict or None)."""
    for days in window_days_list:
        start, end = _date_window(center_date, days)
        coll = (ee.ImageCollection("COPERNICUS/S1_GRD")
                  .filterBounds(aoi)
                  .filterDate(start, end)
                  .filter(ee.Filter.eq("instrumentMode", "IW"))
                  .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                  .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                  .select(["VV", "VH"]))
        count = coll.size().getInfo()
        if count > 0:
            log.info(f"S1: found {count} scene(s) within +/-{days}d of {center_date}")
            return coll.mosaic().clip(aoi), {"start": start, "end": end, "days": days, "scene_count": count}
    return None, None


def find_s2_image(ee, aoi, center_date: str, window_days_list: list, cloud_max: float = 30):
    """Expanding-window search for a cloud-filtered Sentinel-2 SR scene.
    Picks the single least-cloudy scene (not a mosaic) so the SCL-derived
    cloud mask stays coherent with the pixels it's applied to."""
    for days in window_days_list:
        start, end = _date_window(center_date, days)
        coll = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                  .filterBounds(aoi)
                  .filterDate(start, end)
                  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_max))
                  .select(["B2", "B3", "B4", "B8", "SCL"]))
        count = coll.size().getInfo()
        if count > 0:
            log.info(f"S2: found {count} scene(s) (<{cloud_max}% cloud) within +/-{days}d of {center_date}")
            best = coll.sort("CLOUDY_PIXEL_PERCENTAGE").first()
            return best.clip(aoi), {"start": start, "end": end, "days": days, "scene_count": count}
    return None, None


# ─── Download / visualise ────────────────────────────────────────────────────

def download_geotiff(image, aoi, bands: list, scale: int, out_path: str) -> str:
    """Direct getDownloadURL() fetch. Fine for AOIs up to roughly city/tile
    scale at 10 m resolution — a very large AOI will raise a clear error
    from Earth Engine asking for a smaller region (the async Export flow
    for bigger areas is not implemented here, see module docstring)."""
    url = image.select(bands).getDownloadURL({
        "region": aoi, "scale": scale, "crs": "EPSG:4326", "format": "GEO_TIFF",
    })
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(resp.content)
    return out_path


def save_thumbnail(image, aoi, vis_params: dict, out_path: str, dimensions: int = 640) -> str:
    """Cheap PNG preview via getThumbURL — no need to download full pixel
    data just to look at an image."""
    url = image.getThumbURL({**vis_params, "region": aoi, "dimensions": dimensions, "format": "png"})
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(resp.content)
    return out_path


# ─── Optical-only fallback detection ─────────────────────────────────────────

def ndwi_water_mask(optical_tif_path: str, threshold: float = 0.0) -> tuple:
    """NDWI = (Green - NIR) / (Green + NIR); water where NDWI >= threshold.
    Bands in the downloaded tif follow the requested order B2,B3,B4,B8, so
    band 2 = B3 (green), band 4 = B8 (NIR). This is a standard, simple
    remote-sensing water index — NOT the trained deep model, and is only
    used when no SAR scene was found (see module docstring)."""
    with rasterio.open(optical_tif_path) as src:
        green = src.read(2).astype(np.float32)
        nir = src.read(4).astype(np.float32)
        meta = src.meta.copy()
    ndwi = (green - nir) / (green + nir + 1e-6)
    binary = (ndwi >= threshold).astype(np.uint8)
    return binary, meta


# ─── Permanent water reference (doesn't need a 'before' scene) ──────────────

def permanent_water_mask(ee, aoi_bbox: list, target_meta: dict, scale: int, occurrence_min: float = 50) -> np.ndarray:
    """JRC Global Surface Water 'occurrence' band (% of time 1984-2021 a
    pixel was water), thresholded and reprojected onto target_meta's grid.
    Used to separate NEW flood inundation from already-existing rivers and
    lakes. This is a static reference dataset, so — unlike a 'before'
    satellite pass — it's always available."""
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
    h, w = target_meta["height"], target_meta["width"]
    transform = target_meta["transform"]
    left, bottom, right, top = array_bounds(h, w, transform)
    ee_aoi = ee.Geometry.Rectangle([left, bottom, right, top])

    resp = requests.get(gsw.getDownloadURL({
        "region": ee_aoi, "scale": scale, "crs": "EPSG:4326", "format": "GEO_TIFF",
    }), timeout=120)
    resp.raise_for_status()

    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
        tmp.write(resp.content)
        tmp_path = tmp.name
    try:
        aligned = np.zeros((h, w), dtype=np.float32)
        with rasterio.open(tmp_path) as src:
            reproject(
                source=rasterio.band(src, 1), destination=aligned,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=transform, dst_crs=target_meta["crs"],
                resampling=Resampling.bilinear,
            )
    finally:
        os.unlink(tmp_path)
    return aligned >= occurrence_min


# ─── Per-period fetch + detect ───────────────────────────────────────────────

def fetch_and_detect_period(ee, aoi, center_date: str, label: str, cfg: dict,
                             out_dir: str, model=None) -> dict:
    """
    Fetch imagery for one labelled period (before/during/after) and run
    flood/water detection on it if a usable scene was found.

    Returns a JSON-safe dict — no rasterio meta objects, CRS, or Affine
    transforms in the returned value (those aren't picklable to JSON); if a
    caller needs the mask's spatial metadata, re-open mask_path with
    rasterio rather than threading meta through this dict.
    """
    gee_cfg = cfg.get("gee", {}) or {}
    windows = gee_cfg.get("search_window_days", [3, 7, 14, 30])
    cloud_max = gee_cfg.get("s2_cloud_max", 30)
    ndwi_thr = gee_cfg.get("ndwi_threshold", 0.0)
    scale = gee_cfg.get("download_scale_m", 10)
    tile_size = cfg["tile"]["size"]

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    result = {
        "label": label, "requested_date": center_date, "status": "no_data",
        "method_used": None, "bands_used": None, "source_window": None,
        "thumbnail_path": None, "water_pct": None, "mask_path": None,
    }

    # 1. Try SAR first — cloud-independent, and matches what the model trained on.
    s1_img, s1_window = find_s1_image(ee, aoi, center_date, windows)
    if s1_img is not None:
        thumb_path = os.path.join(out_dir, f"{label}_sar_thumb.png")
        try:
            save_thumbnail(s1_img.select("VV"), aoi, {"min": -25, "max": 0}, thumb_path)
            result["thumbnail_path"] = thumb_path
        except Exception as e:
            log.warning(f"{label}: SAR thumbnail failed ({e}), continuing without it.")

        raw_tif = os.path.join(out_dir, f"{label}_sar_raw.tif")
        download_geotiff(s1_img, aoi, ["VV", "VH"], scale, raw_tif)

        with rasterio.open(raw_tif) as src:
            bands = src.read().astype(np.float32)
            meta = src.meta.copy()
            h, w = src.height, src.width

        from src.data.preprocess import process_sentinel1_array
        # GEE's COPERNICUS/S1_GRD is already calibrated to dB, unlike the raw
        # linear-amplitude CDSE downloads process_sentinel1() normally sees.
        processed = process_sentinel1_array(bands, already_db=True)
        proc_tif = os.path.join(out_dir, f"{label}_sar_processed.tif")
        meta.update({"count": 2, "dtype": "float32"})
        with rasterio.open(proc_tif, "w", **meta) as dst:
            dst.write(processed[:2])

        result.update({"status": "ok", "method_used": "sar_unet" if model is not None else "sar_fetched_only",
                        "bands_used": ["VV", "VH"], "source_window": s1_window})

        if model is None:
            log.warning(f"{label}: SAR fetched but no trained model available — skipping classification.")
            return result

        if h < tile_size or w < tile_size:
            raise RuntimeError(
                f"{label}: downloaded SAR extent ({h}x{w}px) is smaller than one model "
                f"tile ({tile_size}px). AOI is too small for this scale — widen the AOI "
                f"(>= ~{tile_size * scale}m across) or lower gee.download_scale_m."
            )

        from src.model.inference import sliding_window_inference, save_mask
        tile_cfg = cfg["tile"]
        mc = cfg["model"]
        prob_map, binary, out_meta = sliding_window_inference(
            model, proc_tif, tile_size=tile_cfg["size"], overlap=tile_cfg["overlap"],
            threshold=mc["threshold"],
        )
        mask_path = os.path.join(out_dir, f"{label}_mask.tif")
        save_mask(prob_map, binary, out_meta, mask_path)
        result.update({"mask_path": mask_path, "water_pct": round(float(binary.mean() * 100), 2)})
        return result

    # 2. Fall back to optical NDWI — a different, simpler, real method; never a substitute
    #    for the trained model's judgement, so it's tagged distinctly downstream.
    s2_img, s2_window = find_s2_image(ee, aoi, center_date, windows, cloud_max=cloud_max)
    if s2_img is not None:
        thumb_path = os.path.join(out_dir, f"{label}_optical_thumb.png")
        try:
            save_thumbnail(s2_img, aoi, {"bands": ["B4", "B3", "B2"], "min": 0, "max": 3000}, thumb_path)
            result["thumbnail_path"] = thumb_path
        except Exception as e:
            log.warning(f"{label}: optical thumbnail failed ({e}), continuing without it.")

        raw_tif = os.path.join(out_dir, f"{label}_optical_raw.tif")
        download_geotiff(s2_img, aoi, ["B2", "B3", "B4", "B8"], scale, raw_tif)
        binary, meta = ndwi_water_mask(raw_tif, threshold=ndwi_thr)

        mask_path = os.path.join(out_dir, f"{label}_mask.tif")
        out_meta = meta.copy()
        out_meta.update({"count": 2, "dtype": "float32"})
        with rasterio.open(mask_path, "w", **out_meta) as dst:
            dst.write(binary.astype(np.float32), 1)  # no model confidence here — "probability" band mirrors binary
            dst.write(binary.astype(np.float32), 2)

        result.update({
            "status": "ok", "method_used": "optical_ndwi", "bands_used": ["B2", "B3", "B4", "B8"],
            "source_window": s2_window, "mask_path": mask_path,
            "water_pct": round(float(binary.mean() * 100), 2),
        })
        return result

    # 3. Neither sensor found anything within the widest window — graceful "no data".
    #    Nothing is fabricated to fill the gap.
    result["windows_tried"] = windows
    log.warning(f"{label}: no SAR or cloud-free optical scene found within +/-{windows[-1]}d of {center_date}.")
    return result


# ─── Top-level orchestrator ──────────────────────────────────────────────────

def _save_ingestion_summary(summary: dict, out_dir: str) -> str:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(out_dir, "ingestion_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    return path


def run_gee_event(aoi_bbox: list, before_date: str, during_date: str, after_date: str,
                   event_id: str, config_path: str = "config.yaml") -> dict:
    """
    Fetch + process + detect flood inundation for a before/during/after AOI
    event via Earth Engine, then feed the 'during' result into the existing
    overlay -> assessment -> map -> report pipeline exactly like a normal
    event (run_overlay_pipeline / run_assessment_pipeline / generate_map /
    generate_pdf_report are reused unchanged).

    Returns the assessment dict on success (status fields inside indicate
    whether any period had to fall back to NDWI or came back with no data),
    or a minimal {"overall_status": "no_data" | "no_model", ...} summary if
    the 'during' period couldn't be assessed at all.
    """
    cfg = load_config(config_path)
    ee = ensure_ee(cfg)
    aoi = ee.Geometry.Rectangle(aoi_bbox)

    paths = cfg["paths"]
    gee_out_dir = os.path.join(paths["outputs"], "gee_ingestion", event_id)

    model = None
    model_path = os.path.join(paths["model_weights"], "final_model.keras")
    if Path(model_path).exists():
        from src.model.inference import load_model
        model = load_model(model_path)
    else:
        log.warning(f"No trained model at {model_path} — imagery will be fetched/visualised but not classified.")

    periods = {}
    for label, date in [("before", before_date), ("during", during_date), ("after", after_date)]:
        if not date:
            continue
        log.info(f"-- {label.upper()} ({date}) --")
        periods[label] = fetch_and_detect_period(ee, aoi, date, label, cfg, gee_out_dir, model=model)

    ingestion_summary = {
        "event_id": event_id, "aoi": aoi_bbox,
        "periods": periods, "generated_at": datetime.now().isoformat(),
    }

    if model is None:
        ingestion_summary["overall_status"] = "no_model"
        _save_ingestion_summary(ingestion_summary, gee_out_dir)
        return ingestion_summary

    during = periods.get("during")
    if during is None or during["status"] != "ok" or not during.get("mask_path"):
        ingestion_summary["overall_status"] = "no_data"
        log.warning(f"No usable 'during' data — cannot assess flooding for {event_id}.")
        _save_ingestion_summary(ingestion_summary, gee_out_dir)
        return ingestion_summary

    # Subtract permanent water (JRC GSW) so the assessment reflects NEW
    # inundation rather than existing rivers/lakes. Doesn't require a
    # successful 'before' scene — it's a static reference dataset.
    try:
        with rasterio.open(during["mask_path"]) as src:
            prob = src.read(1)
            binary = src.read(2) if src.count >= 2 else src.read(1)
            during_meta = src.meta.copy()

        gee_cfg = cfg.get("gee", {}) or {}
        perm_water = permanent_water_mask(
            ee, aoi_bbox, during_meta,
            scale=gee_cfg.get("download_scale_m", 10),
            occurrence_min=gee_cfg.get("permanent_water_occurrence_min", 50),
        )
        new_inundation = ((binary > 0) & (~perm_water)).astype(np.float32)
        with rasterio.open(during["mask_path"], "w", **during_meta) as dst:
            dst.write(prob, 1)
            dst.write(new_inundation, 2)
        during["new_inundation_pct"] = round(float(new_inundation.mean() * 100), 2)
        periods["during"] = during
    except Exception as e:
        log.warning(f"Permanent-water masking skipped ({e}) — using raw detection unmasked.")

    ingestion_summary["overall_status"] = "ok"
    ingestion_summary["periods"] = periods
    _save_ingestion_summary(ingestion_summary, gee_out_dir)

    # ── Feed the 'during' mask into the existing, already-fixed pipeline ───
    from src.gis.overlay import run_overlay_pipeline
    from src.assessment.impact import run_assessment_pipeline, save_assessment
    from src.gis.map_generator import generate_map
    from src.reports.pdf_report import generate_pdf_report

    lc_path = os.path.join(paths["land_cover"], "land_cover_final.tif")
    overlay_dir = os.path.join(paths["outputs"], "overlay")
    df, flood_gdf, overlay_paths, land_cover_source = run_overlay_pipeline(
        during["mask_path"], lc_path, overlay_dir, event_id, config_path
    )

    assessment_dir = os.path.join(paths["outputs"], "assessment")
    assessment = run_assessment_pipeline(
        overlay_paths["csv"], assessment_dir, event_id, during_date,
        config_path=config_path, land_cover_source=land_cover_source,
    )
    assessment["gee_ingestion"] = ingestion_summary
    save_assessment(assessment, assessment_dir)

    map_path = os.path.join(paths["outputs"], f"{event_id}_map.html")
    generate_map(overlay_paths["geojson"], overlay_paths["csv"], map_path, event_id, during_date, config_path)

    report_dir = os.path.join(paths["outputs"], "reports")
    generate_pdf_report(assessment, df, report_dir)

    log.info(f"GEE event complete: {event_id} -- risk {assessment['overall_risk']}, "
             f"{assessment['total_flood_km2']} km^2")
    return assessment


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fetch + assess a before/during/after flood event via Earth Engine")
    parser.add_argument("--aoi", nargs=4, type=float, required=True, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    parser.add_argument("--before", default=None, help="YYYY-MM-DD")
    parser.add_argument("--during", required=True, help="YYYY-MM-DD")
    parser.add_argument("--after", default=None, help="YYYY-MM-DD")
    parser.add_argument("--event_id", default=None)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    event_id = args.event_id or f"gee_event_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    result = run_gee_event(args.aoi, args.before, args.during, args.after, event_id, args.config)
    print(json.dumps(result, indent=2, default=str))
