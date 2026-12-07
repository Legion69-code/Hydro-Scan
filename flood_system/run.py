"""
Master Pipeline Runner
Runs the entire Flood Impact Assessment System end to end.

Usage:
    # Full pipeline (download → preprocess → train → infer → assess → map → report)
    python run.py --full

    # Just infer + assess on an existing mask
    python run.py --infer --mask data/masks/flood_mask.tif --event_id event_001

    # Start the web app
    python run.py --serve
"""

import argparse
import os
import yaml
import logging
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def step(title: str):
    log.info(f"\n{'='*60}")
    log.info(f"  {title}")
    log.info(f"{'='*60}")


def run_full_pipeline(cfg: dict):
    paths = cfg["paths"]

    # Step 1: Download satellite data
    step("STEP 1 — Downloading Satellite Imagery")
    from src.data.download import run_download_pipeline
    run_download_pipeline()

    # Step 2: Preprocess
    step("STEP 2 — Preprocessing Imagery")
    from src.data.preprocess import run_preprocessing_pipeline
    run_preprocessing_pipeline()

    # Step 3: Download land cover
    step("STEP 3 — Fetching Land Cover (ESA WorldCover)")
    from src.gis.landcover_fetch import run_landcover_pipeline
    lc_path = run_landcover_pipeline()

    # Step 4: Train model
    step("STEP 4 — Training Flood Segmentation Model")
    from src.model.train import train
    model, history = train()

    # Step 5: Run inference on processed scenes/tiles
    step("STEP 5 — Running Inference")
    from src.model.inference import run_inference
    model_path = os.path.join(paths["model_weights"], "final_model.keras")
    proc_dir   = Path(paths["processed_data"]) / "sentinel1"

    tif_files = list(proc_dir.glob("*.tif"))
    if not tif_files and (proc_dir / "tiles").exists():
        tif_files = list((proc_dir / "tiles").glob("*.tif"))[:5]  # Take sample tiles

    for tif in tif_files:
        event_id  = f"event_{tif.stem}_{datetime.now().strftime('%Y%m%d')}"
        mask_path = os.path.join(paths["masks"], f"{event_id}_mask.tif")
        stats     = run_inference(str(tif), mask_path, model_path)
        log.info(f"Inference done for {tif.name}: {stats}")

        _run_assessment_chain(cfg, mask_path, lc_path, event_id)


def _run_assessment_chain(cfg, mask_path, lc_path, event_id,
                            event_date=None):
    """Overlay → Assess → Map → Report for one event."""
    paths      = cfg["paths"]
    event_date = event_date or datetime.now().strftime("%Y-%m-%d")

    # Overlay
    step(f"OVERLAY — {event_id}")
    from src.gis.overlay import run_overlay_pipeline
    overlay_dir = os.path.join(paths["outputs"], "overlay")
    df, flood_gdf, overlay_paths, land_cover_source = run_overlay_pipeline(
        mask_path, lc_path, overlay_dir, event_id
    )

    # Assessment
    step(f"ASSESSMENT — {event_id}")
    from src.assessment.impact import run_assessment_pipeline
    assessment_dir = os.path.join(paths["outputs"], "assessment")
    assessment = run_assessment_pipeline(
        overlay_paths["csv"], assessment_dir, event_id, event_date,
        land_cover_source=land_cover_source,
    )

    # Map
    step(f"MAP — {event_id}")
    from src.gis.map_generator import generate_map
    map_path = os.path.join(paths["outputs"], f"{event_id}_map.html")
    generate_map(
        overlay_paths["geojson"], overlay_paths["csv"],
        map_path, event_id, event_date
    )

    # PDF Report
    step(f"REPORT — {event_id}")
    from src.reports.pdf_report import generate_pdf_report
    report_dir = os.path.join(paths["outputs"], "reports")
    report_path = generate_pdf_report(assessment, df, report_dir)

    log.info(f"\n✅ Pipeline complete for {event_id}")
    log.info(f"   Risk Level : {assessment['overall_risk']}")
    log.info(f"   Flooded    : {assessment['total_flood_km2']} km²")
    log.info(f"   Map        : {map_path}")
    log.info(f"   Report     : {report_path}")
    return assessment


def run_inference_and_assess(cfg, image_path, event_id, event_date=None):
    """Run deep learning model on satellite image to produce flood mask, then run assessment."""
    lc_path    = os.path.join(cfg["paths"]["land_cover"], "land_cover_final.tif")
    model_path = os.path.join(cfg["paths"]["model_weights"], "final_model.keras")

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model weights not found at {model_path}. Run: python run.py --train"
        )

    step(f"AI INFERENCE — {event_id}")
    from src.model.inference import run_inference
    mask_dir = cfg["paths"]["masks"]
    Path(mask_dir).mkdir(parents=True, exist_ok=True)
    mask_path = os.path.join(mask_dir, f"{event_id}_mask.tif")

    stats = run_inference(image_path, mask_path, model_path)
    log.info(f"Model inference complete: {stats}")

    _run_assessment_chain(cfg, mask_path, lc_path, event_id, event_date)


def run_infer_only(cfg, mask_path, event_id, event_date=None):
    """Run assessment chain directly on an existing flood mask."""
    lc_path = os.path.join(cfg["paths"]["land_cover"], "land_cover_final.tif")
    _run_assessment_chain(cfg, mask_path, lc_path, event_id, event_date)


def run_train_only():
    from src.model.train import train
    train()


def run_server(cfg):
    from src.webapp.app import app
    fc = cfg["flask"]
    log.info(f"Starting Flask server on http://{fc['host']}:{fc['port']}")
    app.run(host=fc["host"], port=fc["port"], debug=fc["debug"])


def run_gee_event_cli(config_path, bbox, before, during, after, event_id):
    """AOI + before/during/after flood assessment fetched live via Earth
    Engine — see src/data/gee_ingest.py. Requires one-time local setup:
    run `python check_gee_auth.py` first."""
    from src.data.gee_ingest import run_gee_event
    if not bbox:
        raise SystemExit("--gee_event requires --bbox MIN_LON MIN_LAT MAX_LON MAX_LAT")
    if not during:
        raise SystemExit("--gee_event requires --during YYYY-MM-DD (before/after are optional)")
    event_id = event_id or f"gee_event_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    step(f"GEE EVENT — {event_id}")
    result = run_gee_event(bbox, before, during, after, event_id, config_path)
    status = result.get("overall_status", result.get("status", "unknown"))
    log.info(f"GEE event finished with status: {status}")
    return result


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flood Impact Assessment System")
    parser.add_argument("--config",     default="config.yaml")
    parser.add_argument("--full",       action="store_true", help="Run full pipeline")
    parser.add_argument("--train",      action="store_true", help="Train model only")
    parser.add_argument("--infer",      action="store_true", help="Run AI inference and/or impact assessment")
    parser.add_argument("--serve",      action="store_true", help="Start web server")
    parser.add_argument("--image",      default=None,        help="Satellite image path for AI inference")
    parser.add_argument("--mask",       default=None,        help="Pre-computed flood mask path for assessment")
    parser.add_argument("--event_id",   default=None,        help="Event ID")
    parser.add_argument("--event_date", default=None,        help="Event date YYYY-MM-DD")
    parser.add_argument("--gee_script", action="store_true", help="Generate GEE JavaScript export script")
    parser.add_argument("--gee_mode",   choices=["image", "mask"], default="image", help="GEE export mode: 'image' or 'mask'")
    parser.add_argument("--bbox",       nargs=4, type=float, default=None, help="Bounding box min_lon min_lat max_lon max_lat")
    parser.add_argument("--gee_event",  action="store_true", help="Fetch + assess a before/during/after flood event live via Earth Engine (needs --bbox and --during; --before/--after optional)")
    parser.add_argument("--before",     default=None, help="Before-flood date YYYY-MM-DD (Earth Engine event)")
    parser.add_argument("--during",     default=None, help="During-flood date YYYY-MM-DD (Earth Engine event)")
    parser.add_argument("--after",      default=None, help="After-flood date YYYY-MM-DD (Earth Engine event)")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.gee_event:
        run_gee_event_cli(args.config, args.bbox, args.before, args.during, args.after, args.event_id)
    elif args.gee_script:
        from src.data.gee_exporter import generate_gee_javascript
        bbox = args.bbox or [85.0, 25.0, 85.5, 25.5]
        script = generate_gee_javascript(bbox, mode=args.gee_mode)
        print("\n" + "="*60)
        print("GOOGLE EARTH ENGINE JAVASCRIPT EXPORT SCRIPT")
        print("="*60)
        print(script)
        print("="*60)
        print("Copy and paste this script into https://code.earthengine.google.com/\n")
    elif args.full:
        run_full_pipeline(cfg)
    elif args.train:
        run_train_only()
    elif args.infer or args.image or args.mask:
        event_id = args.event_id or f"event_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        if args.image:
            run_inference_and_assess(cfg, args.image, event_id, args.event_date)
        elif args.mask:
            run_infer_only(cfg, args.mask, event_id, args.event_date)
        else:
            parser.error("--infer requires either --image <path> (satellite image) or --mask <path> (flood mask)")
    elif args.serve:
        run_server(cfg)
    else:
        parser.print_help()
