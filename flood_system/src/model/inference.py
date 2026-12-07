"""
Phase 3 — Inference pipeline

Loads a trained model and runs sliding-window inference on a full-scene GeoTIFF.
Reconstructs the probability map and saves a georeferenced binary flood mask.

Usage:
    python -m src.model.inference \\
        --image data/processed/sentinel1/scene.tif \\
        --output data/masks/flood_mask.tif \\
        --model models/weights/final_model.keras
"""

import argparse
import os
import yaml
import numpy as np
import rasterio
from rasterio.transform import from_bounds
import tensorflow as tf
import logging
from pathlib import Path

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_model(model_path: str) -> tf.keras.Model:
    from src.model.losses import bce_dice_loss, IoU, F1Score
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "bce_dice_loss": bce_dice_loss,
            "IoU": IoU,
            "F1Score": F1Score,
        }
    )
    log.info(f"Model loaded from {model_path}")
    return model


def sliding_window_inference(
    model: tf.keras.Model,
    scene_path: str,
    tile_size: int = 256,
    overlap: int = 32,
    threshold: float = 0.5,
    batch_size: int = 8,
) -> tuple:
    """
    Run model on a full scene using sliding window.
    Returns (probability_map, binary_mask, rasterio_meta).
    Uses averaging to blend overlapping predictions.
    """
    with rasterio.open(scene_path) as src:
        scene = src.read().astype(np.float32)  # (C, H, W)
        meta  = src.meta.copy()
        H, W  = src.height, src.width

    scene = np.transpose(scene, (1, 2, 0))      # (H, W, C)
    scene = np.nan_to_num(scene, nan=0.0)

    # Use only first n_model_channels bands (model was trained on 2 channels).
    # A scene with FEWER bands than the model expects is not safe to pad with
    # zeros — that produces a confident-looking but meaningless prediction on
    # mostly-fake input. Fail clearly instead so a caller can decide what to
    # do (e.g. fall back to a different detection method for that scene).
    n_model_channels = model.input_shape[-1]
    if scene.shape[2] > n_model_channels:
        scene = scene[..., :n_model_channels]
    elif scene.shape[2] < n_model_channels:
        raise ValueError(
            f"Input scene at {scene_path!r} has only {scene.shape[2]} band(s), "
            f"but the model expects {n_model_channels}. Zero-padding was "
            f"removed because it silently produces unreliable predictions — "
            f"supply a scene with enough real bands instead."
        )

    n_ch  = scene.shape[2]
    step  = tile_size - overlap

    prob_map  = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    # Collect all tiles + positions
    tiles, positions = [], []
    for row_off in range(0, H - tile_size + 1, step):
        for col_off in range(0, W - tile_size + 1, step):
            tile = scene[row_off:row_off + tile_size,
                         col_off:col_off + tile_size, :]
            tiles.append(tile)
            positions.append((row_off, col_off))

    # Handle right/bottom edge tiles
    for row_off in range(0, H - tile_size + 1, step):
        col_off = W - tile_size
        if col_off not in [p[1] for p in positions if p[0] == row_off]:
            tiles.append(scene[row_off:row_off + tile_size, col_off:col_off + tile_size, :])
            positions.append((row_off, col_off))

    log.info(f"Running inference on {len(tiles)} tiles (batch_size={batch_size})...")

    # Batch predict
    for i in range(0, len(tiles), batch_size):
        batch = np.stack(tiles[i:i + batch_size], axis=0)
        preds = model.predict(batch, verbose=0)  # (B, H, W, 1)
        for j, (row_off, col_off) in enumerate(positions[i:i + batch_size]):
            prob_map[row_off:row_off + tile_size,
                     col_off:col_off + tile_size] += preds[j, :, :, 0]
            count_map[row_off:row_off + tile_size,
                      col_off:col_off + tile_size] += 1.0

    # Average overlapping predictions
    count_map = np.maximum(count_map, 1.0)
    prob_map  = prob_map / count_map
    binary    = (prob_map > threshold).astype(np.uint8)

    log.info(f"Flood coverage: {binary.mean() * 100:.2f}% of scene")
    return prob_map, binary, meta


def save_mask(
    prob_map: np.ndarray,
    binary_mask: np.ndarray,
    source_meta: dict,
    output_path: str,
) -> None:
    """Save georeferenced flood probability + binary mask as 2-band GeoTIFF."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out_meta = source_meta.copy()
    out_meta.update({
        "count": 2,
        "dtype": "float32",
    })
    with rasterio.open(output_path, "w", **out_meta) as dst:
        dst.write(prob_map.astype(np.float32),  1)
        dst.write(binary_mask.astype(np.float32), 2)

    log.info(f"Flood mask saved → {output_path}")
    log.info("  Band 1: probability map [0.0–1.0]")
    log.info("  Band 2: binary mask     [0 or 1]")


def generate_flood_stats(binary_mask: np.ndarray, meta: dict) -> dict:
    """Estimate basic flood area statistics from binary mask + CRS metadata."""
    import pyproj
    from rasterio.crs import CRS

    total_px   = binary_mask.size
    flood_px   = int(binary_mask.sum())
    flood_pct  = round(flood_px / total_px * 100, 2)

    # Pixel area in m² (approximate, assuming CRS units are degrees → convert)
    transform  = meta["transform"]
    pixel_size = abs(transform[0])  # degrees per pixel

    # Rough km² estimate (1° ≈ 111 km at equator)
    km_per_deg   = 111.0
    px_area_km2  = (pixel_size * km_per_deg) ** 2
    flood_area   = round(flood_px * px_area_km2, 2)
    total_area   = round(total_px * px_area_km2, 2)

    stats = {
        "total_pixels":  total_px,
        "flood_pixels":  flood_px,
        "flood_pct":     flood_pct,
        "flood_area_km2": flood_area,
        "total_area_km2": total_area,
    }
    log.info(f"Flood stats: {stats}")
    return stats


def run_inference(
    image_path: str,
    output_path: str,
    model_path: str,
    config_path: str = "config.yaml",
) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    mc    = cfg["model"]
    tl    = cfg["tile"]
    model = load_model(model_path)

    prob_map, binary, meta = sliding_window_inference(
        model,
        image_path,
        tile_size=tl["size"],
        overlap=tl["overlap"],
        threshold=mc["threshold"],
    )
    save_mask(prob_map, binary, meta, output_path)
    stats = generate_flood_stats(binary, meta)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flood mask inference")
    parser.add_argument("--image",  required=True, help="Path to input GeoTIFF")
    parser.add_argument("--output", required=True, help="Path for output mask GeoTIFF")
    parser.add_argument("--model",  required=True, help="Path to trained .keras model")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    stats = run_inference(args.image, args.output, args.model, args.config)
    print("\n=== Flood Statistics ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")