"""
Phase 3 — Training pipeline

Usage:
    python -m src.model.train                      # uses config.yaml
    python -m src.model.train --config config.yaml --resume
"""

import os
import argparse
import yaml
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from src.model.architecture import build_model
from src.model.dataset import build_pair_catalogue, FloodDataset, make_splits
from src.model.losses import bce_dice_loss, IoU, F1Score

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")


# ─── Learning rate schedule ────────────────────────────────────────────────────

def cosine_annealing_lr(epoch: int, total_epochs: int,
                         lr_max: float = 1e-3, lr_min: float = 1e-6) -> float:
    """Cosine annealing without restarts."""
    import math
    cos = math.cos(math.pi * epoch / total_epochs)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + cos)


# ─── Callbacks ────────────────────────────────────────────────────────────────

def build_callbacks(cfg: dict, run_dir: str) -> list:
    mc  = cfg["model"]
    cbs = []

    # Model checkpoint (save best by val IoU)
    ckpt_path = os.path.join(run_dir, "best_model.keras")
    cbs.append(tf.keras.callbacks.ModelCheckpoint(
        filepath=ckpt_path,
        monitor="val_iou",
        mode="max",
        save_best_only=True,
        verbose=1,
    ))

    # Early stopping
    cbs.append(tf.keras.callbacks.EarlyStopping(
        monitor="val_iou",
        mode="max",
        patience=12,
        restore_best_weights=True,
        verbose=1,
    ))

    # Cosine LR schedule
    cbs.append(tf.keras.callbacks.LearningRateScheduler(
        lambda epoch: cosine_annealing_lr(
            epoch, mc["epochs"], mc["learning_rate"]
        ),
        verbose=0,
    ))

    # TensorBoard
    tb_dir = os.path.join(run_dir, "tensorboard")
    cbs.append(tf.keras.callbacks.TensorBoard(
        log_dir=tb_dir,
        histogram_freq=1,
        update_freq="epoch",
    ))

    # CSV logger
    cbs.append(tf.keras.callbacks.CSVLogger(
        os.path.join(run_dir, "training_log.csv"),
        append=True,
    ))

    return cbs


# ─── Visualise predictions ────────────────────────────────────────────────────

def save_prediction_samples(model, dataset: tf.data.Dataset,
                              run_dir: str, n_samples: int = 4) -> None:
    """Save a grid of image / GT mask / predicted mask for visual QA."""
    fig, axes = plt.subplots(n_samples, 3, figsize=(10, n_samples * 3))
    axes[0][0].set_title("Input (band 0)")
    axes[0][1].set_title("Ground truth")
    axes[0][2].set_title("Prediction")

    for batch_img, batch_mask in dataset.take(1):
        preds = model.predict(batch_img, verbose=0)
        for i in range(min(n_samples, len(batch_img))):
            img  = batch_img[i].numpy()[..., 0]   # first band
            gt   = batch_mask[i].numpy()[..., 0]
            pred = preds[i][..., 0]

            axes[i][0].imshow(img,  cmap="gray")
            axes[i][1].imshow(gt,   cmap="Blues", vmin=0, vmax=1)
            axes[i][2].imshow(pred, cmap="Blues", vmin=0, vmax=1)
            for ax in axes[i]:
                ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(run_dir, "prediction_samples.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    log.info(f"Prediction samples saved → {out_path}")


# ─── Main training loop ────────────────────────────────────────────────────────

def train(config_path: str = "config.yaml", resume: bool = False) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    mc       = cfg["model"]
    paths    = cfg["paths"]
    tile_cfg = cfg["tile"]

    # ── Run directory ──────────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = os.path.join(paths["checkpoints"], f"run_{timestamp}")
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    log.info(f"Run directory: {run_dir}")

    # Save config snapshot
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f)

    # ── Dataset ────────────────────────────────────────────────────────────────
    img_tile_dir  = os.path.join(paths["processed_data"], "sentinel1", "tiles")
    mask_tile_dir = paths["masks"]

    pairs = build_pair_catalogue(img_tile_dir, mask_tile_dir)
    if not pairs:
        raise RuntimeError(
            "No image-mask pairs found. Run preprocessing first.\n"
            f"  Image dir: {img_tile_dir}\n"
            f"  Mask dir:  {mask_tile_dir}"
        )

    train_pairs, val_pairs, test_pairs = make_splits(
        pairs,
        val_split=mc["val_split"],
        test_split=mc["test_split"],
    )

    input_shape = tuple(mc["input_shape"])
    n_channels  = input_shape[-1]

    train_ds = FloodDataset(
        train_pairs, tile_size=tile_cfg["size"],
        n_channels=n_channels, batch_size=mc["batch_size"],
        augment=True, shuffle=True
    ).build()

    val_ds = FloodDataset(
        val_pairs, tile_size=tile_cfg["size"],
        n_channels=n_channels, batch_size=mc["batch_size"],
        augment=False, shuffle=False, cache=True
    ).build()

    test_ds = FloodDataset(
        test_pairs, tile_size=tile_cfg["size"],
        n_channels=n_channels, batch_size=mc["batch_size"],
        augment=False, shuffle=False
    ).build()

    # ── Model ──────────────────────────────────────────────────────────────────
    model = build_model(cfg)

    if resume:
        latest = tf.train.latest_checkpoint(paths["checkpoints"])
        if latest:
            model.load_weights(latest)
            log.info(f"Resumed from checkpoint: {latest}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=mc["learning_rate"]),
        loss=bce_dice_loss,
        metrics=[
            IoU(threshold=mc["threshold"]),
            F1Score(threshold=mc["threshold"]),
            "accuracy",
        ],
    )
    model.summary(print_fn=log.info)

    # ── Train ──────────────────────────────────────────────────────────────────
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=mc["epochs"],
        callbacks=build_callbacks(cfg, run_dir),
    )

    # ── Save final weights ─────────────────────────────────────────────────────
    final_path = os.path.join(paths["model_weights"], "final_model.keras")
    Path(paths["model_weights"]).mkdir(parents=True, exist_ok=True)
    model.save(final_path)
    log.info(f"Final model saved → {final_path}")

    # ── Evaluate on test set ───────────────────────────────────────────────────
    # return_dict=True — zipping model.metrics_names with a plain list of
    # results silently collapsed to just {"loss", "compile_metrics"} on this
    # Keras/TF version, losing the IoU/F1/accuracy breakdown entirely.
    log.info("Evaluating on test set...")
    result_dict = model.evaluate(test_ds, verbose=1, return_dict=True)
    log.info(f"Test results: {result_dict}")

    with open(os.path.join(run_dir, "test_results.json"), "w") as f:
        json.dump(result_dict, f, indent=2)

    # ── Visual QA ─────────────────────────────────────────────────────────────
    save_prediction_samples(model, test_ds, run_dir)

    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train flood segmentation model")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(args.config, args.resume)
