"""
Phase 3 — Dataset & DataLoader
Loads paired (image tile, flood mask) samples.
Supports naming conventions:
  - Exact match:       tile_0001.tif      <-> tile_0001.tif
  - Kaggle dataset:    1010394_image.tif  <-> 1010394_label.tif
  - Sen1Floods11:      Bolivia_S1Hand.tif <-> Bolivia_LabelHand.tif
"""

import os
import numpy as np
import rasterio
import cv2
from pathlib import Path
from typing import Tuple, List
import albumentations as A
import tensorflow as tf
import logging

log = logging.getLogger(__name__)


# ─── Augmentation ──────────────────────────────────────────────────────────────

def get_train_augmentation(tile_size: int = 256) -> A.Compose:
    return A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(translate_percent=0.1, scale=(0.85, 1.15),
                           rotate=(-20,20), p=0.5),
        A.GaussNoise(p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2,
                                   contrast_limit=0.2, p=0.4),
    ])


def get_val_augmentation() -> A.Compose:
    return A.Compose([])


# ─── Tile loading ──────────────────────────────────────────────────────────────

def load_tile(path: str) -> np.ndarray:
    with rasterio.open(path) as src:
        data = src.read().astype(np.float32)
    data = np.transpose(data, (1, 2, 0))
    data = np.nan_to_num(data, nan=0.0)
    return data


def load_mask(path: str) -> np.ndarray:
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
    # Normalise: some masks use 0/1, some use 0/255, some use -1/0/1
    data = np.where(data > 0, 1.0, 0.0)
    return data


# ─── ID extraction ─────────────────────────────────────────────────────────────

def extract_id(stem: str) -> str:
    """
    Strip known suffixes to get the base ID for matching.
    1010394_image  -> 1010394
    1010394_label  -> 1010394
    Bolivia_103757_S1Hand   -> Bolivia_103757
    Bolivia_103757_LabelHand-> Bolivia_103757
    tile_0001               -> tile_0001
    """
    for suffix in ("_image", "_label", "_S1Hand", "_LabelHand",
                   "_S2Hand", "_mask", "_flood"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


# ─── Pair catalogue ────────────────────────────────────────────────────────────

def build_pair_catalogue(
    image_tile_dir: str,
    mask_tile_dir: str,
    suffix: str = ".tif",
) -> List[dict]:
    """
    Match image tiles to mask tiles by base ID.
    Works with Kaggle (_image/_label), Sen1Floods11 (S1Hand/LabelHand),
    and exact-match naming (dummy data).
    """
    image_dir = Path(image_tile_dir)
    mask_dir  = Path(mask_tile_dir)

    image_files = {}
    for p in image_dir.glob(f"*{suffix}"):
        image_files[extract_id(p.stem)] = p

    mask_files = {}
    for p in mask_dir.glob(f"*{suffix}"):
        mask_files[extract_id(p.stem)] = p

    pairs = []
    for id_key, img_path in image_files.items():
        if id_key in mask_files:
            pairs.append({
                "image": str(img_path),
                "mask":  str(mask_files[id_key]),
            })

    log.info(f"Built catalogue with {len(pairs)} image-mask pairs "
             f"(images: {len(image_files)}, masks: {len(mask_files)})")
    return pairs


# ─── tf.data pipeline ──────────────────────────────────────────────────────────

class FloodDataset:
    def __init__(
        self,
        pairs: List[dict],
        tile_size: int = 256,
        n_channels: int = 2,
        batch_size: int = 16,
        augment: bool = False,
        shuffle: bool = False,
        cache: bool = False,
    ):
        self.pairs      = pairs
        self.tile_size  = tile_size
        self.n_channels = n_channels
        self.batch_size = batch_size
        self.augment    = augment
        self.shuffle    = shuffle
        self.cache      = cache
        self.aug_fn     = get_train_augmentation(tile_size) if augment else get_val_augmentation()

    def _load_pair(self, image_path: bytes, mask_path: bytes):
        img  = load_tile(image_path.decode())
        mask = load_mask(mask_path.decode())

        h, w = img.shape[:2]
        if h != self.tile_size or w != self.tile_size:
            img  = cv2.resize(img,  (self.tile_size, self.tile_size))
            mask = cv2.resize(mask, (self.tile_size, self.tile_size),
                              interpolation=cv2.INTER_NEAREST)

        # Verify channels — do NOT silently zero-pad a shortfall. A tile with
        # fewer real bands than the model expects would train on mostly-fake
        # (zero) channels, and those zeros get corrupted by train-time
        # augmentation (GaussNoise / RandomBrightnessContrast) while staying
        # exactly zero at validation — a silent train/val distribution
        # mismatch. Fail loudly instead so a config.yaml / data mismatch is
        # caught immediately rather than producing misleading metrics.
        if img.ndim == 2:
            img = img[..., np.newaxis]
        c = img.shape[2]
        if c < self.n_channels:
            raise ValueError(
                f"Tile {image_path!r} has {c} band(s) but model.input_shape "
                f"in config.yaml expects {self.n_channels}. Either fix "
                f"input_shape to match your real tile band count, or add an "
                f"actual band-fusion step upstream — do not pad with zeros."
            )
        elif c > self.n_channels:
            # More bands than needed is fine to trim (e.g. an extra QA band).
            img = img[..., :self.n_channels]

        if self.augment:
            aug = self.aug_fn(image=img, mask=mask)
            img, mask = aug["image"], aug["mask"]

        img  = img.astype(np.float32)
        mask = mask[..., np.newaxis].astype(np.float32)
        return img, mask

    def _tf_load(self, image_path, mask_path):
        img, mask = tf.numpy_function(
            self._load_pair,
            [image_path, mask_path],
            [tf.float32, tf.float32],
        )
        img.set_shape([self.tile_size, self.tile_size, self.n_channels])
        mask.set_shape([self.tile_size, self.tile_size, 1])
        return img, mask

    def build(self) -> tf.data.Dataset:
        image_paths = [p["image"] for p in self.pairs]
        mask_paths  = [p["mask"]  for p in self.pairs]

        ds = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
        if self.shuffle:
            ds = ds.shuffle(buffer_size=len(self.pairs), seed=42)
        ds = ds.map(self._tf_load, num_parallel_calls=tf.data.AUTOTUNE)
        if self.cache:
            ds = ds.cache()
        ds = ds.batch(self.batch_size)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds


# ─── Train/val/test split ──────────────────────────────────────────────────────

def make_splits(
    pairs: List[dict],
    val_split: float = 0.15,
    test_split: float = 0.10,
    seed: int = 42,
) -> Tuple[List, List, List]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))
    n      = len(pairs)
    n_test = int(n * test_split)
    n_val  = int(n * val_split)

    test_idx  = idx[:n_test]
    val_idx   = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]

    train = [pairs[i] for i in train_idx]
    val   = [pairs[i] for i in val_idx]
    test  = [pairs[i] for i in test_idx]

    log.info(f"Splits — train: {len(train)}, val: {len(val)}, test: {len(test)}")
    return train, val, test