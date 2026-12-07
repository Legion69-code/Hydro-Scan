"""
Phase 3 — Loss functions & metrics for flood segmentation.

Flood masks are heavily class-imbalanced (typically <15% flood pixels).
Dice + BCE combined loss handles this well.
"""

import tensorflow as tf
from tensorflow.keras import backend as K


# ─── Losses ────────────────────────────────────────────────────────────────────

def dice_coefficient(y_true, y_pred, smooth: float = 1e-6):
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coefficient(y_true, y_pred)


def bce_dice_loss(y_true, y_pred, bce_weight: float = 0.5):
    """Weighted combination of BCE + Dice. Best for imbalanced segmentation."""
    bce  = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce  = tf.reduce_mean(bce)
    dice = dice_loss(y_true, y_pred)
    return bce_weight * bce + (1 - bce_weight) * dice


def focal_loss(y_true, y_pred, gamma: float = 2.0, alpha: float = 0.25):
    """
    Focal loss (Lin et al. 2017).
    Down-weights easy negatives; focuses training on flood pixels.
    """
    y_pred   = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    bce      = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
    p_t      = y_true * y_pred + (1 - y_true) * (1 - y_pred)
    alpha_t  = y_true * alpha + (1 - y_true) * (1 - alpha)
    focal_w  = alpha_t * tf.pow(1.0 - p_t, gamma)
    return tf.reduce_mean(focal_w * bce)


def tversky_loss(y_true, y_pred, alpha: float = 0.7, beta: float = 0.3,
                  smooth: float = 1e-6):
    """
    Tversky loss — penalises false negatives more than false positives.
    alpha > 0.5 → favour recall over precision (better for flood detection).
    """
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.reshape(y_pred, [-1])
    tp = tf.reduce_sum(y_true_f * y_pred_f)
    fp = tf.reduce_sum((1 - y_true_f) * y_pred_f)
    fn = tf.reduce_sum(y_true_f * (1 - y_pred_f))
    tversky_index = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return 1.0 - tversky_index


# ─── Metrics ───────────────────────────────────────────────────────────────────

class IoU(tf.keras.metrics.Metric):
    """Intersection-over-Union (Jaccard index) for binary masks."""

    def __init__(self, threshold: float = 0.5, name: str = "iou", **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold  = threshold
        self.total_iou = self.add_weight(shape=(), name="total_iou", initializer="zeros")
        self.count = self.add_weight(shape=(), name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred  = tf.cast(y_pred > self.threshold, tf.float32)
        y_true  = tf.cast(y_true, tf.float32)
        inter   = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
        union   = tf.reduce_sum(y_true, axis=[1, 2, 3]) + \
                  tf.reduce_sum(y_pred, axis=[1, 2, 3]) - inter
        iou     = tf.where(union == 0, tf.ones_like(inter),
                           inter / (union + 1e-6))
        self.total_iou.assign_add(tf.reduce_sum(iou))
        self.count.assign_add(tf.cast(tf.shape(y_true)[0], tf.float32))

    def result(self):
        return self.total_iou / (self.count + 1e-6)

    def reset_state(self):
        self.total_iou.assign(0.0)
        self.count.assign(0.0)


class F1Score(tf.keras.metrics.Metric):
    """F1 = 2 * precision * recall / (precision + recall)."""

    def __init__(self, threshold: float = 0.5, name: str = "f1", **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(shape=(), name="tp", initializer="zeros")
        self.fp = self.add_weight(shape=(), name="fp", initializer="zeros")
        self.fn = self.add_weight(shape=(), name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.cast(y_pred > self.threshold, tf.float32)
        y_true = tf.cast(y_true, tf.float32)
        self.tp.assign_add(tf.reduce_sum(y_true * y_pred))
        self.fp.assign_add(tf.reduce_sum((1 - y_true) * y_pred))
        self.fn.assign_add(tf.reduce_sum(y_true * (1 - y_pred)))

    def result(self):
        precision = self.tp / (self.tp + self.fp + 1e-6)
        recall    = self.tp / (self.tp + self.fn + 1e-6)
        return 2 * precision * recall / (precision + recall + 1e-6)

    def reset_state(self):
        self.tp.assign(0.0)
        self.fp.assign(0.0)
        self.fn.assign(0.0)