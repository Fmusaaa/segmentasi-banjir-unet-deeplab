"""Metrik segmentasi 2 label (banjir vs latar) dan loss."""

from __future__ import annotations

import math

import numpy as np

METRICS = ("iou_flood", "iou_background", "miou", "dice", "precision", "recall", "accuracy")


def confusion(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int, int]:
    """(TP, FP, FN, TN) untuk kelas banjir. pred dan gt berisi 0/1."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = int(pred.size - tp - fp - fn)
    return tp, fp, fn, tn


def _ratio(num: float, den: float, empty: float) -> float:
    return num / den if den else empty


def scores(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    """Metrik dari confusion matrix.

    IoU suatu kelas = irisan ÷ gabungan. Bila kelas itu tidak ada di GT maupun prediksi (gabungan 0),
    IoU = 1 (prediksi benar: sama-sama kosong). Precision tak terdefinisi bila tidak ada prediksi banjir → NaN.
    """
    iou_f = _ratio(tp, tp + fp + fn, 1.0)
    iou_b = _ratio(tn, tn + fp + fn, 1.0)
    return {
        "iou_flood": iou_f,
        "iou_background": iou_b,
        "miou": (iou_f + iou_b) / 2,
        "dice": _ratio(2 * tp, 2 * tp + fp + fn, 1.0),
        "precision": _ratio(tp, tp + fp, math.nan),
        "recall": _ratio(tp, tp + fn, math.nan),
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
    }


def image_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    tp, fp, fn, tn = confusion(pred, gt)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, **scores(tp, fp, fn, tn)}


def bce_dice_loss():
    """BCE + Dice (bobot sama). BCE menjaga ketepatan per piksel, Dice melawan ketidakseimbangan kelas."""
    import torch.nn as nn
    import segmentation_models_pytorch as smp

    bce = nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
    return lambda logits, target: bce(logits, target) + dice(logits, target)
