"""Baseline klasik tanpa deep learning: klasifikasi warna piksel HSV dengan histogram + aturan Bayes.

Cara kerja (dipelajari ulang pada data latih setiap fold, jadi sebanding dengan model DL):
1. Ubah foto latih ke HSV, ambil sampel piksel acak, hitung histogram 3D (H, S, V) untuk piksel banjir
   dan piksel latar.
2. Untuk warna (h, s, v): P(banjir | warna) = P(warna | banjir)·P(banjir) / Σ_kelas P(warna | kelas)·P(kelas).
3. Foto uji: setiap piksel diberi peluang itu (lookup tabel), dihaluskan Gaussian, diambang 0,5,
   lalu opening + closing morfologi untuk membuang bintik dan menutup lubang.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import pandas as pd

from floodseg.config import Config
from floodseg.data import Sample, read_image, read_mask
from floodseg.train import evaluate_test, fold_split


class HsvBayes:
    def __init__(self, bins: list[int], blur: int, morph_kernel: int, work_size: int):
        self.bins = np.array(bins)
        self.blur, self.work_size = blur, work_size
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
        self.table: np.ndarray | None = None

    def _index(self, hsv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = (hsv[..., 0].astype(np.int32) * self.bins[0]) // 180      # OpenCV: H 0–179
        s = (hsv[..., 1].astype(np.int32) * self.bins[1]) // 256
        v = (hsv[..., 2].astype(np.int32) * self.bins[2]) // 256
        return h, s, v

    def _shrink(self, img: np.ndarray) -> np.ndarray:
        f = self.work_size / max(img.shape[:2])
        return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img

    def fit(self, images: list[np.ndarray], masks: list[np.ndarray], per_image: int, seed: int) -> "HsvBayes":
        rng = np.random.default_rng(seed)
        hist = np.zeros((2, *self.bins), dtype=np.float64)          # [latar, banjir]
        for img, mask in zip(images, masks):
            img = self._shrink(img)
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).reshape(-1, 3)
            pick = rng.choice(len(hsv), size=min(per_image, len(hsv)), replace=False)
            h, s, v = self._index(hsv[pick])
            np.add.at(hist, (mask.reshape(-1)[pick].astype(int), h, s, v), 1)
        prior = hist.sum(axis=(1, 2, 3)) / hist.sum()
        likelihood = (hist + 1) / (hist.sum(axis=(1, 2, 3), keepdims=True) + hist[0].size)   # Laplace smoothing
        joint = likelihood * prior[:, None, None, None]
        self.table = (joint[1] / joint.sum(axis=0)).astype(np.float32)
        return self

    def predict_probability(self, img: np.ndarray) -> np.ndarray:
        small = self._shrink(img)
        prob = self.table[self._index(cv2.cvtColor(small, cv2.COLOR_RGB2HSV))]
        prob = cv2.GaussianBlur(prob, (self.blur, self.blur), 0)
        mask = (prob > 0.5).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        # keluaran: "peluang" yang sudah biner, dikembalikan ke ukuran asli
        return cv2.resize(mask.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)


def run_baseline(cfg: Config, samples: dict[str, Sample], folds: pd.DataFrame, fold_list: list[int] | None = None,
                 limit: int | None = None, log=print) -> pd.DataFrame:
    """`folds` = tabel fold LENGKAP (dibutuhkan untuk data latih); `fold_list` = fold uji yang dijalankan."""
    b = cfg["baseline"]
    name, thr = b["name"], cfg["data"]["mask_threshold"]
    frames = []
    for fold in fold_list if fold_list is not None else [int(f) for f in sorted(folds.fold.unique())]:
        out = cfg.results / name / f"fold{fold}"
        out.mkdir(parents=True, exist_ok=True)
        train, val, test = fold_split(cfg, folds, fold)
        fit_ids = train + val                          # baseline tidak butuh early stopping → pakai semua data latih
        if limit:
            fit_ids, test = fit_ids[:limit], test[:max(2, limit // 4)]
        t0 = time.perf_counter()
        model = HsvBayes(b["bins"], b["blur"], b["morph_kernel"], b["work_size"]).fit(
            [read_image(samples[i].image) for i in fit_ids], [read_mask(samples[i].mask, thr) for i in fit_ids],
            b["pixels_per_image"], cfg.seed + fold)
        metrics = evaluate_test(cfg, None, name, fold, test, samples, None, predict_fn=model.predict_probability)
        metrics.to_csv(out / "test_metrics.csv", index=False)
        log(f"[{name} fold {fold}] fit+uji {time.perf_counter() - t0:.0f} s; IoU banjir {metrics.iou_flood.mean():.4f}")
        frames.append(metrics)
    return pd.concat(frames, ignore_index=True)
