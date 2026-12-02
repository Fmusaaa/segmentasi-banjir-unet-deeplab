"""Data: daftar sampel, cek integritas, pembagian fold, dan Dataset PyTorch dengan augmentasi (OpenCV)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from floodseg.config import Config

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Sample:
    id: str
    image: Path
    mask: Path


def read_image(path: Path) -> np.ndarray:
    """Baca foto sebagai RGB uint8. Galat bila tidak terbaca."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"foto tidak terbaca: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: Path, threshold: int) -> np.ndarray:
    """Baca mask sebagai 0/1 uint8 (1 = banjir)."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"mask tidak terbaca: {path}")
    return (m > threshold).astype(np.uint8)


def list_samples(cfg: Config) -> list[Sample]:
    d = cfg["data"]
    root = cfg.data_root
    meta = pd.read_csv(root / d["metadata"])
    return [Sample(Path(row.Image).stem, root / d["image_dir"] / row.Image, root / d["mask_dir"] / row.Mask)
            for row in meta.itertuples()]


def check_data(cfg: Config) -> tuple[list[Sample], pd.DataFrame]:
    """Cek setiap pasangan foto–mask. Kembalikan (sampel valid, tabel laporan)."""
    thr = cfg["data"]["mask_threshold"]
    rows, valid = [], []
    for s in list_samples(cfg):
        row = {"id": s.id, "image": s.image.name, "mask": s.mask.name, "status": "ok", "keterangan": ""}
        try:
            img = read_image(s.image)
            m = read_mask(s.mask, thr)
            row.update(width=img.shape[1], height=img.shape[0], flood_fraction=float(m.mean()))
            if img.shape[:2] != m.shape[:2]:
                row.update(status="dibuang", keterangan=f"ukuran foto {img.shape[:2]} ≠ mask {m.shape[:2]}")
        except ValueError as e:
            row.update(status="dibuang", keterangan=str(e))
        rows.append(row)
        if row["status"] == "ok":
            valid.append(s)
    return valid, pd.DataFrame(rows)


def make_folds(table: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """5-fold berstrata: sampel diurutkan menurut proporsi banjir, lalu tiap blok k sampel dibagi acak ke k fold.

    Hasilnya setiap fold punya sebaran proporsi banjir yang mirip (dari foto hampir tanpa banjir sampai penuh).
    """
    rng = random.Random(seed)
    ok = table[table.status == "ok"].sort_values(["flood_fraction", "id"]).reset_index(drop=True)
    folds = np.empty(len(ok), dtype=int)
    for start in range(0, len(ok), k):
        idx = list(range(start, min(start + k, len(ok))))
        assignment = list(range(k))
        rng.shuffle(assignment)
        for i, f in zip(idx, assignment):
            folds[i] = f
    ok["fold"] = folds
    return ok[["id", "fold", "flood_fraction"]].sort_values("id", key=lambda s: s.astype(int)).reset_index(drop=True)


def split_train_val(ids: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    ids = sorted(ids, key=int)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(val_fraction * len(ids))))
    return ids[n_val:], ids[:n_val]


# ---------------------------------------------------------------------------- augmentasi
def random_resized_crop(img: np.ndarray, mask: np.ndarray, size: int, scale, ratio, rng: np.random.Generator):
    h, w = mask.shape
    area = h * w
    for _ in range(10):
        target = area * rng.uniform(*scale)
        r = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        cw, ch = int(round(math.sqrt(target * r))), int(round(math.sqrt(target / r)))
        if 0 < cw <= w and 0 < ch <= h:
            x, y = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
            break
    else:
        cw, ch, x, y = w, h, 0, 0
    img = cv2.resize(img[y:y + ch, x:x + cw], (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask[y:y + ch, x:x + cw], (size, size), interpolation=cv2.INTER_NEAREST)
    return img, mask


def color_jitter(img: np.ndarray, a: dict, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32)
    out *= 1 + rng.uniform(-a["brightness"], a["brightness"])                       # kecerahan
    mean = out.mean()
    out = (out - mean) * (1 + rng.uniform(-a["contrast"], a["contrast"])) + mean   # kontras
    out = np.clip(out, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1 + rng.uniform(-a["saturation"], a["saturation"])), 0, 255)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-a["hue_deg"], a["hue_deg"]) / 2) % 180   # OpenCV: hue 0–179
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def augment(img: np.ndarray, mask: np.ndarray, size: int, a: dict, rng: np.random.Generator):
    img, mask = random_resized_crop(img, mask, size, a["scale"], a["ratio"], rng)
    if rng.random() < a["hflip"]:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if rng.random() < a["rotate_p"]:
        rot = cv2.getRotationMatrix2D((size / 2, size / 2), rng.uniform(-a["rotate_deg"], a["rotate_deg"]), 1.0)
        img = cv2.warpAffine(np.ascontiguousarray(img), rot, (size, size), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(np.ascontiguousarray(mask), rot, (size, size), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_REFLECT_101)
    img = color_jitter(np.ascontiguousarray(img), a, rng)
    if rng.random() < a["blur_p"]:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    return img, np.ascontiguousarray(mask)


def to_tensor_input(img: np.ndarray) -> np.ndarray:
    """RGB uint8 HxWx3 → float32 3xHxW ternormalisasi ImageNet."""
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


class FloodDataset:
    """Dataset PyTorch. train=True → augmentasi acak; False → resize langsung ke size×size."""

    def __init__(self, samples: list[Sample], cfg: Config, train: bool, cache: bool = True):
        self.samples, self.train = samples, train
        self.size = cfg["data"]["input_size"]
        self.thr = cfg["data"]["mask_threshold"]
        self.aug = cfg["train"]["augment"]
        self.seed = cfg.seed
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.cache = cache

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, i: int):
        if i in self._cache:
            return self._cache[i]
        s = self.samples[i]
        img, mask = read_image(s.image), read_mask(s.mask, self.thr)
        # simpan versi yang diperkecil (sisi terpendek 2× ukuran masukan) supaya cepat tanpa kehilangan detail
        short = min(mask.shape)
        limit = 2 * self.size
        if short > limit:
            f = limit / short
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        if self.cache:
            self._cache[i] = (img, mask)
        return img, mask

    def __getitem__(self, i: int):
        img, mask = self._load(i)
        if self.train:
            rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))   # global numpy sudah di-seed
            img, mask = augment(img, mask, self.size, self.aug, rng)
        else:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        return to_tensor_input(img), mask[None].astype(np.float32)


def seed_worker(worker_id: int) -> None:
    """Seed numpy per worker DataLoader (dari seed torch) supaya augmentasi dapat diulang."""
    import torch

    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)
