"""Persiapan data, pelatihan satu model pada satu fold, dan prediksi fold uji pada resolusi asli."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from floodseg.config import Config
from floodseg.data import (FloodDataset, Sample, check_data, make_folds, read_image, read_mask, seed_worker,
                           split_train_val, to_tensor_input)
from floodseg.metrics import bce_dice_loss, confusion, image_metrics, scores
from floodseg.models import build_model, device, set_seed


# ---------------------------------------------------------------------------- persiapan
def prepare(cfg: Config, log=print) -> tuple[dict[str, Sample], pd.DataFrame]:
    """Cek data dan buat pembagian fold. folds.csv dibuat SEKALI lalu dipakai ulang (tidak diacak ulang)."""
    cfg.results.mkdir(parents=True, exist_ok=True)
    valid, report = check_data(cfg)
    report.to_csv(cfg.results / "data_check.csv", index=False)
    bad = report[report.status != "ok"]
    log(f"data: {len(report)} pasangan, {len(valid)} valid, {len(bad)} dibuang")
    for row in bad.itertuples():
        log(f"  dibuang {row.id}: {row.keterangan}")
    path = cfg.results / "folds.csv"
    if path.exists():
        folds = pd.read_csv(path, dtype={"id": str})
    else:
        folds = make_folds(report, cfg["data"]["folds"], cfg.seed)
        folds.to_csv(path, index=False)
        log(f"pembagian fold baru → {path}")
    return {s.id: s for s in valid}, folds


def fold_split(cfg: Config, folds: pd.DataFrame, fold: int) -> tuple[list[str], list[str], list[str]]:
    fold = int(fold)
    test = folds[folds.fold == fold].id.tolist()
    rest = folds[folds.fold != fold].id.tolist()
    train, val = split_train_val(rest, cfg["data"]["val_fraction"], cfg.seed + fold)
    return train, val, sorted(test, key=int)


# ---------------------------------------------------------------------------- prediksi
@torch.no_grad()
def predict_probability(model: torch.nn.Module, image_rgb: np.ndarray, size: int, dev: torch.device) -> np.ndarray:
    """Peluang banjir per piksel pada resolusi ASLI foto (resize ke size×size → model → resize balik)."""
    x = to_tensor_input(cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_LINEAR))
    logits = model(torch.from_numpy(x)[None].to(dev))
    prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
    return cv2.resize(prob, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def evaluate_test(cfg: Config, model, name: str, fold: int, ids: list[str], samples: dict[str, Sample],
                  dev: torch.device, predict_fn=None) -> pd.DataFrame:
    """Metrik per foto pada fold uji (resolusi asli) + simpan mask prediksi ke results/preds/<model>/."""
    thr = cfg["eval"]["prob_threshold"]
    size = cfg["data"]["input_size"]
    pred_dir = cfg.results / "preds" / name
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid in ids:
        s = samples[sid]
        img, gt = read_image(s.image), read_mask(s.mask, cfg["data"]["mask_threshold"])
        prob = predict_fn(img) if predict_fn else predict_probability(model, img, size, dev)
        pred = (prob > thr).astype(np.uint8)
        cv2.imwrite(str(pred_dir / f"{sid}.png"), pred * 255)
        rows.append({"id": sid, "fold": fold, "model": name, **image_metrics(pred, gt)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- pelatihan
def train_fold(cfg: Config, name: str, fold: int, samples: dict[str, Sample], folds: pd.DataFrame,
               epochs: int | None = None, limit: int | None = None, log=print) -> pd.DataFrame:
    out = cfg.results / name / f"fold{fold}"
    if (out / "test_metrics.csv").exists():
        log(f"[{name} fold {fold}] sudah selesai — dilewati (hapus {out} untuk mengulang)")
        return pd.read_csv(out / "test_metrics.csv", dtype={"id": str})
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = cfg.runs / name / f"fold{fold}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    spec, tcfg = cfg["models"][name], cfg["train"]
    epochs = epochs or tcfg["epochs"]
    set_seed(cfg.seed + fold)
    train_ids, val_ids, test_ids = fold_split(cfg, folds, fold)
    if limit:                                    # mode uji jalur (smoke)
        train_ids, val_ids, test_ids = train_ids[:limit], val_ids[:max(2, limit // 4)], test_ids[:max(2, limit // 4)]

    nw = tcfg["num_workers"]
    g = torch.Generator().manual_seed(cfg.seed + fold)
    train_dl = DataLoader(FloodDataset([samples[i] for i in train_ids], cfg, train=True),
                          batch_size=tcfg["batch_size"], shuffle=True, drop_last=True, num_workers=nw,
                          worker_init_fn=seed_worker, generator=g, persistent_workers=nw > 0)
    val_dl = DataLoader(FloodDataset([samples[i] for i in val_ids], cfg, train=False),
                        batch_size=tcfg["batch_size"], shuffle=False, num_workers=nw, persistent_workers=nw > 0)

    dev = device()
    model = build_model(spec).to(dev)
    loss_fn = bce_dice_loss()
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    log(f"[{name} fold {fold}] latih {len(train_ids)} | val {len(val_ids)} | uji {len(test_ids)} | {dev}")
    history, best_iou, best_epoch, wait = [], -1.0, 0, 0
    start_all = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(x)
        train_loss /= len(train_dl.dataset)

        model.eval()
        val_loss, counts = 0.0, np.zeros(4, dtype=np.int64)
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(dev), y.to(dev)
                logits = model(x)
                val_loss += loss_fn(logits, y).item() * len(x)
                pred = (torch.sigmoid(logits) > cfg["eval"]["prob_threshold"]).cpu().numpy()
                counts += confusion(pred, y.cpu().numpy() > 0.5)
        val_loss /= len(val_dl.dataset)
        val = scores(*counts)
        lr = opt.param_groups[0]["lr"]
        sched.step()

        improved = val["iou_flood"] > best_iou
        if improved:
            best_iou, best_epoch, wait = val["iou_flood"], epoch, 0
            torch.save(model.state_dict(), ckpt_dir / "best.pt")
        else:
            wait += 1
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_iou_flood": val["iou_flood"], "val_miou": val["miou"], "lr": lr,
                        "detik": time.perf_counter() - t0})
        log(f"[{name} fold {fold}] epoch {epoch:3d} loss {train_loss:.4f} | val loss {val_loss:.4f} "
            f"IoU {val['iou_flood']:.4f}{' *' if improved else ''} ({history[-1]['detik']:.0f} s)")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if wait >= tcfg["patience"]:
            log(f"[{name} fold {fold}] early stopping di epoch {epoch} (terbaik epoch {best_epoch})")
            break
    train_seconds = time.perf_counter() - start_all

    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=dev))
    model.eval()
    metrics = evaluate_test(cfg, model, name, fold, test_ids, samples, dev)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    info = {"model": name, "fold": fold, "device": str(dev), "epochs_run": len(history), "best_epoch": best_epoch,
            "best_val_iou_flood": best_iou, "train_seconds": train_seconds, "n_train": len(train_ids),
            "n_val": len(val_ids), "n_test": len(test_ids), "torch": torch.__version__}
    (out / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"[{name} fold {fold}] selesai {train_seconds / 60:.1f} menit; IoU banjir uji (rerata per foto) "
        f"{metrics.iou_flood.mean():.4f}")
    return metrics
