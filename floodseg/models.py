"""Pembuatan model (segmentation_models_pytorch), jumlah parameter, FLOPs, dan waktu inferensi."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(spec: dict, pretrained: bool = True) -> nn.Module:
    """U-Net / DeepLabV3+ dengan encoder yang sama. Keluaran 1 kanal (logit banjir; latar = 1 − sigmoid)."""
    import segmentation_models_pytorch as smp

    arch = getattr(smp, spec["arch"])
    weights = spec["weights"] if pretrained else None
    return arch(encoder_name=spec["encoder"], encoder_weights=weights, in_channels=3, classes=1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_gflops(model: nn.Module, size: int) -> float:
    """GFLOPs satu foto size×size (perkalian-tambah dihitung 2 FLOP), dihitung di CPU."""
    from torch.utils.flop_counter import FlopCounterMode

    model = model.cpu().eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(torch.zeros(1, 3, size, size))
    return counter.get_total_flops() / 1e9


def _sync(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def time_inference(model: nn.Module, size: int, dev: torch.device, warmup: int, repeats: int) -> list[float]:
    """Waktu forward satu foto (ms), batch 1, setelah pemanasan. Tidak termasuk baca berkas/praproses."""
    model = model.to(dev).eval()
    x = torch.randn(1, 3, size, size, device=dev)
    times = []
    with torch.no_grad():
        for i in range(warmup + repeats):
            _sync(dev)
            start = time.perf_counter()
            model(x)
            _sync(dev)
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
    return times


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
