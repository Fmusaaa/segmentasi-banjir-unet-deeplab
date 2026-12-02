"""Memuat configs/config.yaml dan menyediakan path proyek."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass
class Config:
    raw: dict[str, Any]
    results: Path          # folder hasil (results/ atau results_smoke/)
    runs: Path             # folder checkpoint (runs/ atau runs_smoke/)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def data_root(self) -> Path:
        return PROJECT_ROOT / self.raw["data"]["root"]

    def model_label(self, name: str) -> str:
        if name == self.raw["baseline"]["name"]:
            return self.raw["baseline"]["label"]
        return self.raw["models"][name]["label"]


def load_config(path: Path | str = DEFAULT_CONFIG, smoke: bool = False) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    suffix = "_smoke" if smoke else ""
    return Config(raw=raw, results=PROJECT_ROOT / f"results{suffix}", runs=PROJECT_ROOT / f"runs{suffix}")
