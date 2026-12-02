"""CLI: python -m floodseg <perintah>

    python -m floodseg check                       # cek data + buat pembagian 5 fold
    python -m floodseg train --models unet deeplabv3plus          # latih model utama, semua fold
    python -m floodseg train --models unet_scratch deeplabv3plus_scratch   # ablasi tanpa pralatih
    python -m floodseg baseline                    # metode klasik HSV-Bayes, semua fold
    python -m floodseg report                      # tabel, uji statistik, efisiensi, grafik, RINGKASAN.md
    python -m floodseg all                         # semuanya berurutan
    python -m floodseg all --smoke                 # uji jalur cepat (2 epoch, sedikit foto) → results_smoke/
"""

from __future__ import annotations

import argparse
import sys

from floodseg.config import load_config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="floodseg", description="Segmentasi area banjir: U-Net vs DeepLabV3+")
    p.add_argument("command", choices=["check", "train", "baseline", "report", "all"])
    p.add_argument("--models", nargs="+", default=None, help="nama model dari config (bawaan: main + ablasi)")
    p.add_argument("--folds", nargs="+", type=int, default=None, help="fold yang dijalankan (bawaan: semua)")
    p.add_argument("--smoke", action="store_true", help="uji jalur: 2 epoch, 16 foto latih, hasil ke results_smoke/")
    p.add_argument("--no-timing", action="store_true", help="report tanpa mengukur ulang waktu inferensi")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.config, smoke=args.smoke) if args.config else load_config(smoke=args.smoke)
    log = lambda m: print(m, flush=True)

    from floodseg.train import prepare, train_fold

    samples, folds = prepare(cfg, log)
    if args.command == "check":
        print(folds.groupby("fold").agg(foto=("id", "size"), rerata_proporsi_banjir=("flood_fraction", "mean")))
        return 0

    fold_list = args.folds if args.folds is not None else [int(f) for f in sorted(folds.fold.unique())]
    epochs, limit = (2, 16) if args.smoke else (None, None)
    if args.smoke and args.folds is None:
        fold_list = [0]

    if args.command in ("train", "all"):
        names = args.models or [*cfg["main_models"], *cfg["ablation_models"]]
        unknown = [n for n in names if n not in cfg["models"]]
        if unknown:
            print(f"model tidak dikenal: {unknown}; pilihan: {list(cfg['models'])}", file=sys.stderr)
            return 2
        for name in names:
            for fold in fold_list:
                train_fold(cfg, name, fold, samples, folds, epochs=epochs, limit=limit, log=log)
    if args.command in ("baseline", "all"):
        from floodseg.baseline import run_baseline

        run_baseline(cfg, samples, folds, fold_list, limit=limit, log=log)
    if args.command in ("report", "all"):
        from floodseg.report import build_report

        print(f"ringkasan: {build_report(cfg, timing=not args.no_timing, log=log)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
