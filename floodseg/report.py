"""Gabungkan hasil semua fold → tabel, uji statistik, efisiensi, grafik, dan RINGKASAN.md."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import stats

from floodseg.config import Config
from floodseg.data import list_samples, read_image, read_mask
from floodseg.metrics import METRICS, scores

COLORS = {"unet": "#2a78d6", "deeplabv3plus": "#e8590c", "unet_scratch": "#8fb8ea",
          "deeplabv3plus_scratch": "#f4a77a", "hsv_bayes": "#7a7a7a"}
SHORT = {"unet": "U-Net", "deeplabv3plus": "DeepLabV3+", "unet_scratch": "U-Net\n(scratch)",
         "deeplabv3plus_scratch": "DeepLabV3+\n(scratch)", "hsv_bayes": "Klasik\nHSV-Bayes"}
METRIC_LABEL = {"iou_flood": "IoU banjir", "iou_background": "IoU latar", "miou": "mIoU", "dice": "Dice/F1",
                "precision": "Precision", "recall": "Recall", "accuracy": "Akurasi piksel"}


# ---------------------------------------------------------------------------- data hasil
def model_order(cfg: Config) -> list[str]:
    return [cfg["baseline"]["name"], *cfg["main_models"], *cfg["ablation_models"]]


def load_results(cfg: Config) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """Metrik per foto semua model. Model yang foldnya belum lengkap dicatat (tidak ikut uji statistik)."""
    found = {n: sorted((cfg.results / n).glob("fold*/test_metrics.csv")) for n in model_order(cfg)}
    # lengkap = semua fold config; pada mode smoke cukup sama dengan jumlah fold terbanyak yang ada
    k = cfg["data"]["folds"] if "smoke" not in cfg.results.name else max(len(f) for f in found.values())
    frames, complete, status = [], [], {}
    for name, files in found.items():
        if not files:
            status[name] = "belum dijalankan"
            continue
        frames.append(pd.concat([pd.read_csv(f, dtype={"id": str}) for f in files], ignore_index=True))
        status[name] = f"{len(files)}/{k} fold"
        if len(files) == k:
            complete.append(name)
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return data, complete, status


def bootstrap_mean_ci(values: np.ndarray, n: int, seed: int, level: float = 0.95) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    return tuple(np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2]))


def summary_table(cfg: Config, data: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    rows = []
    for name in names:
        d = data[data.model == name]
        row = {"model": name, "label": cfg.model_label(name), "foto": len(d)}
        for m in METRICS:
            row[f"{m}_mean"] = d[m].mean()
            row[f"{m}_sd"] = d[m].std()
        for m in ("iou_flood", "miou", "dice"):
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = bootstrap_mean_ci(d[m].to_numpy(), cfg["eval"]["bootstrap"], cfg.seed)
        pooled = scores(*(int(d[c].sum()) for c in ("tp", "fp", "fn", "tn")))
        row.update({f"global_{m}": pooled[m] for m in ("iou_flood", "iou_background", "miou", "dice")})
        per_fold = d.groupby("fold").iou_flood.mean()
        row["iou_flood_fold_mean"], row["iou_flood_fold_sd"] = per_fold.mean(), per_fold.std()
        infos = [pd.read_json(p, typ="series") for p in sorted((cfg.results / name).glob("fold*/info.json"))]
        if infos:
            row["epoch_rerata"] = np.mean([i["epochs_run"] for i in infos])
            row["epoch_terbaik_rerata"] = np.mean([i["best_epoch"] for i in infos])
            row["menit_latih_per_fold"] = np.mean([i["train_seconds"] for i in infos]) / 60
        rows.append(row)
    return pd.DataFrame(rows)


def rank_biserial(diff: np.ndarray) -> float:
    """Ukuran efek Wilcoxon: (W+ − W−)/(W+ + W−), −1…1. Positif = model pertama lebih baik."""
    d = diff[diff != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def comparison_table(cfg: Config, data: pd.DataFrame, complete: list[str], metric: str = "iou_flood") -> pd.DataFrame:
    rows = []
    for a, b in cfg["eval"]["comparisons"]:
        if a not in complete or b not in complete:
            continue
        pa = data[data.model == a].set_index("id")[metric]
        pb = data[data.model == b].set_index("id")[metric]
        ids = pa.index.intersection(pb.index)
        diff = (pa[ids] - pb[ids]).to_numpy()
        test = stats.wilcoxon(pa[ids], pb[ids], zero_method="wilcox", alternative="two-sided")
        low, high = bootstrap_mean_ci(diff, cfg["eval"]["bootstrap"], cfg.seed)
        rows.append({"model_a": a, "model_b": b, "metrik": metric, "n_foto": len(ids),
                     "rerata_a": pa[ids].mean(), "rerata_b": pb[ids].mean(), "selisih_rerata": diff.mean(),
                     "ci95_low": low, "ci95_high": high, "median_selisih": float(np.median(diff)),
                     "a_lebih_baik": int((diff > 0).sum()), "b_lebih_baik": int((diff < 0).sum()),
                     "seri": int((diff == 0).sum()), "p_wilcoxon": float(test.pvalue),
                     "efek_rank_biserial": rank_biserial(diff)})
    table = pd.DataFrame(rows)
    if len(table):
        table["p_holm"] = holm(table.p_wilcoxon.tolist())
        table["signifikan"] = table.p_holm < cfg["eval"]["alpha"]
    return table


# ---------------------------------------------------------------------------- efisiensi
def efficiency_table(cfg: Config, names: list[str], log=print) -> pd.DataFrame:
    """Parameter, GFLOPs, waktu inferensi (MPS/GPU dan CPU). Bobot acak cukup: waktu tidak bergantung bobot."""
    import torch

    from floodseg.baseline import HsvBayes
    from floodseg.models import build_model, count_gflops, count_params, device, time_inference

    size, ev = cfg["data"]["input_size"], cfg["eval"]
    rows, seen = [], {}
    dev = device()
    for name in names:
        if name == cfg["baseline"]["name"]:
            continue
        spec = cfg["models"][name]
        key = (spec["arch"], spec["encoder"])          # versi scratch = arsitektur sama → angka sama
        if key not in seen:
            model = build_model(spec, pretrained=False)
            row = {"params_juta": count_params(model) / 1e6, "gflops": count_gflops(model, size)}
            accel = time_inference(model, size, dev, ev["timing_warmup"], ev["timing_repeats"]) if dev.type != "cpu" else []
            torch.set_num_threads(torch.get_num_threads())
            cpu = time_inference(model, size, torch.device("cpu"), ev["timing_warmup"], ev["timing_repeats"])
            row.update({"perangkat_akselerator": dev.type, "ms_akselerator_median": float(np.median(accel)) if accel else math.nan,
                        "ms_cpu_median": float(np.median(cpu))})
            seen[key] = row
            log(f"efisiensi {spec['arch']}: {row['params_juta']:.1f} jt param, {row['gflops']:.1f} GFLOPs, "
                f"{row['ms_akselerator_median']:.1f} ms {dev.type}, {row['ms_cpu_median']:.1f} ms CPU")
        rows.append({"model": name, "label": cfg.model_label(name), **seen[key]})
    # baseline klasik: waktu prediksi per foto di CPU (termasuk resize ke ukuran asli)
    b = cfg["baseline"]
    samples = list_samples(cfg)[:ev["timing_repeats"]]
    imgs = [read_image(s.image) for s in samples]
    clf = HsvBayes(b["bins"], b["blur"], b["morph_kernel"], b["work_size"]).fit(
        imgs, [read_mask(s.mask, cfg["data"]["mask_threshold"]) for s in samples], b["pixels_per_image"], cfg.seed)
    import time

    times = []
    for img in imgs:
        t0 = time.perf_counter()
        clf.predict_probability(img)
        times.append((time.perf_counter() - t0) * 1000)
    rows.insert(0, {"model": b["name"], "label": b["label"], "params_juta": 16 ** 3 / 1e6, "gflops": math.nan,
                    "perangkat_akselerator": "-", "ms_akselerator_median": math.nan,
                    "ms_cpu_median": float(np.median(times))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- tabel
def fmt(v, d=3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "ya" if v else "tidak"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, float) and abs(v) < 1e-3 and v != 0:
        return f"{v:.2e}"
    return f"{v:.{d}f}"


def write_table(df: pd.DataFrame, out: Path, name: str, title: str, note: str = "") -> None:
    df.to_csv(out / f"{name}.csv", index=False)
    lines = [f"# {title}", ""]
    if note:
        lines += [note, ""]
    lines.append("| " + " | ".join(df.columns) + " |")
    lines.append("|" + "---|" * len(df.columns))
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) if not isinstance(v, str) else v for v in row) + " |")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------- grafik
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    return plt


def plot_boxplot(data: pd.DataFrame, names: list[str], out: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    values = [data[data.model == n].iou_flood.to_numpy() for n in names]
    bp = ax.boxplot(values, patch_artist=True, widths=0.55, showfliers=False, medianprops={"color": "black"})
    for patch, n in zip(bp["boxes"], names):
        patch.set(facecolor=COLORS[n], alpha=0.45)
    rng = np.random.default_rng(0)
    for i, (v, n) in enumerate(zip(values, names), start=1):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=5, color=COLORS[n], alpha=0.6, linewidths=0)
        ax.scatter(i, v.mean(), marker="D", s=22, color="white", edgecolors="black", zorder=3)
    ax.set_xticks(range(1, len(names) + 1), [SHORT[n] for n in names])
    ax.set_ylabel("IoU banjir per foto")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Sebaran IoU banjir per foto (5-fold, setiap foto diuji sekali); ◇ = rerata")
    fig.tight_layout()
    fig.savefig(out / "grafik_boxplot_iou.png")
    plt.close(fig)


def plot_metric_bars(summary: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    metrics = ["iou_flood", "iou_background", "miou", "dice", "precision", "recall"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(metrics))
    width = 0.8 / len(summary)
    for i, row in enumerate(summary.itertuples()):
        vals = [getattr(row, f"{m}_mean") for m in metrics]
        offs = x + (i - (len(summary) - 1) / 2) * width
        ax.bar(offs, vals, width * 0.92, color=COLORS[row.model], label=SHORT[row.model].replace("\n", " "))
        for m_i, m in enumerate(("iou_flood", "miou", "dice")):
            j = metrics.index(m)
            low, high = getattr(row, f"{m}_ci_low"), getattr(row, f"{m}_ci_high")
            ax.errorbar(offs[j], vals[j], yerr=[[vals[j] - low], [high - vals[j]]], color="black", capsize=2, lw=0.8)
    ax.set_xticks(x, [METRIC_LABEL[m] for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rerata per foto")
    ax.legend(ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Metrik per model (galat: bootstrap 95% untuk IoU banjir, mIoU, Dice)")
    fig.tight_layout()
    fig.savefig(out / "grafik_metrik.png", bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(cfg: Config, names: list[str], out: Path) -> None:
    plt = _plt()
    names = [n for n in names if n in cfg["models"]]
    if not names:
        return
    fig, axes = plt.subplots(2, len(names), figsize=(4 * len(names), 5.5), squeeze=False, sharey="row")
    for col, name in enumerate(names):
        for path in sorted((cfg.results / name).glob("fold*/history.csv")):
            h = pd.read_csv(path)
            fold = path.parent.name.replace("fold", "")
            axes[0, col].plot(h.epoch, h.train_loss, color=COLORS[name], alpha=0.5, lw=1)
            axes[0, col].plot(h.epoch, h.val_loss, color="black", alpha=0.5, lw=1, ls="--")
            axes[1, col].plot(h.epoch, h.val_iou_flood, lw=1, label=f"fold {fold}")
        axes[0, col].set_title(SHORT[name].replace("\n", " "))
        axes[1, col].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss (garis = latih, putus = validasi)")
    axes[1, 0].set_ylabel("IoU banjir validasi")
    axes[1, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "grafik_kurva_latih.png")
    plt.close(fig)


def plot_pair_scatter(data: pd.DataFrame, a: str, b: str, out: Path) -> None:
    plt = _plt()
    pa = data[data.model == a].set_index("id").iou_flood
    pb = data[data.model == b].set_index("id").iou_flood
    ids = pa.index.intersection(pb.index)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.scatter(pb[ids], pa[ids], s=9, alpha=0.6, color=COLORS[a])
    ax.plot([0, 1], [0, 1], color="black", lw=0.8)
    ax.set_xlabel(f"IoU banjir {SHORT[b]}")
    ax.set_ylabel(f"IoU banjir {SHORT[a]}")
    ax.set_title(f"Per foto: di atas garis = {SHORT[a]} lebih baik", fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / f"grafik_sebar_{a}_vs_{b}.png")
    plt.close(fig)


def plot_iou_vs_fraction(cfg: Config, data: pd.DataFrame, names: list[str], out: Path) -> None:
    plt = _plt()
    folds = pd.read_csv(cfg.results / "folds.csv", dtype={"id": str}).set_index("id").flood_fraction
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for n in names:
        d = data[data.model == n]
        ax.scatter(folds[d.id], d.iou_flood, s=7, alpha=0.5, color=COLORS[n], label=SHORT[n].replace("\n", " "))
    ax.set_xlabel("Proporsi piksel banjir pada ground truth")
    ax.set_ylabel("IoU banjir")
    ax.set_title("Apakah banjir kecil lebih sulit?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "grafik_iou_vs_luas_banjir.png")
    plt.close(fig)


def error_overlay(img: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Hijau = benar banjir (TP), merah = salah tebak banjir (FP), biru = banjir terlewat (FN)."""
    over = img.copy()
    colors = {(1, 1): (40, 200, 40), (0, 1): (230, 40, 40), (1, 0): (40, 90, 240)}
    for (g, p), c in colors.items():
        sel = (gt == g) & (pred == p)
        over[sel] = (0.45 * over[sel] + 0.55 * np.array(c)).astype(np.uint8)
    return over


def plot_examples(cfg: Config, data: pd.DataFrame, names: list[str], ids: list[str], out: Path, filename: str,
                  title: str) -> None:
    plt = _plt()
    samples = {s.id: s for s in list_samples(cfg)}
    cols = 2 + len(names)
    fig, axes = plt.subplots(len(ids), cols, figsize=(2.1 * cols, 1.65 * len(ids)), squeeze=False)
    for r, sid in enumerate(ids):
        img = read_image(samples[sid].image)
        gt = read_mask(samples[sid].mask, cfg["data"]["mask_threshold"])
        f = 384 / max(img.shape[:2])
        small = lambda a, interp=cv2.INTER_NEAREST: cv2.resize(a, None, fx=f, fy=f, interpolation=interp)
        img_s, gt_s = small(img, cv2.INTER_AREA), small(gt)
        panels = [(img_s, f"foto {sid}"), (np.stack([gt_s * 255] * 3, -1), "ground truth")]
        for n in names:
            pred = (cv2.imread(str(cfg.results / "preds" / n / f"{sid}.png"), 0) > 127).astype(np.uint8)
            iou = data[(data.model == n) & (data.id == sid)].iou_flood.iloc[0]
            panels.append((error_overlay(img_s, gt_s, small(pred)), f"{SHORT[n].replace(chr(10), ' ')}\nIoU {iou:.2f}"))
        for c, (p, t) in enumerate(panels):
            axes[r, c].imshow(p)
            axes[r, c].set_title(t, fontsize=6.5)
            axes[r, c].axis("off")
    fig.suptitle(title + "\nhijau = banjir benar (TP), merah = salah tebak banjir (FP), biru = banjir terlewat (FN)",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(out / filename, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------- ringkasan
def write_overview(cfg: Config, summary: pd.DataFrame, comp: pd.DataFrame, eff: pd.DataFrame | None,
                   status: dict[str, str], out: Path) -> Path:
    lines = ["# Ringkasan — Segmentasi area banjir: U-Net vs DeepLabV3+", "",
             "Dataset: Flood Area Segmentation (Kaggle), 2 label: banjir vs latar. Evaluasi 5-fold cross-validation "
             "berstrata; setiap foto diuji tepat satu kali oleh model yang tidak pernah melihatnya. Metrik dihitung "
             "pada resolusi asli foto.", "", "Status model: " + ", ".join(f"{k} = {v}" for k, v in status.items()), "",
             "## Kualitas segmentasi (rerata per foto, CI bootstrap 95%)", "",
             "| Model | IoU banjir | IoU latar | mIoU | Dice | Precision | Recall | IoU banjir global | IoU banjir per fold (rerata ± sd) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in summary.itertuples():
        lines.append(
            f"| {r.label} | {r.iou_flood_mean:.3f} [{r.iou_flood_ci_low:.3f}–{r.iou_flood_ci_high:.3f}] | "
            f"{r.iou_background_mean:.3f} | {r.miou_mean:.3f} [{r.miou_ci_low:.3f}–{r.miou_ci_high:.3f}] | "
            f"{r.dice_mean:.3f} | {r.precision_mean:.3f} | {r.recall_mean:.3f} | {r.global_iou_flood:.3f} | "
            f"{r.iou_flood_fold_mean:.3f} ± {r.iou_flood_fold_sd:.3f} |")
    if eff is not None and len(eff):
        lines += ["", "## Efisiensi (masukan 512×512, batch 1)", "",
                  "| Model | Parameter (juta) | GFLOPs | ms akselerator | ms CPU |", "|---|---|---|---|---|"]
        for r in eff.itertuples():
            lines.append(f"| {r.label} | {fmt(r.params_juta, 2)} | {fmt(r.gflops, 1)} | {fmt(r.ms_akselerator_median, 1)} "
                         f"({r.perangkat_akselerator}) | {fmt(r.ms_cpu_median, 1)} |")
    if len(comp):
        lines += ["", "## Uji berpasangan (Wilcoxon signed-rank pada IoU banjir per foto, koreksi Holm)", ""]
        for r in comp.itertuples():
            better = SHORT[r.model_a] if r.selisih_rerata > 0 else SHORT[r.model_b]
            verdict = (f"**{better.replace(chr(10), ' ')} lebih baik secara signifikan**" if r.signifikan
                       else "tidak berbeda signifikan")
            lines.append(f"- {cfg.model_label(r.model_a)} vs {cfg.model_label(r.model_b)}: selisih rerata "
                         f"{r.selisih_rerata:+.4f} (CI95 {r.ci95_low:+.4f} s/d {r.ci95_high:+.4f}), menang/kalah/seri "
                         f"{r.a_lebih_baik}/{r.b_lebih_baik}/{r.seri}, p Holm = {fmt(r.p_holm, 4)}, efek r = "
                         f"{r.efek_rank_biserial:+.2f} → {verdict}.")
    lines += ["", "Tabel lengkap: tabel_ringkasan, tabel_uji_statistik, tabel_efisiensi, metrik_per_foto (CSV + MD).",
              "Grafik: grafik_boxplot_iou, grafik_metrik, grafik_kurva_latih, grafik_sebar_*, grafik_iou_vs_luas_banjir, "
              "contoh_prediksi, contoh_gagal."]
    path = out / "RINGKASAN.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_report(cfg: Config, timing: bool = True, log=print) -> Path:
    out = cfg.results / "report"
    out.mkdir(parents=True, exist_ok=True)
    data, complete, status = load_results(cfg)
    if data.empty:
        raise SystemExit("belum ada hasil — jalankan train / baseline dulu")
    names = [n for n in model_order(cfg) if n in set(data.model)]
    data.to_csv(out / "metrik_per_foto.csv", index=False)
    summary = summary_table(cfg, data, names)
    write_table(summary, out, "tabel_ringkasan", "Ringkasan metrik per model",
                "Rerata ± sd per foto; CI bootstrap 95% atas foto; global = dari confusion matrix gabungan semua foto.")
    comp = comparison_table(cfg, data, complete)
    if len(comp):
        write_table(comp, out, "tabel_uji_statistik", "Uji Wilcoxon signed-rank berpasangan (IoU banjir per foto)",
                    "p_holm = p terkoreksi Holm untuk semua perbandingan; efek = korelasi rank-biserial "
                    "(positif = model_a lebih baik).")
    eff = None
    eff_path = out / "tabel_efisiensi.csv"
    if timing:
        eff = efficiency_table(cfg, names, log)
        write_table(eff, out, "tabel_efisiensi", "Efisiensi model (masukan 512×512, batch 1, median)",
                    "Waktu = forward pass saja, setelah pemanasan. Baseline klasik: per foto di CPU, termasuk resize.")
    elif eff_path.exists():
        eff = pd.read_csv(eff_path)

    plot_boxplot(data, names, out)
    plot_metric_bars(summary, out)
    plot_training_curves(cfg, [n for n in names if n in cfg["main_models"]], out)
    plot_iou_vs_fraction(cfg, data, [n for n in names if n in [cfg["baseline"]["name"], *cfg["main_models"]]], out)
    main = [n for n in cfg["main_models"] if n in complete]
    if len(main) == 2:
        plot_pair_scatter(data, main[1], main[0], out)
    shown = [n for n in [cfg["baseline"]["name"], *cfg["main_models"]] if n in names]
    common = set.intersection(*(set(data[data.model == n].id) for n in shown))
    ref = data[data.model.isin(cfg["main_models"]) & data.id.isin(common)].groupby("id").iou_flood.mean().sort_values()
    if len(ref):
        k = min(cfg["eval"]["examples"], len(ref))
        pick = [ref.index[int(round(q))] for q in np.linspace(len(ref) - 1, 0, k)]
        plot_examples(cfg, data, shown, pick, out, "contoh_prediksi.png",
                      "Contoh prediksi dari IoU rerata tertinggi (atas) sampai terendah (bawah)")
        plot_examples(cfg, data, shown, list(ref.index[:min(4, len(ref))]), out, "contoh_gagal.png",
                      "Kasus tersulit (IoU rerata U-Net & DeepLabV3+ terendah)")
    path = write_overview(cfg, summary, comp, eff, status, out)
    log(f"laporan → {out}")
    return path
