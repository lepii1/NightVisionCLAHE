"""
LAPORAN: perbandingan metode (ablasi), tabel CSV, grafik, dan penyimpanan gambar hasil.
"""
import os
import csv

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # simpan grafik ke file (tanpa membuka jendela)
import matplotlib.pyplot as plt

from .config import CONFIG, P
from .pipeline import enhance, he_global
from .metrics import compute_metrics, print_table
from .dataset import write_img

def make_methods(best, has_gt):
    ours = "USULAN (parameter optimal)" if has_gt else "USULAN (parameter default)"
    methods = {
        "Low (tanpa proses)":                 lambda x: x,
        "HE global":                          he_global,
        "CLAHE saja":                         lambda x: enhance(x, P(USE_GAIN=False, USE_DENOISE=False)),
        "Gain saja":                          lambda x: enhance(x, P(USE_DENOISE=False, USE_CLAHE=False)),
        "Gain + CLAHE":                       lambda x: enhance(x, P(USE_DENOISE=False)),
        "Denoise + Gain":                     lambda x: enhance(x, P(USE_CLAHE=False)),
        "Denoise + Gain + CLAHE (default)":   lambda x: enhance(x, P()),
        ours:                                 lambda x: enhance(x, best),
    }
    return methods, ours


def save_csv(summary, per_image, test, out_dir):
    keys = list(next(iter(summary.values())))
    with open(os.path.join(out_dir, "hasil_evaluasi_ringkasan.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["Metode"] + keys)
        for n, r in summary.items():
            w.writerow([n] + [f"{r[k]:.4f}" for k in keys])
    with open(os.path.join(out_dir, "hasil_evaluasi_per_gambar.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["Metode", "Gambar"] + keys)
        for n, per in per_image.items():
            for (nm, _, _), m in zip(test, per):
                w.writerow([n, nm] + [f"{m[k]:.4f}" for k in keys])


def save_param_effects(res1, res2, metric, path):
    panels = [(k, v, res1) for k, v in CONFIG["GRID_STRUKTUR"].items() if len(v) > 1] + \
             [(k, v, res2) for k, v in CONFIG["GRID_NUMERIK"].items() if len(v) > 1]
    if not panels:
        return
    cols = 3
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.4 * rows))
    axes = np.array(axes).reshape(-1)
    for ax in axes[len(panels):]:
        ax.axis("off")
    for ax, (k, vals, res) in zip(axes, panels):
        best = [max(r[metric] for r in res if r[k] == v) for v in vals]
        ax.bar([str(v) for v in vals], best, color="#4C78A8")
        ax.set_title(k, fontsize=10); ax.set_ylabel(metric)
        lo, hi = min(best), max(best)
        ax.set_ylim(lo - (hi - lo) * 0.6 - 1e-6, hi + (hi - lo) * 0.3 + 1e-6)
        for i, b in enumerate(best):
            ax.text(i, b, f"{b:.3f}", ha="center", va="bottom", fontsize=8)
    plt.suptitle(f"Skor {metric} terbaik untuk tiap nilai parameter (data train)")
    plt.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def save_method_bars(summary, has_gt, path):
    names = list(summary)
    keys = ["PSNR", "SSIM", "GMS"] if has_gt else ["Brightness", "Contrast", "Noise"]
    hint = {"PSNR": "lebih tinggi = lebih baik", "SSIM": "lebih tinggi = lebih baik",
            "GMS": "detail mirip target, lebih tinggi = lebih baik",
            "Brightness": "ideal ±100-130", "Contrast": "lebih tinggi = lebih tajam", "Noise": "lebih rendah = lebih baik"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    for ax, key in zip(axes, keys):
        vals = [summary[n][key] for n in names]
        colors = ["#E45756" if n.startswith("USULAN") else "#9AA5B1" for n in names]
        ax.barh(range(len(names)), vals, color=colors)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names if key == keys[0] else [""] * len(names), fontsize=8)
        ax.invert_yaxis(); ax.set_title(f"{key} ({hint[key]})", fontsize=10)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    plt.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def save_visual_comparison(test, methods, ours, has_gt, path, n_max=5):
    show = ["Low (tanpa proses)", "HE global", "CLAHE saja", ours]
    n_show = min(n_max, len(test))
    ncol = len(show) + (1 if has_gt else 0)
    fig, axes = plt.subplots(n_show, ncol, figsize=(3.6 * ncol, 2.7 * n_show))
    axes = np.array(axes).reshape(n_show, ncol)
    for i in range(n_show):
        _, low, high = test[i]
        for j, mname in enumerate(show):
            out = methods[mname](low)
            m = compute_metrics(out, high)
            info = f"PSNR {m['PSNR']:.1f} | SSIM {m['SSIM']:.3f}" if has_gt else f"Terang {m['Brightness']:.0f} | Kontras {m['Contrast']:.0f}"
            axes[i, j].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
            axes[i, j].set_title((mname + "\n" + info) if i == 0 else info, fontsize=8)
        if has_gt:
            axes[i, -1].imshow(cv2.cvtColor(high, cv2.COLOR_BGR2RGB))
            axes[i, -1].set_title("High (target)" if i == 0 else "", fontsize=8)
        for ax in axes[i]:
            ax.axis("off")
    plt.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def save_steps(sample, best, has_gt, path):
    _, low, high = sample
    out, steps = enhance(low, best, return_steps=True)
    rows = {k: compute_metrics(v, high) for k, v in steps.items()}
    if has_gt:
        steps["High (target)"] = high
    n = len(steps)
    fig, axes = plt.subplots(2, n, figsize=(3.8 * n, 5.8))
    for i, (title, img) in enumerate(steps.items()):
        axes[0, i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[0, i].set_title(title, fontsize=9); axes[0, i].axis("off")
        axes[1, i].hist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).ravel(), bins=128, range=(0, 255), color="gray")
        axes[1, i].set_xlim(0, 255); axes[1, i].set_title("Histogram", fontsize=8)
    plt.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    print("\nTahap pipeline pada 1 gambar:")
    print_table(rows)


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def save_all_results(test, best, out_dir, has_gt):
    for name, low, high in test:
        out = enhance(low, best)
        write_img(os.path.join(out_dir, f"{name}_hasil.png"), out)
        m = compute_metrics(out, high)
        if has_gt:
            combo = np.hstack([label(low, "Low"), label(out, f"Hasil  PSNR {m['PSNR']:.1f} SSIM {m['SSIM']:.3f}"), label(high, "High (target)")])
        else:
            combo = np.hstack([label(low, "Low (gelap)"), label(out, f"Hasil  Terang {m['Brightness']:.0f}")])
        write_img(os.path.join(out_dir, f"{name}_banding.png"), combo)
