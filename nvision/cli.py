"""
ANTARMUKA BARIS PERINTAH: mode 'dataset' dan mode 'image'.
"""
import os
import sys
import json
import time
import argparse

import numpy as np

from .config import CONFIG, P
from .dataset import prepare_data, read_img, write_img, IMG_EXT
from .pipeline import enhance
from .metrics import evaluate, print_table
from .optimize import find_best_params
from . import report


# =====================================================================================
#  MODE 1: DATASET
# =====================================================================================
def run_dataset(out_dir, optimize=True):
    os.makedirs(out_dir, exist_ok=True)
    train, test, has_gt = prepare_data(CONFIG)

    # ---- optimasi parameter (hanya jika ada 'high') ----
    best = P()
    if has_gt and optimize:
        best, res1, res2 = find_best_params(train)
        report.save_param_effects(res1, res2, CONFIG["OPT_METRIC"], os.path.join(out_dir, "grafik_pengaruh_parameter.png"))
    else:
        why = "mode tanpa 'high'" if not has_gt else "--no-optimize"
        print(f"\nParameter optimal tidak dicari ({why}). Memakai parameter DEFAULT.")

    with open(os.path.join(out_dir, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)

    # ---- evaluasi & ablasi ----
    methods, ours = report.make_methods(best, has_gt)
    summary, per_image = {}, {}
    for name, fn in methods.items():
        summary[name], per_image[name] = evaluate(test, fn)
    print(f"\nHasil pada {len(test)} gambar" + (" TEST (tidak dipakai saat mencari parameter):\n" if has_gt else " (tanpa referensi 'high'):\n"))
    print_table(summary)

    report.save_csv(summary, per_image, test, out_dir)
    report.save_method_bars(summary, has_gt, os.path.join(out_dir, "grafik_perbandingan_metode.png"))
    report.save_visual_comparison(test, methods, ours, has_gt, os.path.join(out_dir, "perbandingan_visual.png"))
    report.save_steps(test[0], best, has_gt, os.path.join(out_dir, "tahap_pipeline.png"))
    report.save_all_results(test, best, out_dir, has_gt)

    print(f"\nSELESAI. Semua keluaran ada di folder '{out_dir}/':")
    print("  *_hasil.png / *_banding.png   -> gambar hasil & perbandingan")
    print("  hasil_evaluasi_*.csv          -> tabel angka")
    print("  grafik_*.png, perbandingan_visual.png, tahap_pipeline.png")
    print("  best_params.json              -> parameter yang dipakai")


# =====================================================================================
#  MODE 2: GAMBAR SENDIRI
# =====================================================================================
def run_images(path, out_dir, params_file=None):
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(path):
        sys.exit(f"File/folder '{path}' tidak ditemukan.")

    params = P()
    pf = params_file or os.path.join(CONFIG["OUTPUT_DIR"], "best_params.json")
    if os.path.isfile(pf):
        with open(pf, encoding="utf-8") as f:
            params = dict(params, **json.load(f))
        print(f"Memakai parameter dari {pf}")
    else:
        print("Memakai parameter DEFAULT (jalankan mode 'dataset' dulu untuk parameter hasil optimasi).")

    files = [path] if os.path.isfile(path) else \
        sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(IMG_EXT))
    if not files:
        sys.exit("Tidak ada gambar yang ditemukan.")

    for fp in files:
        img = read_img(fp)
        out = enhance(img, params)
        base = os.path.splitext(os.path.basename(fp))[0]
        write_img(os.path.join(out_dir, f"{base}_hasil.png"), out)
        write_img(os.path.join(out_dir, f"{base}_banding.png"),
                  np.hstack([report.label(img, "Input (gelap)"), report.label(out, "Hasil")]))
        print(f"  {os.path.basename(fp)}: terang {img.mean():.0f} -> {out.mean():.0f}")
    print(f"\nSELESAI. {len(files)} gambar tersimpan di folder '{out_dir}/'.")


# =====================================================================================
#  CLI
# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description="Digital Night Vision: reduksi noise + CLAHE pada citra minim cahaya")
    sub = ap.add_subparsers(dest="mode")

    d = sub.add_parser("dataset", help="proses dataset LOL (low[/high])")
    d.add_argument("--dir", default=None, help="folder dataset atau archive.zip (default: CONFIG['DATASET_DIR'])")
    d.add_argument("--out", default=None, help="folder keluaran (default: CONFIG['OUTPUT_DIR'])")
    d.add_argument("--no-optimize", action="store_true", help="lewati pencarian parameter optimal")

    i = sub.add_parser("image", help="proses foto gelap milik sendiri (file atau folder)")
    i.add_argument("path", help="file gambar atau folder gambar")
    i.add_argument("--out", default="hasil_gambar", help="folder keluaran")
    i.add_argument("--params", default=None, help="file best_params.json (default: <folder keluaran dataset>/best_params.json bila ada)")

    args = ap.parse_args()
    try:                                    # cegah error karakter khusus di konsol Windows
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    t0 = time.time()

    try:
        if args.mode == "image":
            run_images(args.path, args.out, args.params)
        else:                               # default: dataset
            if args.mode == "dataset":
                if args.dir: CONFIG["DATASET_DIR"] = args.dir
                if args.out: CONFIG["OUTPUT_DIR"] = args.out
            run_dataset(CONFIG["OUTPUT_DIR"], optimize=not getattr(args, "no_optimize", False))
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        sys.exit(f"\nERROR: {e}")
    print(f"(total waktu: {time.time() - t0:.0f} dtk)")
