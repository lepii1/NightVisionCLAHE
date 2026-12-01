"""
OPTIMASI PARAMETER: grid search dua tahap pada data train (butuh gambar 'high').
  Tahap 1: struktur pipeline (kekuatan denoise, metode denoise, mode gain)
  Tahap 2: nilai parameter (target terang, clip & tile CLAHE)
"""
import time
import itertools

import numpy as np

from .config import CONFIG, P
from .pipeline import stage_pre, stage_gain, stage_post, stage_clahe
from .metrics import psnr, ssim


def grid_search(images, grid, metric="SSIM", base=None, label=""):
    base = base or CONFIG["PARAMS"]
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])]
    print(f"{label}: {len(combos)} kombinasi x {len(images)} gambar ...")
    t0 = time.time()

    pre_c, gain_c, post_c, results = {}, {}, {}, []
    for ci, c in enumerate(combos, 1):
        p = dict(base, **c, USE_DENOISE=True, USE_GAIN=True, USE_CLAHE=True)
        scores = []
        for i, (_, low, high) in enumerate(images):
            k1 = (i, p["PRE_K"])
            if k1 not in pre_c:
                pre_c[k1] = stage_pre(low, p)
            k2 = k1 + (p["GAIN_MODE"], p["TARGET_MEAN"])
            if k2 not in gain_c:
                gain_c[k2] = stage_gain(pre_c[k1], p)
            k3 = k2 + (p["DENOISE_METHOD"],)
            if k3 not in post_c:
                post_c[k3] = stage_post(gain_c[k2], p)
            out = stage_clahe(post_c[k3], p)
            scores.append((psnr(out, high), ssim(out, high)))
        s = np.mean(scores, axis=0)
        results.append({**c, "PSNR": float(s[0]), "SSIM": float(s[1]), "SCORE": float(s[1] + s[0] / 100.0)})
        if ci % 12 == 0 or ci == len(combos):
            print(f"\r  {ci}/{len(combos)} selesai ({time.time() - t0:.0f} dtk)", end="")
    print()
    results.sort(key=lambda r: r[metric], reverse=True)
    return results


def print_top(results, keys, metric, n=5):
    print(f"  Top {n} (menurut {metric}, data train):")
    hdr = keys + ["PSNR", "SSIM"]
    print("  " + "".join(f"{h:>15}" for h in hdr))
    for r in results[:n]:
        print("  " + "".join(f"{r[h]:>15.3f}" if h in ("PSNR", "SSIM") else f"{str(r[h]):>15}" for h in hdr))


def find_best_params(train, cfg=CONFIG):
    """Jalankan grid search dua tahap. Return (parameter_terbaik, hasil_tahap1, hasil_tahap2)."""
    metric = cfg["OPT_METRIC"]
    print()
    res1 = grid_search(train, cfg["GRID_STRUKTUR"], metric, label="Tahap 1 (struktur pipeline)")
    print_top(res1, list(cfg["GRID_STRUKTUR"]), metric)
    best1 = P(**{k: res1[0][k] for k in cfg["GRID_STRUKTUR"]})

    res2 = grid_search(train, cfg["GRID_NUMERIK"], metric, base=best1, label="\nTahap 2 (nilai parameter)")
    print_top(res2, list(cfg["GRID_NUMERIK"]), metric)
    best = dict(best1, **{k: res2[0][k] for k in cfg["GRID_NUMERIK"]})

    keys = list(cfg["GRID_STRUKTUR"]) + list(cfg["GRID_NUMERIK"])
    print("\nPARAMETER OPTIMAL:", {k: best[k] for k in keys})
    edge = [k for k, v in cfg["GRID_NUMERIK"].items() if len(v) > 1 and best[k] in (min(v), max(v))]
    if edge:
        print(f"PERINGATAN: nilai optimal di TEPI rentang pencarian untuk {edge} -> pertimbangkan memperluas GRID_NUMERIK.")
    return best, res1, res2
