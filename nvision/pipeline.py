"""
PIPELINE PENINGKATAN CITRA (inti metode):

  Reduksi noise (gambar masih gelap) -> Auto Gain (penerangan) -> Reduksi noise lanjutan -> CLAHE
"""
import cv2
import numpy as np

from .metrics import estimate_noise


def denoise_dark(img, k=2.0, chroma=6.0, hmax=30):
    """
    Reduksi noise pada gambar yang MASIH GELAP (sebelum diterangkan).
    Luminance: Non-Local Means dengan kekuatan h = k x (noise terukur) -> otomatis menyesuaikan tiap gambar.
    Chroma: diperhalus (noise warna pada gambar gelap sangat besar, mata kurang peka terhadap detail warna).
    """
    y, cr, cb = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb))
    h = float(np.clip(k * estimate_noise(y), 1.0, hmax))
    y = cv2.fastNlMeansDenoising(y, None, h, 7, 21)
    cr = cv2.GaussianBlur(cr, (0, 0), chroma)
    cb = cv2.GaussianBlur(cb, (0, 0), chroma)
    return cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)


def local_illum(img, gamma=0.5):
    """Penerangan adaptif lokal (gaya Retinex): area paling gelap diterangkan lebih kuat."""
    f = img.astype(np.float32) / 255.0
    L0 = f.max(axis=2)
    h, w = L0.shape
    small = cv2.resize(L0, (max(w // 4, 16), max(h // 4, 16)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(cv2.bilateralFilter(small, 9, 0.08, 5), (0, 0), 3)
    L = np.clip(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), 0.03, 1.0)
    out = np.clip(f * (L ** (gamma - 1.0))[..., None], 0, 1)
    return (out * 255 + 0.5).astype(np.uint8)


def auto_gain(img, target_mean=110, lo_pct=1.0, hi_pct=99.7, max_gain=12.0):
    """Penerangan global: black level + stretch + gamma adaptif menuju rata-rata kecerahan target."""
    f = img.astype(np.float32)
    gray = f.mean(axis=2)[::2, ::2]
    lo, hi = np.percentile(gray, [lo_pct, hi_pct])
    hi = max(hi, lo + 255.0 / max_gain)
    g = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    mean_n = float(np.clip(g.mean(), 1e-3, 0.999))
    tgt = float(np.clip(target_mean / 255.0, 0.05, 0.95))
    gamma = float(np.clip(np.log(tgt) / np.log(mean_n), 0.3, 1.0))
    return np.clip((g ** gamma) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def denoise(img, method="bilateral", strength=1.0):
    """Reduksi noise lanjutan (pada gambar yang sudah diterangkan)."""
    if method == "none":
        return img
    if method == "gaussian":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=1.2 * strength)
    if method == "median":
        return cv2.medianBlur(img, 5)
    if method == "bilateral":
        return cv2.bilateralFilter(img, 9, 40 * strength, 7)
    if method == "lab_nlm":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.fastNlMeansDenoising(l, None, 12 * strength, 7, 21)
        a = cv2.GaussianBlur(a, (0, 0), 3); b = cv2.GaussianBlur(b, (0, 0), 3)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    raise ValueError(f"Metode denoise tidak dikenal: {method}")


def apply_clahe(img, clip=2.0, tile=8):
    """CLAHE pada kanal L (LAB) agar warna tidak bergeser."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile))).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def he_global(img):
    """Histogram Equalization biasa (pembanding)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((cv2.equalizeHist(l), a, b)), cv2.COLOR_LAB2BGR)


def stage_pre(img, p):
    if p.get("USE_DENOISE", True) and p.get("PRE_K", 0) > 0:
        return denoise_dark(img, p["PRE_K"], p.get("PRE_CHROMA", 6.0))
    return img


def stage_gain(img, p):
    if not p.get("USE_GAIN", True):
        return img
    if p.get("GAIN_MODE", "global") == "local":
        img = local_illum(img, p.get("ILLUM_GAMMA", 0.5))
    return auto_gain(img, p["TARGET_MEAN"], p.get("GAIN_LOW_PCT", 1.0), p.get("GAIN_HIGH_PCT", 99.7), p.get("MAX_GAIN", 12.0))


def stage_post(img, p):
    if p.get("USE_DENOISE", True):
        return denoise(img, p.get("DENOISE_METHOD", "none"), p.get("DENOISE_STRENGTH", 1.0))
    return img


def stage_clahe(img, p):
    if p.get("USE_CLAHE", True):
        return apply_clahe(img, p["CLAHE_CLIP"], p["CLAHE_TILE"])
    return img


def enhance(img, p, return_steps=False):
    steps = {"Input (low)": img}
    out = stage_pre(img, p)
    if out is not img: steps["Reduksi Noise (gelap)"] = out
    g = stage_gain(out, p)
    if g is not out: steps["Auto Gain"] = g
    out = stage_post(g, p)
    if out is not g: steps["Reduksi Noise (lanjutan)"] = out
    c = stage_clahe(out, p)
    if c is not out: steps["CLAHE"] = c
    return (c, steps) if return_steps else c
