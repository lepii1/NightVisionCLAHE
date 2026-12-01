"""
METRIK EVALUASI.
Dengan gambar 'high' (target): PSNR, SSIM, GMS (kemiripan detail), AMBE.
Tanpa 'high': Brightness, Contrast. Selalu: Entropy dan estimasi Noise.
"""
import cv2
import numpy as np


_C1, _C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2


def psnr(a, b):
    return float(cv2.PSNR(a, b))


def ssim(a, b):
    """SSIM (Wang et al., 2004) - jendela Gaussian 11x11, sigma 1.5, rata-rata seluruh kanal."""
    a = a.astype(np.float32); b = b.astype(np.float32)
    k, s = (11, 11), 1.5
    mu_a, mu_b = cv2.GaussianBlur(a, k, s), cv2.GaussianBlur(b, k, s)
    saa = cv2.GaussianBlur(a * a, k, s) - mu_a ** 2
    sbb = cv2.GaussianBlur(b * b, k, s) - mu_b ** 2
    sab = cv2.GaussianBlur(a * b, k, s) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + _C1) * (2 * sab + _C2)) / ((mu_a ** 2 + mu_b ** 2 + _C1) * (saa + sbb + _C2))
    return float(m[5:-5, 5:-5].mean())


def gms(a, b, c=170.0):
    """Gradient Magnitude Similarity: kemiripan detail/tepi terhadap target (0-1, tinggi = detail mirip)."""
    def grad(x):
        x = cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.8)
        return np.sqrt(cv2.Sobel(x, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(x, cv2.CV_32F, 0, 1) ** 2)
    A, B = grad(a), grad(b)
    return float(((2 * A * B + c) / (A ** 2 + B ** 2 + c)).mean())


def entropy_gray(gray):
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = hist / hist.sum(); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def estimate_noise(gray):
    """Estimasi sigma noise (Immerkaer, 1996), tanpa referensi."""
    h, w = gray.shape
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), -1, M)[1:-1, 1:-1]
    return float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))


def compute_metrics(out, gt=None):
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    m = {}
    if gt is not None:
        m["PSNR"] = psnr(out, gt)
        m["SSIM"] = ssim(out, gt)
        m["GMS"] = gms(out, gt)
        m["AMBE"] = abs(float(out.mean()) - float(gt.mean()))     # selisih kecerahan terhadap target (kecil = baik)
    else:
        m["Brightness"] = float(gray.mean())
        m["Contrast"] = float(gray.std())
    m["Entropy"] = entropy_gray(gray)
    m["Noise"] = estimate_noise(gray)
    return m


def evaluate(images, fn):
    """Jalankan fn pada tiap gambar low. Return (rata-rata metrik, daftar per gambar)."""
    per = [compute_metrics(fn(low), high) for _, low, high in images]
    avg = {k: float(np.mean([m[k] for m in per])) for k in per[0]}
    return avg, per


def print_table(rows):
    keys = list(next(iter(rows.values())))
    w = max(len(n) for n in rows) + 2
    print(f"{'Metode':<{w}}" + "".join(f"{k:>11}" for k in keys))
    print("-" * (w + 11 * len(keys)))
    for name, r in rows.items():
        print(f"{name:<{w}}" + "".join(f"{r[k]:>11.3f}" for k in keys))
    if "PSNR" in keys:
        print("\nPSNR/SSIM/GMS/Entropy: lebih tinggi lebih baik | AMBE/Noise: lebih rendah lebih baik")
        print("CATATAN: PSNR/SSIM cenderung menyukai gambar yang HALUS. Selalu cek juga gambar *_banding.png secara visual.")
    else:
        print("\nBrightness: ideal ±100-130 | Contrast & Entropy: lebih tinggi = lebih detail | Noise: lebih rendah lebih baik")
