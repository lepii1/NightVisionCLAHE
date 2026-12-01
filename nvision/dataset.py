"""
DATASET: mencari & memuat pasangan gambar low (gelap) dan high (terang) secara otomatis.
Mendukung folder, file .zip, dan mode tanpa folder 'high'.
"""
import os
import zipfile

import cv2
import numpy as np


IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


LOW_NAMES = {"low", "dark", "low_light", "lowlight", "lq", "input"}


HIGH_NAMES = {"high", "normal", "bright", "gt", "ground_truth", "groundtruth", "hq", "target", "reference"}


def locate_dataset(path):
    """Cari dataset: pakai path jika ada, jika tidak cari 'archive.zip' / folder berawalan 'lol' di folder kerja."""
    if os.path.exists(path):
        found = path
    else:
        cands = [p for p in os.listdir(".") if p.lower() == "archive.zip" or p.lower().startswith("lol")]
        if not cands:
            raise FileNotFoundError(
                f"Dataset '{path}' tidak ditemukan.\n"
                f"Letakkan hasil unduhan Kaggle (archive.zip ATAU folder hasil ekstraknya) di folder proyek ini (sejajar dengan run.py):\n{os.getcwd()}\n"
                f"atau ubah CONFIG['DATASET_DIR'].")
        found = cands[0]
        print(f"ℹ️ '{path}' tidak ada → memakai '{found}' yang ditemukan di folder kerja.")
    if os.path.isfile(found) and found.lower().endswith(".zip"):
        out = os.path.splitext(found)[0] + "_extracted"
        if not os.path.isdir(out):
            print(f"Mengekstrak {found} ...")
            zipfile.ZipFile(found).extractall(out)
        found = out
    return found


def discover_splits(root):
    """Kembalikan {nama_split: (folder_low, folder_high atau None)}.
    Jika tidak ada folder bernama low/high sama sekali, seluruh gambar di folder dianggap gambar gelap."""
    splits = {}
    for dirpath, dirnames, _ in os.walk(root):
        low = [d for d in dirnames if d.lower() in LOW_NAMES]
        high = [d for d in dirnames if d.lower() in HIGH_NAMES]
        if low:
            name = os.path.relpath(dirpath, root).replace("\\", "/")
            splits[name if name != "." else "root"] = (os.path.join(dirpath, low[0]),
                                                      os.path.join(dirpath, high[0]) if high else None)
    if not splits:
        imgs = [f for f in os.listdir(root) if f.lower().endswith(IMG_EXT)]
        if imgs:
            splits["root"] = (root, None)
    return splits


def list_pairs(low_dir, high_dir):
    """Daftar (nama, path_low, path_high). path_high = None bila tidak ada folder high."""
    lows = sorted((f for f in os.listdir(low_dir) if f.lower().endswith(IMG_EXT)), key=lambda s: (len(s), s))
    if high_dir is None:
        return [(os.path.splitext(f)[0], os.path.join(low_dir, f), None) for f in lows]
    highs = sorted(f for f in os.listdir(high_dir) if f.lower().endswith(IMG_EXT))
    common = sorted(set(lows) & set(highs), key=lambda s: (len(s), s))
    if common:
        return [(os.path.splitext(f)[0], os.path.join(low_dir, f), os.path.join(high_dir, f)) for f in common]
    if len(lows) == len(highs) and lows:          # nama berbeda (mis. low0001 / normal0001) -> pasangkan berurutan
        print("⚠️ Nama file low/high berbeda → dipasangkan berdasarkan urutan.")
        return [(os.path.splitext(l)[0], os.path.join(low_dir, l), os.path.join(high_dir, h)) for l, h in zip(lows, highs)]
    return []


def read_img(path):
    """Baca gambar (aman untuk path non-ASCII di Windows)."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Gagal membaca gambar: {path}")
    return img


def load_dataset(cfg):
    root = locate_dataset(cfg["DATASET_DIR"])
    splits = discover_splits(root)
    if not splits:
        raise RuntimeError(f"Tidak menemukan folder 'low' atau gambar di '{root}'.")
    print("Split ditemukan:", {k: f"{len(list_pairs(*v))} gambar ({'low+high' if v[1] else 'low saja'})" for k, v in splits.items()})

    gt_splits = {k: v for k, v in splits.items() if v[1] is not None}
    if not gt_splits:                              # ===== MODE TANPA 'high' =====
        pairs = []
        for k, v in splits.items():
            for n, lp, hp in list_pairs(*v):               # awali nama dengan folder asal bila ada >1 folder (cegah nama kembar)
                pairs.append((f"{k.replace('/', '_')}_{n}" if len(splits) > 1 else n, lp, hp))
        pairs = pairs[:cfg["MAX_IMAGES_NO_GT"]]
        print(f"ℹ️ Folder 'high' tidak ada → MODE TANPA HIGH: {len(pairs)} gambar gelap diproses; "
              f"parameter optimal tidak dicari (memakai parameter default), evaluasi tanpa PSNR/SSIM.")
        return [], pairs, False

    def pick(key, words):
        names = list(gt_splits)
        if key != "auto":
            for n in names:
                if key.lower() in n.lower():
                    return n
            raise ValueError(f"Split '{key}' tidak ada. Pilihan: {names}")
        for w in words:
            for n in names:
                if w in n.lower():
                    return n
        return None

    tr_name = pick(cfg["TRAIN_SPLIT"], ["our485", "train"])
    te_name = pick(cfg["TEST_SPLIT"], ["eval15", "test", "eval", "val"])
    if tr_name and te_name and tr_name != te_name:
        train, test = list_pairs(*gt_splits[tr_name]), list_pairs(*gt_splits[te_name])
    else:                                          # cadangan: bagi satu split menjadi 80% train / 20% test
        first = next(iter(gt_splits))
        only = list_pairs(*gt_splits[first])
        cut = int(len(only) * 0.8)
        train, test = only[:cut], only[cut:]
        tr_name = te_name = first
        print("⚠️ Split train/test tidak terdeteksi → data dibagi 80/20.")
    print(f"Train: {tr_name} ({len(train)} pasang) | Test: {te_name} ({len(test)} pasang)")
    return train, test, True


def load_images(pairs):
    out = []
    for name, lp, hp in pairs:
        low = read_img(lp)
        high = None
        if hp is not None:
            high = read_img(hp)
            if low.shape != high.shape:
                low = cv2.resize(low, (high.shape[1], high.shape[0]), interpolation=cv2.INTER_AREA)
        out.append((name, low, high))
    return out


def write_img(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    cv2.imencode(ext, img)[1].tofile(path)


def prepare_data(cfg):
    """Muat dataset. Return (train, test, has_gt); tiap item = (nama, gambar_low, gambar_high atau None)."""
    train_pairs, test_pairs, has_gt = load_dataset(cfg)

    train = []
    if has_gt:
        rng = np.random.default_rng(cfg["SEED"])
        sel = rng.permutation(len(train_pairs))[:cfg["N_TRAIN"]]
        train = load_images([train_pairs[i] for i in sorted(sel)])
    test = load_images(test_pairs)

    m_low = np.mean([l.mean() for _, l, _ in test])
    if has_gt:
        m_high = np.mean([h.mean() for _, _, h in test])
        print(f"\nGambar dimuat -> train: {len(train)} | test: {len(test)}")
        print(f"Rata-rata kecerahan: LOW = {m_low:.1f}/255 | HIGH (target) = {m_high:.1f}/255")
    else:
        print(f"\nGambar dimuat -> diproses: {len(test)} | rata-rata kecerahan gelap: {m_low:.1f}/255")
    return train, test, has_gt
