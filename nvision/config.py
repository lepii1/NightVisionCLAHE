"""
KONFIGURASI -- semua pengaturan program ada di sini.
Ubah nilai di CONFIG, simpan, lalu jalankan ulang run.py.
"""

CONFIG = {
    # --- Dataset ---
    "DATASET_DIR": "lol_dataset",    # folder hasil ekstrak ATAU file .zip dari Kaggle (mis. "archive.zip")
    "TRAIN_SPLIT": "auto",           # "auto" = our485 / train
    "TEST_SPLIT":  "auto",           # "auto" = eval15 / test
    "N_TRAIN": 30,                   # jumlah gambar train yang dipakai untuk mencari parameter optimal
    "SEED": 42,
    "MAX_IMAGES_NO_GT": 100,         # batas jumlah gambar yang diproses bila TIDAK ada folder "high"
    "OUTPUT_DIR": "hasil_lol",

    # --- Optimasi (dua tahap: struktur dulu, lalu angka-angka) ---
    "OPT_METRIC": "SSIM",            # SSIM | PSNR | SCORE (= SSIM + PSNR/100)
    "GRID_STRUKTUR": {               # tahap 1: pilihan komponen pipeline
        "PRE_K":          [0, 0.5, 1.0, 1.5],                  # reduksi noise pada gambar gelap (0 = mati); DIBATASI agar detail tidak terkikis
        "DENOISE_METHOD": ["none", "bilateral"],               # reduksi noise lanjutan (setelah diterangkan)
        "GAIN_MODE":      ["global"],                          # "local" = penerangan adaptif lokal (di uji nyata kurang baik; tambahkan bila mau mencoba)
    },
    "GRID_NUMERIK": {                # tahap 2: nilai parameter (CLAHE_CLIP minimal 1.5 agar CLAHE tetap aktif)
        "TARGET_MEAN": [110, 120, 130, 140],
        "CLAHE_CLIP":  [1.5, 2.0, 2.5, 3.0],
        "CLAHE_TILE":  [4, 8, 16],
    },

    # --- Parameter DEFAULT pipeline (sebelum dioptimasi) ---
    "PARAMS": {
        "USE_DENOISE": True, "PRE_K": 1.0, "PRE_CHROMA": 3.0,   # reduksi noise lembut: detail terjaga
        "DENOISE_METHOD": "none", "DENOISE_STRENGTH": 1.0,
        "USE_GAIN": True, "GAIN_MODE": "global", "ILLUM_GAMMA": 0.5,
        "TARGET_MEAN": 125, "MAX_GAIN": 12.0, "GAIN_LOW_PCT": 1.0, "GAIN_HIGH_PCT": 99.7,
        "USE_CLAHE": True, "CLAHE_CLIP": 2.0, "CLAHE_TILE": 8,
    },
}


def P(**kw):
    """Salinan parameter default pipeline dengan sebagian nilai diganti."""
    return dict(CONFIG["PARAMS"], **kw)
