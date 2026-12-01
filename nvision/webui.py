"""
UI WEB LOKAL: unggah foto / banyak foto / folder / ZIP -> hasil langsung tampil -> unduh.

Berjalan di komputer sendiri (alamat http://127.0.0.1:8000). Foto TIDAK dikirim ke internet.
Jalankan:  python app.py
"""
import io
import os
import re
import json
import time
import uuid
import socket
import shutil
import logging
import zipfile
import tempfile
import threading
import webbrowser

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_file, send_from_directory, abort

from .config import CONFIG, P
from .pipeline import enhance
from .report import label

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MAX_FILES = 300                      # maksimum gambar per proses
MAX_UPLOAD_MB = 500                  # maksimum total unggahan
MAX_ENTRY_MB = 80                    # maksimum ukuran satu gambar di dalam ZIP
DEFAULT_MAX_SIDE = 1600              # gambar lebih besar diperkecil agar cepat (0 = ukuran asli)
JOB_TTL = 2 * 3600                   # hasil dihapus otomatis setelah 2 jam

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
WORK_DIR = os.path.join(tempfile.gettempdir(), "nvision_web")

JOBS = {}
JOBS_LOCK = threading.Lock()
PROCESS_LOCK = threading.Lock()      # proses satu pekerjaan pada satu waktu (hemat CPU)


# =====================================================================================
#  PARAMETER
# =====================================================================================
def default_params():
    """Parameter bawaan; memakai hasil optimasi dataset (best_params.json) bila ada."""
    params, source = P(), "default"
    path = os.path.join(CONFIG["OUTPUT_DIR"], "best_params.json")
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                params = dict(params, **json.load(f))
            source = "optimal"
        except (OSError, ValueError):
            pass
    return params, source


def _num(value, lo, hi, fallback):
    try:
        return float(min(max(float(value), lo), hi))
    except (TypeError, ValueError):
        return fallback


def merge_params(overrides):
    """Gabungkan pengaturan dari UI ke parameter bawaan (dengan batas aman)."""
    base, _ = default_params()
    p = dict(base)
    ov = overrides or {}
    p["TARGET_MEAN"] = _num(ov.get("TARGET_MEAN"), 30, 220, base["TARGET_MEAN"])
    p["PRE_K"] = _num(ov.get("PRE_K"), 0, 6, base["PRE_K"])
    p["CLAHE_CLIP"] = _num(ov.get("CLAHE_CLIP"), 0.5, 20, base["CLAHE_CLIP"])
    p["CLAHE_TILE"] = int(_num(ov.get("CLAHE_TILE"), 2, 64, base["CLAHE_TILE"]))
    max_side = int(_num(ov.get("MAX_SIDE"), 0, 8000, DEFAULT_MAX_SIDE))
    return p, max_side


# =====================================================================================
#  PEMBACAAN UNGGAHAN
# =====================================================================================
def collect_inputs(file_storages):
    """Kembalikan daftar (nama_tampilan, bytes atau None, pesan_error atau None)."""
    items = []
    for fs in file_storages:
        name = (fs.filename or "").replace("\\", "/").strip("/")
        if not name:
            continue
        ext = os.path.splitext(name)[1].lower()
        data = fs.read()
        if ext == ".zip":
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        entry = info.filename.replace("\\", "/")
                        parts = [p for p in entry.split("/") if p]
                        if not parts or any(p.startswith(".") or p == "__MACOSX" for p in parts):
                            continue
                        if os.path.splitext(parts[-1])[1].lower() not in IMG_EXT:
                            continue
                        shown = "/".join(parts)
                        if info.file_size > MAX_ENTRY_MB * 1024 * 1024:
                            items.append((shown, None, f"Gambar terlalu besar (> {MAX_ENTRY_MB} MB)"))
                        else:
                            items.append((shown, zf.read(info), None))
                        if len(items) >= MAX_FILES:
                            break
            except zipfile.BadZipFile:
                items.append((name, None, "File ZIP rusak atau tidak valid"))
        elif ext in IMG_EXT:
            items.append((name, data, None))
        else:
            items.append((name, None, "Format tidak didukung (gunakan PNG/JPG/BMP/TIFF/WEBP atau ZIP)"))
        if len(items) >= MAX_FILES:
            break
    return items[:MAX_FILES]


def safe_stem(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    stem = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_")
    return (stem or "gambar")[:50]


def fit_side(img, max_side):
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return img


def write_png(path, img):
    cv2.imencode(".png", img)[1].tofile(path)


def write_preview(path, img, side=900):
    cv2.imencode(".jpg", fit_side(img, side), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(path)


def gray_mean(img):
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())


# =====================================================================================
#  PEKERJAAN (JOB)
# =====================================================================================
def cleanup_old_jobs():
    now = time.time()
    with JOBS_LOCK:
        for jid in [j for j, v in JOBS.items() if now - v["created"] > JOB_TTL]:
            shutil.rmtree(JOBS[jid]["dir"], ignore_errors=True)
            del JOBS[jid]
    if os.path.isdir(WORK_DIR):                      # sisa folder dari proses sebelumnya
        for d in os.listdir(WORK_DIR):
            full = os.path.join(WORK_DIR, d)
            if d not in JOBS and os.path.isdir(full) and now - os.path.getmtime(full) > JOB_TTL:
                shutil.rmtree(full, ignore_errors=True)


def run_job(job_id, items, params, max_side):
    job = JOBS[job_id]
    with PROCESS_LOCK:
        for i, (name, data, err) in enumerate(items, 1):
            rec = {"id": i, "name": name}
            try:
                if err:
                    raise ValueError(err)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("Gambar tidak bisa dibaca (file rusak?)")
                img = fit_side(img, max_side)
                out = enhance(img, params)

                base = f"{i:03d}_{safe_stem(name)}"
                write_png(os.path.join(job["dir"], f"{base}_hasil.png"), out)
                write_png(os.path.join(job["dir"], f"{base}_banding.png"),
                          np.hstack([label(img, "Asli"), label(out, "Hasil")]))
                write_preview(os.path.join(job["dir"], f"{base}_asli.jpg"), img)
                write_preview(os.path.join(job["dir"], f"{base}_hasil.jpg"), out)
                rec.update({
                    "base": base, "w": int(img.shape[1]), "h": int(img.shape[0]),
                    "bright_in": round(gray_mean(img), 1), "bright_out": round(gray_mean(out), 1),
                })
            except Exception as e:                  # satu gambar gagal tidak menghentikan yang lain
                rec["error"] = str(e)
            with JOBS_LOCK:
                job["items"].append(rec)
                job["done"] = i
        with JOBS_LOCK:
            job["finished"] = True


# =====================================================================================
#  APLIKASI FLASK
# =====================================================================================
def create_app():
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    os.makedirs(WORK_DIR, exist_ok=True)

    @app.after_request
    def no_cache(resp):
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f"Ukuran unggahan terlalu besar (maksimum {MAX_UPLOAD_MB} MB)."), 413

    @app.route("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.route("/api/defaults")
    def defaults():
        p, source = default_params()
        return jsonify(TARGET_MEAN=p["TARGET_MEAN"], PRE_K=p["PRE_K"], CLAHE_CLIP=p["CLAHE_CLIP"],
                       CLAHE_TILE=p["CLAHE_TILE"], MAX_SIDE=DEFAULT_MAX_SIDE, source=source,
                       limits=dict(files=MAX_FILES, upload_mb=MAX_UPLOAD_MB))

    @app.route("/api/process", methods=["POST"])
    def process():
        files = request.files.getlist("files")
        if not files:
            return jsonify(error="Tidak ada file yang diunggah."), 400
        try:
            overrides = json.loads(request.form.get("params", "{}"))
        except ValueError:
            overrides = {}
        items = collect_inputs(files)
        if not items:
            return jsonify(error="Tidak ada gambar yang ditemukan. Pilih file PNG/JPG, atau ZIP berisi gambar."), 400

        params, max_side = merge_params(overrides)
        cleanup_old_jobs()
        job_id = uuid.uuid4().hex[:16]
        job_dir = os.path.join(WORK_DIR, job_id)
        os.makedirs(job_dir, exist_ok=True)
        with JOBS_LOCK:
            JOBS[job_id] = {"dir": job_dir, "created": time.time(), "total": len(items),
                            "done": 0, "finished": False, "items": []}
        threading.Thread(target=run_job, args=(job_id, items, params, max_side), daemon=True).start()
        return jsonify(job=job_id, total=len(items))

    def get_job(job_id):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            abort(404)
        return job

    @app.route("/api/status/<job_id>")
    def status(job_id):
        job = get_job(job_id)
        with JOBS_LOCK:
            return jsonify(total=job["total"], done=job["done"], finished=job["finished"], items=list(job["items"]))

    @app.route("/files/<job_id>/<name>")
    def files(job_id, name):
        job = get_job(job_id)
        if name != os.path.basename(name) or not re.fullmatch(r"[\w\-]+\.(png|jpg)", name, flags=re.UNICODE):
            abort(404)
        return send_from_directory(job["dir"], name, as_attachment=request.args.get("download") == "1")

    @app.route("/api/zip/<job_id>")
    def zip_all(job_id):
        job = get_job(job_id)
        with JOBS_LOCK:
            bases = [it["base"] for it in job["items"] if "base" in it]
        if not bases:
            abort(404)
        path = os.path.join(job["dir"], "hasil_night_vision.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:        # PNG sudah terkompresi
            for b in bases:
                for suffix, folder in (("_hasil.png", "hasil"), ("_banding.png", "perbandingan")):
                    fp = os.path.join(job["dir"], b + suffix)
                    if os.path.isfile(fp):
                        zf.write(fp, f"{folder}/{b}{suffix}")
        return send_file(path, as_attachment=True, download_name="hasil_night_vision.zip")

    return app


# =====================================================================================
#  MENJALANKAN SERVER
# =====================================================================================
def _port_free(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) != 0


def serve(host="127.0.0.1", port=8000, open_browser=True):
    for p in range(port, port + 20):
        if _port_free(host, p):
            port = p
            break
    else:
        raise RuntimeError(f"Port {port}-{port + 19} semua terpakai. Tutup aplikasi lain atau pakai --port.")

    url = f"http://{host}:{port}"
    logging.getLogger("werkzeug").setLevel(logging.ERROR)       # sembunyikan log permintaan & peringatan server
    try:                                                       # sembunyikan banner bawaan Flask
        import flask.cli
        flask.cli.show_server_banner = lambda *a, **k: None
    except Exception:
        pass
    print("=" * 60)
    print(" Digital Night Vision - antarmuka web")
    print(f" Buka di browser:  {url}")
    print(" (foto diproses di komputer ini, tidak dikirim ke internet)")
    print(" Tekan Ctrl+C untuk berhenti.")
    print("=" * 60)
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    create_app().run(host=host, port=port, threaded=True, debug=False)
