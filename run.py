#!/usr/bin/env python3
"""
Titik masuk program.  Jalankan dari folder ini:

  python run.py                                  # proses dataset LOL (archive.zip atau folder lol_dataset di folder ini)
  python run.py dataset --no-optimize            # lebih cepat: lewati pencarian parameter
  python run.py dataset --dir archive.zip --out hasil_lol
  python run.py image foto_gelap.jpg             # foto gelap milik sendiri (file atau folder)
  python run.py image folder_foto --out hasil_saya

UNTUK ANTARMUKA WEB (unggah & unduh lewat browser):  python app.py

Kebutuhan:  pip install -r requirements.txt
"""
from nvision.cli import main

if __name__ == "__main__":
    main()
