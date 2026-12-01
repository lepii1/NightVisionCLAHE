#!/usr/bin/env python3

import argparse

from nvision.webui import serve


def main():
    ap = argparse.ArgumentParser(description="Digital Night Vision - antarmuka web lokal")
    ap.add_argument("--port", type=int, default=8000, help="nomor port (default 8000)")
    ap.add_argument("--host", default="127.0.0.1", help="alamat (default 127.0.0.1 = hanya komputer ini)")
    ap.add_argument("--no-browser", action="store_true", help="jangan buka browser otomatis")
    args = ap.parse_args()
    serve(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
