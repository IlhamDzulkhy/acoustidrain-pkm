#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "  AcoustiDrain AI - PKM Hydro-Acoustic Machine Learning"
echo "============================================================"

if [ ! -f ".venv/bin/python" ]; then
  echo "[Setup Pertama Kali] Membuat virtual environment..."
  python3 -m venv .venv
  echo "[Setup Pertama Kali] Menginstal dependensi..."
  .venv/bin/python -m pip install --upgrade pip >/dev/null 2>&1 || true
  .venv/bin/python -m pip install -r requirements.txt
fi

echo "Memulai server lokal di http://127.0.0.1:8088 ..."
.venv/bin/python run_app.py --host 127.0.0.1 --port 8088
