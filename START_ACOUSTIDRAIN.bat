@echo off
setlocal
title AcoustiDrain AI — Sistem Deteksi Dini Sumbatan Gorong-Gorong
cd /d "%~dp0"

echo ============================================================
echo   AcoustiDrain AI - PKM Hydro-Acoustic Machine Learning
echo ============================================================

if not exist ".venv\Scripts\python.exe" (
    echo [Setup Pertama Kali] Menyiapkan Python virtual environment...
    where py >nul 2>&1
    if %errorlevel%==0 (
        py -3.12 -m venv .venv 2>nul
        if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if not exist ".venv\Scripts\python.exe" (
        echo [ERROR] Python 3 tidak ditemukan! Install Python 3.11+ dari https://www.python.org
        pause
        exit /b 1
    )
    echo [Setup Pertama Kali] Menginstal dependensi ML & Web (hanya sekali)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
    ".venv\Scripts\python.exe" -m pip install --prefer-binary -r requirements.txt
    if %errorlevel% neq 0 (
        echo [ERROR] Gagal menginstal dependensi. Pastikan koneksi internet aktif.
        pause
        exit /b 1
    )
)

echo Memulai server lokal di http://127.0.0.1:8088 ...
".venv\Scripts\python.exe" run_app.py --host 127.0.0.1 --port 8088
pause
