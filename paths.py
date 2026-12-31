"""Lokasi berkas aplikasi, baik dijalankan dari sumber maupun sebagai .exe (PyInstaller)."""
import sys
from pathlib import Path

import truststore

# Semua modul yang mengunduh memuat berkas ini. OpenSSL bawaan Python bisa memilih sertifikat
# perantara kedaluwarsa yang tersisa di Windows, sehingga unduhan dari GitHub ditolak.
# truststore menyerahkan verifikasi ke Windows; sertifikat tetap diperiksa.
truststore.inject_into_ssl()

FROZEN = getattr(sys, "frozen", False)
# .exe: folder tempat .exe berada (model dikirim di sampingnya); sumber: folder skrip ini
APP_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
# logo dan ikon ikut dibundel PyInstaller (folder _internal), bukan di samping .exe
ASSETS_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))
# .exe bisa saja diletakkan di folder yang tidak bisa ditulis (mis. Program Files),
# jadi transkrip disimpan di Documents pengguna.
DEFAULT_TRANSCRIPT_DIR = (Path.home() / "Documents" / "Transkrip Rapat") if FROZEN \
    else APP_DIR / "transkrip"
