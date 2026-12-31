# Transkrip Rapat

Aplikasi Windows yang mengubah suara rapat (Zoom, Google Meet, Teams) menjadi teks di laptop sendiri, membedakan pembicara, dan membuat memo Word dari transkripnya.

## Memasang di laptop baru

**Pengguna biasa:** unduh ZIP dari [Releases](https://github.com/rasiharunart1/transkrip-rapat/releases/latest), ekstrak, lalu buka `Transkrip Rapat.exe`. Semua pustaka dan model suara sudah ada di dalamnya.

**Dari kode sumber:** clone atau unduh repo ini, lalu klik dua kali `Transkrip Rapat.bat`. Saat pertama kali dijalankan, `setup.ps1` memasang yang belum ada:

1. Python 3.13 dan Visual C++ Runtime, lewat `winget`. Windows bisa meminta izin administrator untuk Visual C++ Runtime.
2. Pustaka Python di folder `venv`, dengan versi yang dikunci di `constraints.txt`.
3. Model suara di folder `models` (sekitar 180 MB dengan model `base`).

Langkah ini butuh internet dan Windows 10/11 64-bit. Setelah itu aplikasi langsung terbuka, dan setup hanya berjalan lagi jika daftar pustaka berubah atau `venv` rusak.

Untuk mengunduh model lain di awal:

    powershell -ExecutionPolicy Bypass -File setup.ps1 -Model small

Model ringkasan untuk memo (1 sampai 2 GB) diunduh saat memo pertama dibuat.

## GPU

- **Transkripsi:** GPU NVIDIA bisa dipakai setelah pustaka CUDA (1,1 GB) diunduh dari tab Transkripsi. Pustakanya disimpan di `models\cuda` dan tidak ikut dikemas. Jika GPU gagal, transkripsi pindah ke CPU.
- **Memo:** memakai Vulkan (NVIDIA, AMD, atau Intel). GPU khusus diutamakan daripada GPU bawaan prosesor.

Versi cuDNN di `cuda_libs.py` harus sama dengan `cudnn64_9.dll` yang dibawa `ctranslate2`; ada tes yang memeriksanya.

## Pengembangan

    venv\Scripts\python -m pip install -r requirements-dev.txt -c constraints.txt
    venv\Scripts\python -m pytest

Membuat paket rilis: pasang `pyinstaller` di `venv`, lalu `powershell -ExecutionPolicy Bypass -File build.ps1`. Hasilnya `dist\Transkrip Rapat.zip`.

Saat menaikkan versi pustaka, perbarui `constraints.txt` lalu jalankan tes dan `python gui.py --selftest`.
