# Rancangan: Memo Rapat dengan LLM Lokal

Tanggal: 2026-12-23

## Tujuan dan alasan

Aplikasi "Transkrip Rapat" sudah menulis transkrip berpembicara secara langsung. Setelah rapat, pengguna masih harus membaca transkrip yang panjang dan sering kotor (salah dengar Whisper, kalimat terpotong) untuk tahu apa hasil rapatnya. Fitur ini membuat **memo rapat dalam format Word** dari transkrip tersebut memakai LLM yang berjalan **di laptop pengguna sendiri**, sehingga janji aplikasi tetap terjaga: tidak perlu internet saat dipakai, dan isi rapat tidak dikirim ke mana pun.

Pengguna fitur ini adalah semua orang yang menerima ZIP aplikasi, bukan hanya pembuatnya. Laptop mereka beragam: GPU AMD, NVIDIA, Intel, atau tanpa GPU terpisah. RAM bisa hanya 6–8 GB.

## Hasil

1. **Transkrip berpembicara (.txt)** tetap seperti sekarang. Dibuat saat rapat berlangsung oleh pyannote segmentation-3.0 + CAM++ (`diarize.py`, `engine.py`). Nama pembicara yang diganti di panel kanan berlaku untuk file ini.
2. **Memo rapat (.docx)** dengan bagian:
   - Kepala memo: judul ("Memo Rapat", bisa diganti pengguna sebelum dibuat), tanggal, jam mulai–selesai (dari stempel waktu pertama/terakhir transkrip), daftar peserta (nama pembicara yang muncul).
   - **Ringkasan**: beberapa paragraf pendek atau butir tentang isi rapat.
   - **Keputusan**: daftar butir, masing-masing dengan stempel waktu kemunculannya di transkrip.
   - **Action item**: tabel `No | Tugas | PIC | Tenggat | Waktu`. PIC yang tidak jelas ditulis "Belum ditentukan". Tenggat yang tidak disebut ditulis "-".
   - Catatan kaki: "Memo ini dibuat otomatis oleh AI dari transkrip. Periksa sebelum dibagikan."

## Sasaran

- Memo dibuat sepenuhnya offline setelah model terunduh.
- Bisa jalan di GPU (Vulkan) atau CPU, dipilih pengguna, dengan pindah otomatis ke CPU kalau GPU gagal.
- Model tidak ikut ZIP. Diunduh saat pertama kali dipakai.
- Bisa membuat memo dari rapat yang baru selesai maupun dari file transkrip lama.

## Bukan sasaran

- Pemrosesan ulang pembicara setelah rapat (opsi B). Audio tetap tidak disimpan.
- Ringkasan langsung saat rapat berlangsung.
- Mengedit memo di dalam aplikasi. Pengguna mengedit di Word.
- Mengirim memo (email/WA) dari aplikasi.
- LLM daring/cloud.

## Anti-sasaran (gagal walau secara teknis jalan)

- Memo **mengarang** keputusan, tugas, atau PIC yang tidak ada di transkrip. Lebih baik kosong ("Tidak ada keputusan yang tercatat") daripada mengarang.
- Aplikasi crash atau transkrip yang belum tersimpan hilang karena LLM kehabisan memori.
- Laptop RAM 6–8 GB macet total saat memo dibuat.
- Pengguna harus memasang program lain (Ollama, Python, Vulkan SDK) sendiri.

## Batasan

- Laptop acuan: Ryzen 5 3550H 4 core, RAM ~6 GB terpakai, Radeon RX 560X 4 GB (Vulkan, tanpa CUDA/ROCm).
- Aplikasi PySide6, dikemas PyInstaller (`Transkrip Rapat.spec`, `build.ps1`). Jalan tanpa konsol (stdout/stderr = None).
- Model disimpan di `MODELS_DIR` (`paths.py`), mengikuti pola `ensure_model` / `ensure_pyannote` di `diarize.py`.
- Whisper disimpan di `Engine._model_cache` dan tetap di memori setelah berhenti. Cache ini harus dilepas sebelum LLM dimuat.
- Format baris transkrip: `[HH:MM:SS] Nama: teks` (`gui.py` `on_line`, `Transcript.plain_text`).
- Bahasa memo mengikuti bahasa transkrip yang dipilih di aplikasi. Bahasa Indonesia adalah kasus utama.

## Pendekatan yang dipertimbangkan

1. **`llama-server.exe` (llama.cpp, build Vulkan) sebagai proses terpisah.** Aplikasi menjalankannya, lalu mengirim permintaan HTTP ke `127.0.0.1`. **Dipilih.** Vulkan mencakup AMD/NVIDIA/Intel. CPU cukup memakai `--n-gpu-layers 0` pada biner yang sama. Crash atau kehabisan VRAM tidak menjatuhkan GUI. Pembatalan cukup dengan menghentikan proses.
2. **`llama-cpp-python` di dalam proses.** Ditolak: wheel Vulkan untuk Windows harus dikompilasi dengan Vulkan SDK dan sulit dikemas PyInstaller. Crash GPU menjatuhkan aplikasi. Pembatalan di tengah sulit.
3. **Ollama.** Ditolak: penerima harus memasangnya sendiri, dan dukungan GPU AMD lama (Polaris/RX 560X) terbatas.

## Keputusan yang sudah diambil pengguna

- Fitur untuk semua penerima ZIP. Model diunduh terpisah, tidak ada di ZIP.
- Transkrip berpembicara memakai hasil saat rapat (opsi A), tanpa menyimpan audio.
- Isi memo: ringkasan, keputusan, action item + PIC. Format Word.
- Runtime: `llama-server.exe`.

## Rancangan

### Alur pengguna

1. Setelah klik **Berhenti**, tombol **"Buat Memo"** di bilah atas menjadi aktif (non-aktif selama merekam dan saat transkrip kosong).
2. Menu/tombol **"Buka transkrip…"** memuat file .txt lama, lalu ditampilkan di panel transkrip, dan "Buat Memo" bisa dipakai untuknya.
3. Klik "Buat Memo" membuka dialog kecil: judul memo (default "Memo Rapat"), dan tombol Buat. Jika model atau `llama-server` belum ada, dialog menawarkan unduhan dengan ukuran total dan progres, serta bisa dibatalkan.
4. Saat berjalan, bilah status menampilkan tahap ("Memuat model ringkasan", "Membaca bagian 2 dari 5", "Menyusun memo"), dengan tombol **Batal**.
5. Selesai: .docx disimpan di folder transkrip dengan nama `memo_YYYYMMDD_HHMMSS.docx` (mengikuti nama transkripnya bila ada), lalu dibuka otomatis dengan aplikasi default (`os.startfile`). Status menampilkan path file.
6. Gagal: pesan jelas dalam bahasa Indonesia (mis. "Memori GPU tidak cukup, dicoba ulang di CPU", "RAM tidak cukup. Tutup aplikasi lain lalu coba lagi"). Transkrip tidak tersentuh.

### Pengaturan (panel kanan, bagian baru "Memo AI")

- **Model ringkasan**: "Otomatis" (default), "Standar, 3B (lebih akurat, ~2 GB)", "Ringan, 1.5B (lebih cepat, ~1 GB)". Otomatis = Standar bila memo akan berjalan di GPU, Ringan bila hanya CPU (diputuskan pengguna, 2026-12-23). Pemeriksaan RAM bebas tetap berlaku dan bisa menurunkan ke Ringan. Unduhan hanya mengambil model yang akan dipakai. Model lain diunduh saat pertama dipilih.
- Perkiraan waktu rapat 1 jam di laptop acuan (belum diukur): Standar di GPU ± 2–4 menit, Ringan di CPU ± 5–8 menit.
- **Prosesor ringkasan**: "Otomatis", "GPU (Vulkan)", "CPU". Otomatis = coba GPU, jatuh ke CPU bila tidak ada GPU Vulkan atau gagal memuat.
- Pengaturan "Prosesor" yang ada (CPU / GPU NVIDIA CUDA) tetap khusus Whisper. Labelnya diperjelas menjadi "Prosesor transkrip".
- Disimpan di `QSettings` seperti pengaturan lain.

### Komponen

- **`llm.py`** (baru)
  - `ensure_llm(model_key, on_progress)`: unduh `llama-server` build Vulkan Windows x64 (versi rilis llama.cpp dipatok) dan file GGUF ke `MODELS_DIR/llm/`. Unduh ke `.part` lalu ganti nama. Verifikasi ukuran/hash. Bisa dibatalkan.
  - `LlamaServer`: jalankan proses dengan `CREATE_NO_WINDOW`, port bebas di `127.0.0.1`, `--ctx-size 8192`, `--n-gpu-layers` (-1 untuk GPU, 0 untuk CPU), jumlah thread = core fisik. Tunggu `/health` siap. `stop()` menghentikan proses. Proses juga dihentikan saat aplikasi ditutup.
  - Klien HTTP sederhana (`urllib`, tanpa dependensi baru) ke `/v1/chat/completions` dengan `response_format` JSON schema supaya keluaran terstruktur dan bisa diparse.
- **`memo.py`** (baru)
  - `parse_transcript(text)` → daftar `(stamp, speaker, text)`.
  - `chunk(lines, max_tokens)`: potong per batas baris, tidak memotong di tengah ucapan. Ukuran ditaksir dari jumlah karakter.
  - Tahap 1 (per bagian): ekstrak `{poin, keputusan[{teks, waktu}], action_items[{tugas, pic, tenggat, waktu}]}`. Prompt menekankan: hanya yang tersurat di transkrip, PIC harus nama yang ada di transkrip atau kosong, perbaiki salah ketik yang jelas tetapi jangan menebak isi.
  - Tahap 2 (gabung): satukan hasil semua bagian menjadi ringkasan akhir dan hapus duplikat keputusan/tugas. Untuk transkrip yang muat dalam satu bagian, cukup satu tahap.
  - `build_docx(memo, meta, path)` memakai `python-docx`.
- **`gui.py`**: tombol "Buat Memo" dan "Buka transkrip…", bagian pengaturan "Memo AI", worker di `QThread` dengan sinyal progres/selesai/gagal (pola `Bridge` yang ada), serta pelepasan `Engine._model_cache` sebelum LLM dimuat.
- **Pengemasan**: tambah `python-docx` ke `requirements.txt` dan `collect_all("docx")` di `.spec`. `llama-server` dan GGUF **tidak** masuk ZIP.
- **`--selftest`**: bila `llama-server` dan model sudah ada, jalankan memo dari transkrip contoh pendek dan catat hasil/kecepatan di `selftest.log`. Bila belum ada, catat "model ringkasan belum diunduh" (bukan kegagalan).
- **`CARA PAKAI.txt`**: bagian "Membuat memo rapat" (unduhan sekali ~2 GB, perkiraan waktu, tip memilih CPU/GPU).

### Keputusan tambahan (keputusan Claude, bisa dikoreksi)

- **RAM laptop acuan**: Windows melaporkan total 5,9 GB yang bisa dipakai (diukur 2026-12-23), bukan 8 GB dengan 6 GB terpakai. Dengan Windows dan aplikasi lain berjalan, sisa RAM bebas biasanya sekitar 2–3 GB.
- **Pemeriksaan memori sebelum memuat**: sebelum menjalankan `llama-server`, cek RAM bebas (dan VRAM untuk mode GPU bila bisa dibaca). Bila tidak cukup untuk model terpilih + konteks 8k, tawarkan pindah ke model Ringan atau tutup aplikasi lain. Jangan memuat lalu membuat laptop macet.
- **Mulai saat memo diproses**: tombol Mulai tetap aktif. Bila ditekan, muncul konfirmasi "Batalkan pembuatan memo dan mulai merekam?". Ya = hentikan `llama-server`, lalu mulai rekam. Transkrip rapat sebelumnya tetap ada di file, dan memonya bisa dibuat nanti lewat "Buka transkrip…".
- **Menutup aplikasi saat memo diproses**: konfirmasi, lalu hentikan `llama-server` sebelum keluar.
- **Buka transkrip… saat ada transkrip di layar**: bila transkrip saat ini belum tersimpan (simpan otomatis mati), minta konfirmasi dulu. Nama pembicara dari file yang dimuat dibaca ke panel kanan dan bisa diganti. Penggantian berlaku untuk memo dan ditulis kembali ke file .txt itu, sama seperti perilaku saat rekaman.
- **Tanggal memo untuk file lama**: dari nama file `transkrip_YYYYMMDD_...`, atau waktu ubah file bila nama tidak sesuai pola. Jam mulai–selesai dari stempel waktu baris (jam dinding, `engine.py`).

### Penanganan memori dan kegagalan

- Sebelum memuat LLM: lepas Whisper dari cache. Model Whisper dimuat ulang otomatis saat Mulai berikutnya.
- GPU gagal (proses keluar saat memuat, atau error alokasi Vulkan) dan mode "Otomatis": ulang dengan `--n-gpu-layers 0`, beri tahu pengguna.
- Proses mati di tengah ringkasan: tampilkan pesan, jangan tulis .docx setengah jadi.
- Batal: hentikan proses, hapus file sementara.
- Server LLM dihentikan setelah memo selesai, supaya RAM kembali untuk rapat berikutnya.

### Pengujian

- Unit test (`tests/`, pytest): `parse_transcript`, `chunk`, penggabungan hasil tahap 1 (dedup, PIC kosong → "Belum ditentukan"), `build_docx` (file terbentuk, bagian dan tabel ada).
- Klien LLM diuji dengan server palsu yang mengembalikan JSON tetap, tanpa model sungguhan.
- Uji manual di laptop acuan: transkrip ~1 jam, GPU dan CPU. Catat waktu.

## Diserahkan ke pembuat

- Model GGUF dan sumber unduhan persis (default saya: Qwen2.5-3B-Instruct dan Qwen2.5-1.5B-Instruct, kuantisasi Q4_K_M, dari Hugging Face). Ganti bila ada model 1.5–4B lebih baru yang bahasa Indonesianya lebih baik dan masih muat di VRAM 4 GB dengan konteks 8k.
- Versi rilis llama.cpp yang dipatok.
- Ukuran bagian (token) dan isi prompt, disetel lewat uji dengan transkrip nyata.
- Tata letak dan gaya .docx (font, tabel), asalkan bagian di atas ada.
- Cara mendeteksi GPU Vulkan untuk mode "Otomatis" (mis. `llama-server --list-devices`).
