# Memo Rapat dengan LLM Lokal — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tombol "Buat Memo" yang mengubah transkrip berpembicara menjadi memo Word (ringkasan, keputusan, action item + PIC) memakai `llama-server.exe` (llama.cpp Vulkan) yang berjalan lokal di GPU atau CPU.

**Architecture:** Tiga modul baru tanpa Qt yang bisa diuji sendiri: `memo.py` (parse transkrip, potong, gabung, pipeline LLM), `memo_docx.py` (tulis .docx), `llm.py` (katalog & unduh model, deteksi GPU/RAM, proses `llama-server`, klien HTTP). `memo_job.py` merangkai semuanya dalam satu thread latar dengan pembatalan dan fallback GPU→CPU. `gui.py` hanya menambah tombol, pengaturan, dialog, dan sinyal.

**Tech Stack:** Python 3.13 (venv), PySide6, python-docx, urllib (tanpa requests), subprocess, pytest. llama.cpp `llama-server` build `win-vulkan-x64`. Model GGUF Qwen2.5-Instruct Q4_K_M.

**Spec:** `docs/superpowers/specs/2026-12-23-memo-rapat-design.md`

## Global Constraints

- Semua teks untuk pengguna dalam bahasa Indonesia (kecuali heading memo saat bahasa transkrip bukan `id`, lihat Task 3).
- Offline setelah unduhan. Satu-satunya koneksi jaringan: unduhan model dan biner, serta HTTP ke `127.0.0.1`.
- Audio tidak disimpan. Tidak ada perubahan pada `engine.py`/`diarize.py` selain yang disebut.
- Model dan biner **tidak** masuk ZIP. Disimpan di `MODELS_DIR / "llm"` (`paths.py`).
- Format baris transkrip: `[HH:MM:SS] Nama: teks`.
- Memo tidak boleh mengarang: bagian kosong ditulis "Tidak ada keputusan yang tercatat." / "Tidak ada action item yang tercatat."; PIC tak jelas → "Belum ditentukan"; tenggat tak disebut → "-".
- Catatan kaki memo persis: "Memo ini dibuat otomatis oleh AI dari transkrip. Periksa sebelum dibagikan."
- Konteks LLM: `--ctx-size 8192`. GPU: `--n-gpu-layers -1`; CPU: `--n-gpu-layers 0`.
- Model "Otomatis" = Standar (3B) bila jalan di GPU, Ringan (1.5B) bila CPU.
- Tidak ada dependensi runtime baru selain `python-docx`. `pytest` hanya untuk pengembangan.
- Proses `llama-server` dijalankan dengan `CREATE_NO_WINDOW` dan selalu dihentikan setelah memo selesai, dibatalkan, gagal, atau aplikasi ditutup.
- Perintah tes: `venv/Scripts/python.exe -m pytest` dari root proyek.

## Review Focus

1. **Transkrip kosong atau sangat pendek** (mis. 1 baris "Halo") → tidak memanggil LLM, pesan "Transkrip terlalu pendek untuk dibuat memo." (tes di Task 5).
2. **LLM mengembalikan JSON rusak/terpotong** → coba ulang sekali, lalu gagal dengan pesan jelas tanpa menulis .docx (tes di Task 5).
3. **`llama-server` tidak pernah siap** (diblokir antivirus, port bentrok, crash saat memuat) → berhenti dalam batas waktu dengan pesan, bukan menggantung selamanya; di mode Otomatis+GPU, coba ulang di CPU (tes di Task 6 dan Task 7).
4. **Unduhan terputus di tengah** → file `.part` dihapus, file final tidak ada, pesan "Unduhan gagal", unduhan berikutnya mulai dari awal (tes di Task 4).
5. **File transkrip lama yang sudah diedit tangan** (baris tanpa stempel, nama mengandung titik dua, baris kosong, BOM UTF-8) → baris tanpa stempel digabung ke baris sebelumnya, tidak crash (tes di Task 2).

---

### Task 0: Repo git dan perangkat uji

Folder proyek belum repo git. Langkah commit di tugas-tugas berikut butuh repo.

**Files:**
- Create: `.gitignore`, `requirements-dev.txt`, `tests/__init__.py` (kosong), `pytest.ini`
- Modify: `requirements.txt`

- [ ] **Step 1:** `git init` di root proyek.
- [ ] **Step 2:** `.gitignore` berisi: `venv/`, `models/`, `dist/`, `build/`, `transkrip/`, `__pycache__/`, `*.part`, `selftest.log`.
- [ ] **Step 3:** Tambah `python-docx` ke `requirements.txt`. `requirements-dev.txt`: `-r requirements.txt` dan `pytest`. `pytest.ini`: `[pytest]` `testpaths = tests`.
- [ ] **Step 4:** `venv/Scripts/python.exe -m pip install -r requirements-dev.txt`. Expected: sukses, `venv/Scripts/python.exe -m pytest` → "no tests ran".
- [ ] **Step 5:** Commit semua file sumber yang ada + file baru: `git add -A && git commit -m "init repo, add test tooling"`. Periksa `git status` bahwa `venv/` dan `models/` tidak ikut.

---

### Task 1: Struktur data memo dan parsing transkrip

**Files:**
- Create: `memo.py`
- Test: `tests/test_memo_parse.py`

**Interfaces:**
- Produces (dipakai Task 3, 5, 7, 8):
  ```python
  @dataclass
  class Line: stamp: str; speaker: str; text: str
  @dataclass
  class Meta: title: str; date: datetime.date; start: str; end: str; participants: list[str]; lang: str = "id"
  @dataclass
  class Decision: text: str; stamp: str          # stamp "HH:MM:SS" atau "-"
  @dataclass
  class ActionItem: task: str; pic: str; due: str; stamp: str
  @dataclass
  class Memo: meta: Meta; summary: list[str]; decisions: list[Decision]; actions: list[ActionItem]
  def parse_transcript(text: str) -> list[Line]
  def make_meta(lines: list[Line], title: str, date: datetime.date, lang: str) -> Meta
  def date_from_path(path: Path) -> datetime.date
  ```

- [ ] **Step 1: Tes gagal** di `tests/test_memo_parse.py`:
  - `test_parse_basic`: `"[08:21:06] Peserta: halo semua\n[08:21:23] Pembicara 2: oke"` → `[Line("08:21:06","Peserta","halo semua"), Line("08:21:23","Pembicara 2","oke")]`.
  - `test_parse_speaker_with_colon_in_text`: `"[09:00:00] Budi: jam 10:30 kita mulai"` → speaker `"Budi"`, text `"jam 10:30 kita mulai"` (pisah pada `": "` pertama setelah stempel).
  - `test_parse_continuation_and_blank`: `"\ufeff[09:00:00] Budi: satu\nlanjutan dua\n\n[09:00:05] Ani: tiga"` → 2 baris; baris pertama text `"satu lanjutan dua"`.
  - `test_parse_garbage_before_first_stamp_dropped`: teks bebas sebelum stempel pertama diabaikan.
  - `test_make_meta`: start = stempel pertama, end = stempel terakhir, participants = nama unik urut kemunculan pertama.
  - `test_date_from_path`: `Path("transkrip_20261222_082045.txt")` → `date(2026,12,22)`; nama tak sesuai pola → tanggal mtime file (buat file di `tmp_path`).
- [ ] **Step 2:** `venv/Scripts/python.exe -m pytest tests/test_memo_parse.py -v` → FAIL (ImportError).
- [ ] **Step 3:** Implementasi di `memo.py`. Regex baris: `^\[(\d{2}:\d{2}:\d{2})\]\s+(.+?):\s(.*)$`. Strip BOM.
- [ ] **Step 4:** Tes → PASS.
- [ ] **Step 5:** `git add memo.py tests/test_memo_parse.py && git commit -m "memo: transcript parsing and data types"`

---

### Task 2: Pemotongan dan penggabungan hasil

**Files:**
- Modify: `memo.py`
- Test: `tests/test_memo_merge.py`

**Interfaces:**
- Consumes: `Line`, `Decision`, `ActionItem` (Task 1).
- Produces:
  ```python
  CHUNK_CHARS = 15000          # ~5000 token pada 3 karakter/token, menyisakan ruang prompt+jawaban di ctx 8192
  def format_lines(lines: list[Line]) -> str                         # "[stamp] speaker: text" per baris
  def chunk_lines(lines: list[Line], max_chars: int = CHUNK_CHARS) -> list[list[Line]]
  @dataclass
  class ChunkResult: points: list[str]; decisions: list[Decision]; actions: list[ActionItem]
  def clean_chunk(raw: dict, chunk: list[Line], participants: list[str]) -> ChunkResult
  def merge_results(results: list[ChunkResult]) -> tuple[list[str], list[Decision], list[ActionItem]]
  ```

- [ ] **Step 1: Tes gagal:**
  - `test_chunk_respects_limit`: 100 baris @ ~300 karakter, `max_chars=3000` → tiap chunk `len(format_lines(c)) <= 3000`, gabungan semua chunk == input (urutan sama).
  - `test_chunk_single_huge_line`: satu baris 5000 karakter, `max_chars=3000` → satu chunk berisi baris itu (tidak dipotong di tengah ucapan).
  - `test_clean_pic_must_appear`: raw action `{"tugas":"Kirim laporan","pic":"Pak Joko","tenggat":"","waktu":"09:00:00"}`, Joko tidak ada di teks chunk maupun participants → `pic == "Belum ditentukan"`, `due == "-"`. Bila "Joko" muncul di teks chunk (case-insensitive) → `pic == "Pak Joko"`.
  - `test_clean_stamp_must_exist`: `waktu` yang bukan stempel salah satu baris chunk → `"-"`.
  - `test_clean_tolerates_missing_keys`: `{}` → `ChunkResult([], [], [])`; item tanpa `teks`/`tugas` dibuang.
  - `test_merge_dedupes`: dua chunk dengan keputusan `"Rapat berikutnya hari Senin."` dan `"rapat berikutnya hari senin"` → satu keputusan (normalisasi: lowercase, buang tanda baca & spasi ganda), stempel dari kemunculan pertama. Sama untuk action item (kunci: tugas + pic).
- [ ] **Step 2:** Tes → FAIL.
- [ ] **Step 3:** Implementasi. Kunci JSON dari LLM: `poin`, `keputusan[{teks, waktu}]`, `action_items[{tugas, pic, tenggat, waktu}]` (sama dengan skema di Task 5).
- [ ] **Step 4:** Tes → PASS.
- [ ] **Step 5:** Commit `"memo: chunking, cleaning and merging"`.

---

### Task 3: Dokumen Word

**Files:**
- Create: `memo_docx.py`
- Test: `tests/test_memo_docx.py`

**Interfaces:**
- Consumes: `Memo`, `Meta` (Task 1).
- Produces: `def build_docx(memo: Memo, path: Path) -> None`

Isi dokumen (heading `id` / selain `id`):
- Judul `meta.title` (Heading 0).
- Baris info: "Tanggal: 22 Desember 2026" (nama bulan Indonesia, jangan bergantung locale OS) / "Date: 22 December 2026"; "Waktu: 08:21–09:30"; "Peserta: A, B, C".
- "Ringkasan"/"Summary": tiap item `summary` satu paragraf berbutir.
- "Keputusan"/"Decisions": butir `"{text} ({stamp})"`, stamp `-` tidak ditulis. Kosong → "Tidak ada keputusan yang tercatat." / "No decisions recorded."
- "Action Item": tabel header `No | Tugas | PIC | Tenggat | Waktu` (/ `No | Task | Owner | Due | Time`), gaya `Table Grid`. Kosong → "Tidak ada action item yang tercatat." / "No action items recorded."
- Catatan kaki (paragraf terakhir, kecil, miring): teks persis dari Global Constraints / "This memo was generated automatically by AI from the transcript. Review before sharing."

- [ ] **Step 1: Tes gagal:** `test_docx_sections` (memo lengkap → buka ulang dengan `docx.Document`, semua heading ada, tabel punya 1+N baris, isi sel PIC benar, paragraf terakhir == teks catatan kaki); `test_docx_empty_sections` (decisions & actions kosong → teks "Tidak ada …" ada, tidak ada tabel); `test_docx_indonesian_month` (`date(2026,12,22)` → "22 Desember 2026"); `test_docx_english_headings` (`lang="en"` → "Summary", "Decisions").
- [ ] **Step 2:** Tes → FAIL.
- [ ] **Step 3:** Implementasi dengan `python-docx`. Tulis ke `path.with_suffix(".docx.part")` lalu `replace` ke `path`.
- [ ] **Step 4:** Tes → PASS.
- [ ] **Step 5:** Commit `"memo: Word document output"`.

---

### Task 4: Katalog model dan unduhan

**Files:**
- Create: `llm.py`
- Test: `tests/test_llm_download.py`

**Interfaces:**
- Produces:
  ```python
  LLM_DIR = MODELS_DIR / "llm"
  @dataclass(frozen=True)
  class ModelSpec: key: str; label: str; url: str; filename: str; size_mb: int; sha256: str; ram_mb: int
  MODELS: dict[str, ModelSpec]        # kunci "standard", "light"
  SERVER: dict                        # {"url", "zip_sha256", "size_mb", "version"}
  class Cancelled(Exception): ...
  class DownloadError(Exception): ...
  def server_exe() -> Path            # LLM_DIR / "llama.cpp" / "llama-server.exe"
  def model_path(key: str) -> Path
  def is_installed(key: str) -> bool  # server_exe() dan model_path(key) ada
  def download(url: str, dest: Path, sha256: str, on_progress: Callable[[int, int], None], cancel: threading.Event) -> None
  def ensure_server(on_progress: Callable[[str, int, int], None], cancel: threading.Event) -> None
      # unduh zip server, ekstrak ke LLM_DIR/"llama.cpp", hapus zip; lewati bila server_exe() ada
  def ensure_model(key: str, on_progress: Callable[[str, int, int], None], cancel: threading.Event) -> None
      # unduh GGUF; lewati bila model_path(key) ada
  def ensure_llm(key: str, on_progress: Callable[[str, int, int], None], cancel: threading.Event) -> None
      # ensure_server lalu ensure_model; on_progress(nama_berkas, byte_terunduh, byte_total)
  ```

Nilai katalog:
- `standard`: label "Standar, 3B", `https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf`, `ram_mb=2700`.
- `light`: label "Ringan, 1.5B", `https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf`, `ram_mb=1700`.
- `SERVER`: aset `llama-<tag>-bin-win-vulkan-x64.zip` dari rilis terbaru `github.com/ggml-org/llama.cpp` **saat implementasi**. Patok tag-nya.
- `size_mb` dan `sha256` untuk ketiganya: unduh sekali saat implementasi, hitung `sha256`, tulis ke katalog. (`ram_mb` = bobot + KV-cache 8k + ~300 MB overhead; ganti bila pengukuran nyata berbeda jauh.)

- [ ] **Step 1: Tes gagal** memakai `http.server` lokal di thread (fixture `tmp_path`):
  - `test_download_ok`: file 1 MB → `dest` ada, isinya sama, `on_progress` dipanggil dengan nilai naik dan terakhir `(total, total)`.
  - `test_download_bad_hash`: sha salah → `DownloadError`, `dest` dan `dest.part` tidak ada.
  - `test_download_interrupted`: server menutup koneksi setelah setengah → `DownloadError`, tidak ada `.part` tersisa (Review Focus 4).
  - `test_download_cancel`: `cancel.set()` dari `on_progress` pertama → `Cancelled`, tidak ada `.part`.
  - `test_ensure_skips_existing`: bila berkas sudah ada, tidak ada request HTTP.
- [ ] **Step 2:** Tes → FAIL.
- [ ] **Step 3:** Implementasi: `urllib.request.urlopen` dengan timeout 30 dtk, blok 1 MB, hitung hash sambil jalan, `.part` lalu `replace`. `ensure_llm` mengekstrak zip dengan `zipfile` dan menghapus zip.
- [ ] **Step 4:** Tes → PASS.
- [ ] **Step 5:** Commit `"llm: model catalog and downloads"`.

---

### Task 5: Pipeline memo

**Files:**
- Modify: `memo.py`
- Test: `tests/test_memo_pipeline.py`

**Interfaces:**
- Consumes: Task 1–2. Klien LLM apa pun dengan metode `chat_json(messages: list[dict], schema: dict, max_tokens: int) -> dict` (didefinisikan di Task 6; di tes dipalsukan).
- Produces:
  ```python
  class MemoError(Exception): ...     # pesan untuk pengguna
  MIN_CHARS = 200
  CHUNK_SCHEMA: dict                  # JSON schema: poin[str], keputusan[{teks,waktu}], action_items[{tugas,pic,tenggat,waktu}]
  SUMMARY_SCHEMA: dict                # {"ringkasan": [str]}
  def make_memo(lines: list[Line], meta: Meta, client, on_progress: Callable[[str], None], cancel: threading.Event) -> Memo
  ```

Alur `make_memo`:
1. `len(format_lines(lines)) < MIN_CHARS` → `MemoError("Transkrip terlalu pendek untuk dibuat memo.")`.
2. Per chunk: `on_progress(f"Membaca bagian {i} dari {n}")`, `chat_json` dengan prompt ekstraksi, `max_tokens=1024`, lalu `clean_chunk`. Cek `cancel` sebelum tiap panggilan → `Cancelled` (dari `llm.py`).
3. Respons yang bukan dict/JSON valid (klien melempar `ValueError`) → ulang sekali; gagal lagi → `MemoError("Model ringkasan memberi jawaban yang tidak bisa dibaca. Coba lagi atau pilih model Standar.")`.
4. `merge_results`, lalu `on_progress("Menyusun memo")`: satu panggilan ringkasan dari semua `points` (dipotong per `CHUNK_CHARS` dan diringkas berulang bila terlalu panjang), `max_tokens=768`.
5. Kembalikan `Memo`.

Prompt sistem (bahasa `id`; untuk lang lain versi bahasa Inggris dengan isi sama, dan minta jawaban dalam bahasa transkrip). Wajib memuat aturan ini:
- Hanya catat yang tersurat di transkrip. Jangan menambah keputusan, tugas, nama, atau tanggal.
- Transkrip hasil pengenalan suara dan bisa salah dengar: perbaiki salah ketik yang jelas, jangan menebak isi yang tidak jelas.
- PIC = nama orang yang disebut bertanggung jawab di transkrip; bila tidak disebut, kosongkan.
- `waktu` = stempel baris tempat hal itu muncul.
- Daftar peserta (`meta.participants`) disertakan di prompt.
Isi akhir prompt diserahkan ke pembuat dan disetel dengan transkrip di `transkrip/`.

- [ ] **Step 1: Tes gagal** dengan `FakeClient` yang mencatat panggilan dan mengembalikan jawaban berurutan:
  - `test_too_short_no_llm_call` (Review Focus 1): 1 baris "Halo" → `MemoError`, `FakeClient.calls == 0`.
  - `test_happy_path`: 3 chunk (pakai `max_chars` kecil lewat monkeypatch `CHUNK_CHARS`) → 4 panggilan (3 ekstraksi + 1 ringkasan), progres "Membaca bagian 1 dari 3"…"Menyusun memo", memo berisi keputusan/aksi gabungan.
  - `test_bad_json_retry_then_ok`: panggilan pertama melempar `ValueError`, kedua OK → sukses.
  - `test_bad_json_twice_fails` (Review Focus 2): `MemoError` dengan pesan di atas.
  - `test_cancel_between_chunks`: `cancel.set()` dari `on_progress` → `Cancelled`, tidak ada panggilan berikutnya.
  - `test_prompt_contains_rules`: pesan sistem panggilan pertama mengandung daftar peserta dan kata "Jangan".
- [ ] **Step 2:** Tes → FAIL.
- [ ] **Step 3:** Implementasi.
- [ ] **Step 4:** Tes → PASS.
- [ ] **Step 5:** Commit `"memo: LLM pipeline"`.

---

### Task 6: Proses `llama-server`, klien HTTP, deteksi GPU dan RAM

**Files:**
- Modify: `llm.py`
- Create: `tests/fake_llama_server.py`
- Test: `tests/test_llm_server.py`

**Interfaces:**
- Consumes: `server_exe()`, `model_path()`, `MODELS` (Task 4).
- Produces:
  ```python
  @dataclass
  class GpuDevice: name: str; label: str; total_mb: int; free_mb: int | None   # name mis. "Vulkan1"
  def parse_devices(text: str) -> list[GpuDevice]
  def list_gpus(exe: Path) -> list[GpuDevice]       # jalankan `exe --list-devices`, timeout 20 dtk; gagal → []
  def best_gpu(devices: list[GpuDevice]) -> GpuDevice | None   # total_mb terbesar (RX 560X, bukan Vega 8 bawaan)
  def free_ram_mb() -> int                           # ctypes GlobalMemoryStatusEx.ullAvailPhys
  def physical_cores() -> int                        # os.cpu_count()//2, minimal 1
  def server_command(exe: Path, model: Path, port: int, ngl: int, device: str | None, threads: int, ctx: int = 8192) -> list[str]
  class ServerError(Exception): ...
  class LlamaServer:
      def __init__(self, argv: list[str], port: int, ready_timeout: float = 180)
      def start(self, cancel: threading.Event) -> None   # Popen(CREATE_NO_WINDOW), poll GET /health tiap 0,5 dtk sampai 200;
                                                         # proses keluar → ServerError(stderr terakhir); lewat timeout → ServerError; cancel → stop + Cancelled
      def stop(self) -> None                             # terminate, tunggu 5 dtk, lalu kill; aman dipanggil berkali-kali
      def chat_json(self, messages: list[dict], schema: dict, max_tokens: int) -> dict
                                                         # POST /v1/chat/completions, temperature 0.2,
                                                         # response_format {"type":"json_schema","json_schema":{"schema":schema}};
                                                         # isi content di-json.loads; gagal parse → ValueError; koneksi putus → ServerError
  def free_port() -> int
  ```
- `server_command` menghasilkan: `[exe, "-m", model, "--host", "127.0.0.1", "--port", port, "--ctx-size", ctx, "--n-gpu-layers", ngl, "--threads", threads]` + `["--device", device]` bila ada, + `["--device", "none"]` bila `ngl == 0` agar Vulkan tidak dipakai sama sekali di mode CPU.

`tests/fake_llama_server.py`: skrip `http.server` yang menerima `--port` dan opsi `--mode {ok,badjson,crash,never-ready}`; `/health` 200 (kecuali never-ready → 503), `/v1/chat/completions` mengembalikan `{"choices":[{"message":{"content": "<json>"}}]}`; `crash` keluar dengan kode 1 dan menulis "ggml_vulkan: out of memory" ke stderr.

- [ ] **Step 1: Tes gagal:**
  - `test_parse_devices`: fixture teks
    ```
    Available devices:
      Vulkan0: AMD Radeon(TM) Vega 8 Graphics (2048 MiB, 1800 MiB free)
      Vulkan1: Radeon RX 560X Series (4096 MiB, 3900 MiB free)
    ```
    → 2 device; `best_gpu(...).name == "Vulkan1"`. Varian tanpa "free" → `free_mb is None`. Teks kosong → `[]`. **Cocokkan fixture dengan keluaran nyata `llama-server --list-devices` dari versi yang dipatok, dan perbarui fixture bila berbeda.**
  - `test_server_command_cpu`: `ngl=0` → mengandung `--n-gpu-layers 0` dan `--device none`.
  - `test_server_command_gpu`: `ngl=-1, device="Vulkan1"` → mengandung `--device Vulkan1`.
  - `test_server_ready_and_chat`: `LlamaServer([sys.executable, "tests/fake_llama_server.py", "--port", p, "--mode", "ok"], p).start(...)` lalu `chat_json` → dict yang diharapkan; `stop()` → proses berakhir.
  - `test_server_crash_reports_stderr` (Review Focus 3): mode crash → `ServerError` yang pesannya mengandung "out of memory".
  - `test_server_never_ready_times_out` (Review Focus 3): mode never-ready, `ready_timeout=2` → `ServerError` dalam < 5 dtk, proses sudah dihentikan.
  - `test_chat_bad_json`: mode badjson → `ValueError`.
- [ ] **Step 2:** Tes → FAIL.
- [ ] **Step 3:** Implementasi.
- [ ] **Step 4:** Tes → PASS.
- [ ] **Step 5:** Commit `"llm: server process, client, GPU and RAM detection"`.

---

### Task 7: Pemilihan rencana jalan dan job memo

**Files:**
- Create: `memo_job.py`
- Test: `tests/test_memo_job.py`

**Interfaces:**
- Consumes: Task 4–6, `make_memo` (Task 5), `build_docx` (Task 3).
- Produces:
  ```python
  @dataclass
  class RunPlan: model_key: str; ngl: int; device: str | None; note: str   # note: pesan untuk pengguna, "" bila tidak ada
  def choose_plan(model_pref: str, device_pref: str, gpu: GpuDevice | None, free_ram: int) -> RunPlan
      # model_pref in {"auto","standard","light"}; device_pref in {"auto","gpu","cpu"}
  @dataclass
  class JobRequest: lines: list[Line]; meta: Meta; out_path: Path; model_pref: str; device_pref: str
  def run_job(req: JobRequest, on_status: Callable[[str], None], on_download: Callable[[str, int, int], None],
              cancel: threading.Event, deps=None) -> Path
      # deps: objek dengan atribut ensure_server, ensure_model, list_gpus, free_ram_mb, make_server, make_memo, build_docx
      # (default = fungsi asli) agar bisa dipalsukan di tes
  ```

Aturan `choose_plan` (MemoError dari `memo.py` bila tidak mungkin jalan):
- `device_pref == "gpu"` dan `gpu is None` → `MemoError("GPU Vulkan tidak ditemukan. Pilih CPU atau Otomatis.")`.
- Jalan di GPU bila `device_pref == "gpu"`, atau `"auto"` dan `gpu` ada. Selain itu CPU.
- `model_pref == "auto"` → `standard` di GPU, `light` di CPU.
- GPU: bila `gpu.free_mb` diketahui dan `< MODELS[key].ram_mb`: turunkan `standard`→`light` bila muat (note "Memori GPU terbatas, memakai model Ringan."), bila tetap tidak muat dan `device_pref=="auto"` → CPU (note "Memori GPU tidak cukup, memakai CPU."), bila `device_pref=="gpu"` → tetap coba GPU. RAM yang dibutuhkan di mode GPU: 1024 MB.
- CPU: butuh `free_ram >= MODELS[key].ram_mb + 512`. Bila `standard` tidak cukup tapi `light` cukup → `light` (note "RAM tidak cukup untuk model Standar, memakai model Ringan."). Bila `light` pun tidak cukup → `MemoError("RAM tidak cukup. Tutup aplikasi lain lalu coba lagi.")`.

Alur `run_job`: `on_status("Mengunduh model ringkasan")` + `ensure_server` → deteksi GPU dan RAM → `choose_plan` → `ensure_model(plan.model_key)` → `on_status(note)` bila ada → `on_status("Memuat model ringkasan")` + `server.start` → `make_memo` → `build_docx(out_path)` → return `out_path`. `server.stop()` di `finally`. Bila `ServerError` saat start/chat **dan** rencana GPU **dan** `device_pref == "auto"` → `on_status("GPU gagal, dicoba ulang di CPU")` lalu ulang sekali dengan `choose_plan(model_pref, "cpu", None, free_ram)` (termasuk `ensure_model` untuk kunci barunya, karena CPU bisa berarti model Ringan). Kegagalan lain dilempar sebagai `MemoError` dengan pesan pengguna. `Cancelled` dilempar apa adanya, tanpa menulis .docx.

- [ ] **Step 1: Tes gagal:**
  - `test_choose_plan` berbentuk tabel (`pytest.mark.parametrize`), minimal: auto/auto + RX 560X 3900 free + 3000 RAM → standard, ngl -1, "Vulkan1"; auto/auto + tanpa GPU + 3000 RAM → light, ngl 0; standard/cpu + 2800 RAM → light + note RAM; light/cpu + 1500 RAM → MemoError; auto/gpu + tanpa GPU → MemoError; auto/auto + GPU 1500 free → CPU + note.
  - `test_job_happy`: deps palsu → `out_path` dikembalikan, `build_docx` dipanggil sekali, `server.stop` dipanggil.
  - `test_job_gpu_fails_falls_back_to_cpu` (Review Focus 3): `make_server` pertama `start` melempar `ServerError` → server kedua dibuat dengan `ngl == 0`, sukses, status "GPU gagal, dicoba ulang di CPU" muncul.
  - `test_job_gpu_forced_no_fallback`: `device_pref="gpu"` + ServerError → `MemoError`, hanya satu server dibuat.
  - `test_job_cancel_no_docx`: `make_memo` melempar `Cancelled` → `Cancelled`, `build_docx` tidak dipanggil, `server.stop` dipanggil.
  - `test_job_downloads_when_missing`: `ensure_server` dipanggil sebelum `list_gpus`; `ensure_model` dipanggil sekali dengan kunci model hasil `choose_plan` (mis. `light` saat CPU), bukan kunci lain.
- [ ] **Step 2:** Tes → FAIL.
- [ ] **Step 3:** Implementasi. Urutan di `run_job`: `ensure_server` → `list_gpus(server_exe())` + `best_gpu` → `free_ram_mb()` → `choose_plan` → `ensure_model(plan.model_key)` → server → memo. Deteksi GPU butuh biner server, jadi server selalu diunduh lebih dulu, dan hanya model yang akan dipakai yang diunduh. `deps` juga memuat `ensure_server` dan `ensure_model`.
- [ ] **Step 4:** Tes → PASS.
- [ ] **Step 5:** Commit `"memo_job: run plan selection and orchestration with CPU fallback"`.

---

### Task 8: Integrasi GUI

**Files:**
- Modify: `gui.py`
- Modify: `engine.py` (satu fungsi statis kecil)

**Interfaces:**
- Consumes: `parse_transcript`, `make_meta`, `date_from_path`, `Line`, `MemoError` (memo.py); `run_job`, `JobRequest` (memo_job.py); `Cancelled` (llm.py).
- Produces: `Engine.release_models() -> None` (`@staticmethod`: `_model_cache.clear()` lalu `gc.collect()`).

Perubahan:
1. **Bilah atas**: tombol "Buat Memo" (tooltip "Buat memo rapat Word dari transkrip") dan "Buka transkrip…", sebelum "Salin". "Buat Memo" aktif hanya bila tidak merekam, transkrip tidak kosong, dan tidak ada job berjalan. Saat job berjalan teksnya menjadi "Batal Memo" dan menghentikan job.
2. **Panel kanan, bagian baru "Memo AI"** setelah "File": combo "Model ringkasan" (`Otomatis`/`auto`, `Standar, 3B (lebih akurat, ~2 GB)`/`standard`, `Ringan, 1.5B (lebih cepat, ~1 GB)`/`light`) dan "Prosesor ringkasan" (`Otomatis`/`auto`, `GPU (Vulkan)`/`gpu`, `CPU`/`cpu`). Disimpan di QSettings sebagai `memo_model`, `memo_device`, default `auto`. Combo dikunci saat job berjalan.
3. Label combo Whisper yang ada diganti dari "Prosesor" menjadi "Prosesor transkrip".
4. **Dialog "Buat Memo"** (`QDialog` kecil): `QLineEdit` judul (default "Memo Rapat"), keterangan model yang akan dipakai dan ukuran unduhan bila belum ada model terpasang ("Perlu mengunduh model ringkasan sekali, sekitar 1–2 GB, tergantung GPU". Jenis GPU baru diketahui setelah `llama-server` terunduh), tombol "Buat" dan "Batal".
5. **Job**: `threading.Thread(daemon=True)` memanggil `run_job`; sinyal baru di `Bridge`: `memo_status(str)`, `memo_download(str, int, int)`, `memo_done(str)`, `memo_failed(str)`. Sebelum mulai: `Engine.release_models()`. Unduhan tampil di bilah status: "Mengunduh model ringkasan: 640 / 2.100 MB".
   - Sumber baris: `self.transcript.lines` dengan nama tampilan (`self.transcript.display(k)`) sebagai `speaker`.
   - `out_path`: bila `self.output_path` ada → nama yang sama dengan awalan `memo_` dan `.docx`; bila tidak → `folder / f"memo_{datetime.now():%Y%m%d_%H%M%S}.docx"`.
   - Tanggal: `date_from_path(self.loaded_path)` untuk file yang dibuka, `date.today()` untuk rekaman.
   - Bahasa: `self.lang_combo.currentData()`; `"auto"` atau `None` → `"id"`.
   - Selesai: status "Memo tersimpan: {path}", lalu `os.startfile(path)`. Gagal: `set_status(pesan, error=True)`. `Cancelled`: status "Pembuatan memo dibatalkan".
6. **Mulai saat job berjalan**: `QMessageBox.question` "Batalkan pembuatan memo dan mulai merekam?" Ya → `cancel.set()`, tunggu thread berakhir (≤ 10 dtk, dengan status "Menghentikan pembuatan memo"), lalu lanjut `toggle_recording`. Tidak → batal mulai.
7. **closeEvent saat job berjalan**: konfirmasi "Pembuatan memo sedang berjalan. Hentikan dan keluar?" Ya → `cancel.set()` dan join seperti di atas, lalu tutup. Tidak → `event.ignore()`.
8. **Buka transkrip…**: `QFileDialog.getOpenFileName` di folder transkrip, filter `*.txt`. Bila layar berisi transkrip yang **tidak** tersimpan (`self.output_path is None and self.transcript.lines`) → konfirmasi "Transkrip di layar belum disimpan dan akan diganti. Lanjutkan?". Muat: `clear_all()`, `parse_transcript`, isi `self.transcript.lines`, tambahkan tiap pembicara ke panel nama (`_add_speaker`), set `self.output_path = path`, `self.file_lines = lines`, `self.loaded_path = Path(path)`. Penggantian nama lalu ditulis ulang ke file itu lewat `apply_names` yang sudah ada. Nonaktif saat merekam.

- [ ] **Step 1:** Tambah `Engine.release_models` + tes kecil `tests/test_engine_release.py` (isi `_model_cache` dengan objek palsu → setelah dipanggil kosong). Jalankan → PASS.
- [ ] **Step 2:** Implementasikan poin 1–8.
- [ ] **Step 3: Verifikasi manual** (`venv/Scripts/python.exe gui.py`), catat hasilnya:
  - Buka `transkrip/transkrip_20261222_074328.txt` → baris dan nama pembicara muncul; ganti nama → file .txt berubah.
  - Buat Memo pertama kali → dialog menyebut ukuran unduhan; progres unduhan tampil; Batal di tengah unduhan → tidak ada berkas setengah jadi di `models/llm`.
  - Buat Memo (Otomatis/Otomatis) → status menyebut tahap; .docx terbuka di Word dengan semua bagian; laptop tidak macet.
  - Prosesor ringkasan = CPU → memo jadi; catat waktu. GPU → catat waktu, dan pastikan Task Manager menunjukkan RX 560X (bukan Vega 8) yang sibuk.
  - Tekan Mulai saat memo berjalan → konfirmasi; Ya → rekaman mulai, `llama-server.exe` hilang dari Task Manager.
  - Tutup aplikasi saat memo berjalan → konfirmasi; `llama-server.exe` tidak tertinggal.
- [ ] **Step 4:** `venv/Scripts/python.exe -m pytest` → semua PASS.
- [ ] **Step 5:** Commit `"gui: memo button, settings, open transcript, job lifecycle"`.

---

### Task 9: Penyetelan prompt dengan transkrip nyata

**Files:**
- Modify: `memo.py` (prompt, `CHUNK_CHARS` bila perlu)
- Create: `tests/fixtures/rapat_contoh.txt` (salinan transkrip nyata atau gabungan dari `transkrip/`, tanpa data sensitif)

- [ ] **Step 1:** Jalankan pipeline nyata pada `tests/fixtures/rapat_contoh.txt` dengan kedua model, lewat skrip kecil `venv/Scripts/python.exe -c "..."` yang memanggil `run_job`.
- [ ] **Step 2:** Periksa hasil terhadap aturan anti-mengarang: setiap keputusan/aksi harus bisa ditunjuk barisnya di transkrip; tidak ada PIC yang tidak disebut. Ubah prompt bila tidak memenuhi, lalu ulangi.
- [ ] **Step 3:** Tambah tes regresi `tests/test_memo_pipeline.py::test_prompt_contains_rules` bila teks aturan berubah. `pytest` → PASS.
- [ ] **Step 4:** Catat waktu nyata (GPU dan CPU, kedua model) untuk Task 10.
- [ ] **Step 5:** Commit `"memo: tune prompts on real transcripts"`.

---

### Task 10: Pengemasan, selftest, dan panduan

**Files:**
- Modify: `Transkrip Rapat.spec`, `gui.py` (`selftest`), `CARA PAKAI.txt`

- [ ] **Step 1:** `.spec`: tambah `"docx"` ke daftar `collect_all` (python-docx membawa template XML yang tidak terdeteksi otomatis). `build.ps1` tidak berubah: `models/llm` tidak disalin.
- [ ] **Step 2:** `selftest`: bila `llm.is_installed("light")` → jalankan `run_job` pada transkrip contoh pendek bawaan (di dalam kode, ≥ `MIN_CHARS`) dengan `device_pref="cpu"`, catat "Memo: OK (x dtk)" atau error ke log; .docx ditulis ke folder sementara lalu dihapus. Bila belum terpasang → catat "Memo: model ringkasan belum diunduh" (bukan kegagalan).
- [ ] **Step 3:** `CARA PAKAI.txt`: bagian baru "MEMBUAT MEMO RAPAT": klik Buat Memo setelah Berhenti atau setelah Buka transkrip; unduhan sekali (~1–2 GB, perlu internet sekali saja); perkiraan waktu dari Task 9; Prosesor ringkasan: Otomatis/GPU/CPU; memo perlu diperiksa sebelum dibagikan.
- [ ] **Step 4:** `powershell -ExecutionPolicy Bypass -File build.ps1 -Models base`. Expected: selftest lulus, ZIP terbentuk. Ekstrak ZIP ke folder lain, jalankan .exe, buka transkrip, Buat Memo → .docx terbuka (membuktikan python-docx ikut terkemas).
- [ ] **Step 5:** Commit `"package memo feature, selftest and guide"`.
