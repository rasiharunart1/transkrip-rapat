"""Satu pekerjaan "Buat Memo": unduh, pilih GPU/CPU dan model, jalankan llama-server, tulis .docx."""
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import llm
from llm import MODELS, Cancelled, ServerError
from memo import MemoError, make_memo
from memo_docx import build_docx

GPU_COMMIT = 512      # MB commit minimum saat bobot ada di VRAM
CPU_MARGIN = 512      # RAM di atas kebutuhan model agar laptop tetap lancar

_NO_RAM = "RAM tidak cukup. Tutup aplikasi lain lalu coba lagi."


@dataclass
class RunPlan:
    model_key: str
    ngl: int
    device: object      # nama perangkat Vulkan atau None
    note: str


def _cpu_plan(model_pref, free_ram, free_commit, note=""):
    key = "light" if model_pref == "auto" else model_pref
    if key == "standard" and free_ram < MODELS["standard"].ram_mb + CPU_MARGIN:
        key = "light"
        if free_ram >= MODELS["light"].ram_mb + CPU_MARGIN:
            note = note or "RAM tidak cukup untuk model Standar, memakai model Ringan."
    if free_commit is not None and free_commit < MODELS[key].ram_mb + CPU_MARGIN:
        raise MemoError(_NO_RAM)
    if free_ram < MODELS[key].ram_mb + CPU_MARGIN:
        note = note or (f"RAM bebas tinggal {free_ram} MB. Laptop bisa melambat; "
                        "tutup aplikasi lain bila perlu.")
    return RunPlan(key, 0, None, note)


def choose_plan(model_pref, device_pref, gpu, free_ram, free_commit=None):
    """free_ram: RAM fisik bebas (untuk peringatan dan memilih model).
    free_commit: sisa commit; satu-satunya alasan menolak karena memori."""
    if device_pref == "gpu" and gpu is None:
        raise MemoError("GPU Vulkan tidak ditemukan. Pilih CPU atau Otomatis.")
    if device_pref == "cpu" or gpu is None:
        return _cpu_plan(model_pref, free_ram, free_commit)

    key = "standard" if model_pref == "auto" else model_pref
    note = ""
    vram = gpu.free_mb
    if vram is not None and vram < MODELS[key].ram_mb:
        if key == "standard" and vram >= MODELS["light"].ram_mb:
            key, note = "light", "Memori GPU terbatas, memakai model Ringan."
        elif device_pref == "auto":
            return _cpu_plan(model_pref, free_ram, free_commit,
                             "Memori GPU tidak cukup, memakai CPU.")
        elif model_pref == "auto":
            key = "light"
    if free_commit is not None and free_commit < GPU_COMMIT:
        raise MemoError(_NO_RAM)
    return RunPlan(key, -1, gpu.name, note)


@dataclass
class JobRequest:
    lines: list
    meta: object
    out_path: Path
    model_pref: str
    device_pref: str


def _make_server(model_key, ngl, device):
    port = llm.free_port()
    argv = llm.server_command(llm.server_exe(), llm.model_path(model_key), port, ngl, device,
                              llm.physical_cores())
    return llm.LlamaServer(argv, port)


def default_deps():
    return SimpleNamespace(
        ensure_server=llm.ensure_server,
        ensure_model=llm.ensure_model,
        list_gpus=lambda: llm.list_gpus(llm.server_exe()),
        free_ram_mb=llm.free_ram_mb,
        free_commit_mb=llm.free_commit_mb,
        make_server=_make_server,
        make_memo=make_memo,
        build_docx=build_docx,
    )


def run_job(req, on_status, on_download, cancel, deps=None):
    deps = deps or default_deps()
    on_status("Menyiapkan model ringkasan")
    deps.ensure_server(on_download, cancel)
    gpu = llm.best_gpu(deps.list_gpus())
    plan = choose_plan(req.model_pref, req.device_pref, gpu, deps.free_ram_mb(),
                       deps.free_commit_mb())

    def attempt(plan):
        deps.ensure_model(plan.model_key, on_download, cancel)
        if plan.note:
            on_status(plan.note)
        on_status("Memuat model ringkasan")
        server = deps.make_server(plan.model_key, plan.ngl, plan.device)
        done = threading.Event()

        def watch():   # batal di tengah jawaban model: hentikan server agar permintaan putus
            while not done.is_set():
                if cancel.wait(0.2):
                    server.stop()
                    return

        threading.Thread(target=watch, daemon=True).start()
        try:
            server.start(cancel)
            return deps.make_memo(req.lines, req.meta, server, on_status, cancel)
        except ServerError:
            if cancel.is_set():
                raise Cancelled()
            raise
        finally:
            done.set()
            server.stop()

    try:
        memo = attempt(plan)
    except ServerError as e:
        if plan.ngl == 0 or req.device_pref != "auto":
            raise MemoError(str(e)) from e
        on_status("GPU gagal, dicoba ulang di CPU")
        try:
            memo = attempt(choose_plan(req.model_pref, "cpu", None, deps.free_ram_mb(),
                                       deps.free_commit_mb()))
        except ServerError as e2:
            raise MemoError(str(e2)) from e2
    deps.build_docx(memo, req.out_path)
    return req.out_path


SELFTEST_TRANSCRIPT = """[09:00:00] Bu Rina: Selamat pagi, kita mulai rapat persiapan pelatihan pegawai baru.
[09:00:10] Pak Dodi: Anggaran yang tersedia empat puluh lima juta rupiah untuk delapan puluh peserta.
[09:00:25] Bu Rina: Kita putuskan pelatihan tanggal sepuluh Februari di aula lantai lima.
[09:00:40] Bu Rina: Pak Dodi tolong kirim draf RAB paling lambat hari Jumat ini.
[09:00:50] Pak Dodi: Siap bu, Jumat saya kirim.
"""


def selftest(log):
    """Untuk --selftest: pastikan python-docx terkemas, lalu memo nyata bila model sudah ada."""
    import tempfile
    import time
    from datetime import date
    from memo import Memo, make_meta, parse_transcript

    lines = parse_transcript(SELFTEST_TRANSCRIPT)
    meta = make_meta(lines, "Selftest", date.today(), "id")
    with tempfile.TemporaryDirectory() as tmp:
        build_docx(Memo(meta, ["uji"], [], []), Path(tmp) / "uji.docx")
        log("Word (.docx): OK")
        if not llm.is_installed("light"):
            log("Memo: model ringkasan belum diunduh")
            return
        t = time.time()
        req = JobRequest(lines, meta, Path(tmp) / "memo.docx", "light", "cpu")
        run_job(req, lambda s: None, lambda *a: None, threading.Event())
        log(f"Memo: OK ({time.time() - t:.0f} dtk, CPU, model Ringan)")
