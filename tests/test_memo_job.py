import threading
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

import memo_job
from llm import Cancelled, GpuDevice, ServerError
from memo import Line, Memo, MemoError, make_meta
from memo_job import JobRequest, RunPlan, choose_plan, run_job

RX = GpuDevice("Vulkan0", "Radeon RX 560X Series", 4096, 3464)


def _gpu(free):
    return GpuDevice("Vulkan0", "GPU", 4096, free)


@pytest.mark.parametrize("model,device,gpu,ram,expect", [
    ("auto", "auto", RX, 3000, ("standard", -1, "Vulkan0", "")),
    ("auto", "auto", None, 3000, ("light", 0, None, "")),
    ("auto", "cpu", RX, 4000, ("light", 0, None, "")),
    ("standard", "cpu", None, 4000, ("standard", 0, None, "")),
    ("standard", "cpu", None, 2800,
     ("light", 0, None, "RAM tidak cukup untuk model Standar, memakai model Ringan.")),
    ("auto", "auto", _gpu(None), 3000, ("standard", -1, "Vulkan0", "")),
    ("standard", "auto", _gpu(2000), 3000,
     ("light", -1, "Vulkan0", "Memori GPU terbatas, memakai model Ringan.")),
    ("auto", "auto", _gpu(1500), 3000,
     ("light", 0, None, "Memori GPU tidak cukup, memakai CPU.")),
    ("auto", "gpu", _gpu(1500), 3000, ("light", -1, "Vulkan0", "")),
])
def test_choose_plan(model, device, gpu, ram, expect):
    p = choose_plan(model, device, gpu, ram)
    assert (p.model_key, p.ngl, p.device, p.note) == expect


def test_choose_plan_low_ram_warns():
    p = choose_plan("light", "cpu", None, 1500)
    assert (p.model_key, p.ngl) == ("light", 0)
    assert p.note.startswith("RAM bebas tinggal 1500 MB")


def test_choose_plan_low_physical_ram_still_runs():
    """RAM fisik bebas 322 MB (diukur di laptop acuan) tapi commit masih lega: jalan dengan peringatan."""
    p = choose_plan("auto", "cpu", None, 322, free_commit=19530)
    assert (p.model_key, p.ngl) == ("light", 0)
    assert p.note.startswith("RAM bebas tinggal 322 MB")
    p = choose_plan("auto", "auto", RX, 200, free_commit=19530)
    assert (p.model_key, p.ngl) == ("standard", -1)


def test_choose_plan_no_commit():
    with pytest.raises(MemoError, match="RAM tidak cukup. Tutup aplikasi lain lalu coba lagi."):
        choose_plan("light", "cpu", None, 800, free_commit=1500)
    with pytest.raises(MemoError, match="RAM tidak cukup"):
        choose_plan("auto", "auto", RX, 200, free_commit=300)


def test_choose_plan_gpu_missing():
    with pytest.raises(MemoError, match="GPU Vulkan tidak ditemukan. Pilih CPU atau Otomatis."):
        choose_plan("auto", "gpu", None, 4000)


# ---------- run_job ----------
class FakeServer:
    def __init__(self, ngl, fail_start=False):
        self.ngl, self.fail_start = ngl, fail_start
        self.stopped = False

    def start(self, cancel):
        if self.fail_start:
            raise ServerError("ggml_vulkan: out of memory")

    def stop(self):
        self.stopped = True

    def chat_json(self, *a):
        return {}


def _deps(gpu=RX, ram=4000, fail_first=False, memo_exc=None):
    log = SimpleNamespace(calls=[], servers=[], docx=[])

    def make_server(model_key, ngl, device):
        s = FakeServer(ngl, fail_start=fail_first and not log.servers)
        log.servers.append(s)
        log.calls.append(("server", model_key, ngl))
        return s

    def make_memo(lines, meta, client, on_progress, cancel):
        if memo_exc:
            raise memo_exc
        return Memo(meta, ["ok"], [], [])

    deps = SimpleNamespace(
        ensure_server=lambda p, c: log.calls.append(("ensure_server",)),
        ensure_model=lambda k, p, c: log.calls.append(("ensure_model", k)),
        list_gpus=lambda: (log.calls.append(("list_gpus",)), [gpu] if gpu else [])[1],
        free_ram_mb=lambda: ram,
        free_commit_mb=lambda: 20000,
        make_server=make_server,
        make_memo=make_memo,
        build_docx=lambda m, path: log.docx.append(path),
    )
    return deps, log


def _req(tmp_path, device="auto"):
    lines = [Line("09:00:00", "Budi", "x" * 300)]
    return JobRequest(lines, make_meta(lines, "Memo", date(2026, 12, 22), "id"),
                      tmp_path / "memo.docx", "auto", device)


def test_job_happy(tmp_path):
    deps, log = _deps()
    status = []
    out = run_job(_req(tmp_path), status.append, lambda *a: None, threading.Event(), deps)
    assert out == tmp_path / "memo.docx"
    assert log.docx == [out]
    assert log.servers[0].stopped
    assert "Memuat model ringkasan" in status


def test_job_gpu_fails_falls_back_to_cpu(tmp_path):
    deps, log = _deps(fail_first=True)
    status = []
    run_job(_req(tmp_path), status.append, lambda *a: None, threading.Event(), deps)
    assert [s.ngl for s in log.servers] == [-1, 0]
    assert all(s.stopped for s in log.servers)
    assert "GPU gagal, dicoba ulang di CPU" in status
    assert ("ensure_model", "light") in log.calls


def test_job_gpu_forced_no_fallback(tmp_path):
    deps, log = _deps(fail_first=True)
    with pytest.raises(MemoError, match="out of memory"):
        run_job(_req(tmp_path, device="gpu"), lambda s: None, lambda *a: None,
                threading.Event(), deps)
    assert len(log.servers) == 1 and log.docx == []


def test_job_cancel_no_docx(tmp_path):
    deps, log = _deps(memo_exc=Cancelled())
    with pytest.raises(Cancelled):
        run_job(_req(tmp_path), lambda s: None, lambda *a: None, threading.Event(), deps)
    assert log.docx == [] and log.servers[0].stopped


def test_job_memo_error_passes_through(tmp_path):
    deps, log = _deps(memo_exc=MemoError("Transkrip terlalu pendek untuk dibuat memo."))
    with pytest.raises(MemoError, match="terlalu pendek"):
        run_job(_req(tmp_path), lambda s: None, lambda *a: None, threading.Event(), deps)
    assert len(log.servers) == 1


def test_job_downloads_when_missing(tmp_path):
    deps, log = _deps(gpu=None)
    run_job(_req(tmp_path), lambda s: None, lambda *a: None, threading.Event(), deps)
    names = [c[0] for c in log.calls]
    assert names.index("ensure_server") < names.index("list_gpus")
    assert [c for c in log.calls if c[0] == "ensure_model"] == [("ensure_model", "light")]


def test_default_deps_exist():
    d = memo_job.default_deps()
    for name in ("ensure_server", "ensure_model", "list_gpus", "free_ram_mb", "free_commit_mb",
                 "make_server",
                 "make_memo", "build_docx"):
        assert callable(getattr(d, name))


def test_job_cancel_during_request_stops_server(tmp_path):
    """Batal saat model sedang menjawab: server dihentikan, tidak dianggap GPU gagal."""
    cancel = threading.Event()
    deps, log = _deps()

    def make_memo(lines, meta, client, on_progress, cancel_):
        cancel.set()
        for _ in range(50):                  # tunggu pengawas menghentikan server
            if client.stopped:
                raise ServerError("koneksi terputus")
            threading.Event().wait(0.05)
        raise AssertionError("server tidak dihentikan saat dibatalkan")

    deps.make_memo = make_memo
    with pytest.raises(Cancelled):
        run_job(_req(tmp_path), lambda s: None, lambda *a: None, cancel, deps)
    assert len(log.servers) == 1 and log.docx == []
