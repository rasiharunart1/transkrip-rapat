import re
import sys
import threading
import zipfile
from pathlib import Path

import pytest

import cuda_libs
from llm import Cancelled, DownloadError


@pytest.fixture
def cuda_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(cuda_libs, "CUDA_DIR", tmp_path / "cuda")
    monkeypatch.setattr(cuda_libs, "find_library", lambda name: None)
    return tmp_path / "cuda"


def _fake_download(calls, fail_on=None):
    def download(url, dest, sha256, on_progress, cancel):
        calls.append(url)
        if fail_on and fail_on in url:
            raise DownloadError("koneksi terputus")
        pkg = next(p for p in cuda_libs.PACKAGES if p.url == url)
        with zipfile.ZipFile(dest, "w") as z:
            for dll in pkg.preload:
                z.writestr(f"nvidia/{pkg.name}/bin/{dll}", b"dll")
            z.writestr(f"nvidia/{pkg.name}/include/x.h", b"tidak perlu")
            z.writestr("x.dist-info/License.txt", b"lisensi")
        on_progress(1, 1)
    return download


def test_install_extracts_only_what_is_needed(cuda_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(cuda_libs, "download", _fake_download(calls))
    assert not cuda_libs.is_ready()
    cuda_libs.install(lambda *a: None, threading.Event())
    assert cuda_libs.is_installed() and cuda_libs.is_ready()
    names = {p.name for p in cuda_dir.rglob("*") if p.is_file()}
    assert "License.txt" in names and "x.h" not in names
    assert not [n for n in names if n.endswith(".whl")]
    cuda_libs.install(lambda *a: None, threading.Event())
    assert len(calls) == len(cuda_libs.PACKAGES)      # yang sudah ada tidak diunduh lagi


def test_failed_download_resumes_with_missing_package(cuda_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(cuda_libs, "download", _fake_download(calls, fail_on="cudnn"))
    with pytest.raises(DownloadError):
        cuda_libs.install(lambda *a: None, threading.Event())
    assert not cuda_libs.is_installed()
    monkeypatch.setattr(cuda_libs, "download", _fake_download(calls))
    cuda_libs.install(lambda *a: None, threading.Event())
    assert cuda_libs.is_installed() and sum("cublas" in u for u in calls) == 1


def test_cancel_during_extract_leaves_nothing(cuda_dir, monkeypatch):
    monkeypatch.setattr(cuda_libs, "download", _fake_download([]))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        cuda_libs.install(lambda *a: None, cancel)
    assert not cuda_libs.is_installed() and not [p for p in cuda_dir.rglob("*") if p.is_file()]


def test_disk_full_is_reported_before_download(cuda_dir, monkeypatch):
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(cuda_libs, "download", _fake_download(calls))
    monkeypatch.setattr(cuda_libs.shutil, "disk_usage", lambda p: SimpleNamespace(free=1 << 30))
    with pytest.raises(DownloadError, match="Ruang disk kurang"):
        cuda_libs.install(lambda *a: None, threading.Event())
    assert calls == []


@pytest.mark.skipif(sys.platform != "win32", reason="DLL Windows")
def test_cudnn_version_matches_ctranslate2():
    """cuDNN terdiri dari beberapa DLL yang harus satu versi dengan induknya di ctranslate2."""
    import ctranslate2
    data = (Path(ctranslate2.__file__).parent / "cudnn64_9.dll").read_bytes()
    found = re.search("FileVersion\0+([0-9.]+)", data.decode("utf-16-le", "ignore"))
    assert found and found.group(1) == cuda_libs.PACKAGES[1].version
