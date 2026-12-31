"""LLM lokal untuk memo rapat: katalog & unduhan model, proses llama-server, klien HTTP."""
import ctypes
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from paths import MODELS_DIR

LLM_DIR = MODELS_DIR / "llm"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    url: str
    filename: str
    size_mb: int
    sha256: str
    ram_mb: int        # bobot + KV-cache 8k + overhead


_HF = "https://huggingface.co/Qwen/{repo}/resolve/main/{file}"
MODELS = {
    "standard": ModelSpec(
        "standard", "Standar, 3B",
        _HF.format(repo="Qwen2.5-3B-Instruct-GGUF", file="qwen2.5-3b-instruct-q4_k_m.gguf"),
        "qwen2.5-3b-instruct-q4_k_m.gguf", 2008,
        "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d", 2700),
    "light": ModelSpec(
        "light", "Ringan, 1.5B",
        _HF.format(repo="Qwen2.5-1.5B-Instruct-GGUF", file="qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        "qwen2.5-1.5b-instruct-q4_k_m.gguf", 1066,
        "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e", 1700),
}
SERVER = {
    "version": "b13638",
    "url": "https://github.com/ggml-org/llama.cpp/releases/download/b13638/"
           "llama-b13638-bin-win-vulkan-x64.zip",
    "sha256": "3fcf65cb3fcf67e4d8f5aef195891af0b5f789bd2da34deddda16f36cd773b05",
    "size_mb": 30,
}
BLOCK = 1 << 20


class Cancelled(Exception):
    pass


class DownloadError(Exception):
    pass


def server_exe():
    return LLM_DIR / "llama.cpp" / "llama-server.exe"


def model_path(key):
    return LLM_DIR / MODELS[key].filename


def is_installed(key):
    return server_exe().exists() and model_path(key).exists()


def download(url, dest, sha256, on_progress, cancel):
    """Unduh ke `dest.part`, cek sha256, lalu ganti nama. Gagal/batal: tidak ada sisa berkas."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TranskripRapat"})
        with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                if cancel.is_set():
                    raise Cancelled()
                block = r.read(BLOCK)
                if not block:
                    break
                f.write(block)
                h.update(block)
                done += len(block)
                on_progress(done, total)
        if total and done != total:
            raise DownloadError("Unduhan gagal: koneksi terputus.")
        if h.hexdigest() != sha256:
            raise DownloadError("Unduhan gagal: berkas rusak. Coba lagi.")
        tmp.replace(dest)
    except (Cancelled, DownloadError):
        tmp.unlink(missing_ok=True)
        raise
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"Unduhan gagal: {e}") from e


def _extract_flat(zpath, target):
    """Ekstrak zip; bila semua isi ada di satu folder induk, folder itu dibuang."""
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        tops = {n.split("/", 1)[0] for n in names}
        strip = len(tops) == 1 and all("/" in n for n in names)
        tmp = target.with_name(target.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        for n in names:
            rel = n.split("/", 1)[1] if strip else n
            out = tmp / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    shutil.rmtree(target, ignore_errors=True)
    tmp.replace(target)


def ensure_server(on_progress, cancel):
    if server_exe().exists():
        return
    name = "llama-server"
    zpath = LLM_DIR / Path(SERVER["url"]).name
    download(SERVER["url"], zpath, SERVER["sha256"],
             lambda d, t: on_progress(name, d, t), cancel)
    try:
        _extract_flat(zpath, server_exe().parent)
    finally:
        zpath.unlink(missing_ok=True)
    if not server_exe().exists():
        raise DownloadError("Unduhan gagal: llama-server.exe tidak ditemukan di paket.")


def ensure_model(key, on_progress, cancel):
    if model_path(key).exists():
        return
    spec = MODELS[key]
    download(spec.url, model_path(key), spec.sha256,
             lambda d, t: on_progress(spec.label, d, t), cancel)


def ensure_llm(key, on_progress, cancel):
    ensure_server(on_progress, cancel)
    ensure_model(key, on_progress, cancel)


# ---------- GPU, RAM, dan proses llama-server ----------
@dataclass
class GpuDevice:
    name: str          # mis. "Vulkan0", dipakai untuk --device
    label: str
    total_mb: int
    free_mb: object    # int atau None


_DEVICE = re.compile(r"^\s*(\S+):\s+(.+?)\s+\((\d+) MiB(?:,\s*(\d+) MiB free)?\)")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
GPU_PREF_KEY = r"Software\Microsoft\DirectX\UserGpuPreferences"


def parse_devices(text):
    out = []
    for line in text.splitlines():
        m = _DEVICE.match(line)
        if m:
            out.append(GpuDevice(m.group(1), m.group(2), int(m.group(3)),
                                 int(m.group(4)) if m.group(4) else None))
    return out


def gpu_preference_value():
    return "GpuPreference=2;"


def prefer_high_performance_gpu(exe):
    """Laptop dengan dua GPU (mis. Vega 8 + RX 560X) hanya menampilkan GPU hemat daya ke Vulkan
    kecuali aplikasi diberi preferensi "High performance" di pengaturan grafis Windows."""
    if sys.platform != "win32":
        return
    try:
        import winreg
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, GPU_PREF_KEY) as k:
            winreg.SetValueEx(k, str(Path(exe).resolve()), 0, winreg.REG_SZ,
                              gpu_preference_value())
    except OSError:
        pass


def list_gpus(exe):
    prefer_high_performance_gpu(exe)
    try:
        r = subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True,
                           timeout=20, creationflags=_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_devices(r.stdout + "\n" + r.stderr)


# Penanda GPU khusus (discrete). GPU bawaan prosesor (Iris Xe, UHD, Vega 8) melaporkan RAM pinjaman
# sebagai memorinya, jadi angkanya bisa lebih besar daripada GPU khusus yang jauh lebih cepat.
_DISCRETE = re.compile(r"NVIDIA|GeForce|Quadro|Radeon(?:\(TM\))?\s+(?:RX\s*\d|Pro\b)|"
                       r"\bArc\b.*\b[AB]\d{2,3}", re.I)


def best_gpu(devices):
    """GPU khusus yang muat model terkecil diutamakan; selain itu yang memorinya terbesar."""
    def rank(d):
        fits = d.total_mb >= MODELS["light"].ram_mb
        return bool(fits and _DISCRETE.search(d.label)), d.total_mb
    return max(devices, key=rank) if devices else None


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _mem_status():
    st = _MemStatus()
    st.dwLength = ctypes.sizeof(st)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st


def free_ram_mb():
    """RAM fisik bebas. Bisa kecil walau Windows masih bisa mengambil memori aplikasi lain."""
    return int(_mem_status().ullAvailPhys // (1 << 20))


def free_commit_mb():
    """Sisa commit (RAM + page file): di bawah kebutuhan model, alokasi benar-benar gagal."""
    return int(_mem_status().ullAvailPageFile // (1 << 20))


def physical_cores():
    return max(1, (os.cpu_count() or 2) // 2)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_command(exe, model, port, ngl, device, threads, ctx=8192):
    cmd = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
           "--ctx-size", str(ctx), "--n-gpu-layers", str(ngl), "--threads", str(threads),
           "--parallel", "1", "--log-colors", "off"]
    if ngl == 0:
        cmd += ["--device", "none"]
    elif device:
        cmd += ["--device", device]
    return cmd


class ServerError(Exception):
    pass


class LlamaServer:
    def __init__(self, argv, port, ready_timeout=180):
        self.argv, self.port, self.ready_timeout = argv, port, ready_timeout
        self.proc = None
        self._log = None

    def _url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def _stderr_tail(self):
        try:
            self._log.flush()
            self._log.seek(0)
            lines = self._log.read().decode("utf-8", "replace").strip().splitlines()
            return " ".join(lines[-3:])
        except Exception:
            return ""

    def start(self, cancel):
        self._log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=self._log,
                                     creationflags=_NO_WINDOW)
        deadline = time.monotonic() + self.ready_timeout
        while True:
            if cancel.is_set():
                self.stop()
                raise Cancelled()
            if self.proc.poll() is not None:
                tail = self._stderr_tail()
                self.stop()
                raise ServerError(f"Model ringkasan gagal dimuat. {tail}".strip())
            try:
                with urllib.request.urlopen(self._url("/health"), timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            if time.monotonic() > deadline:
                self.stop()
                raise ServerError("Model ringkasan tidak siap dalam batas waktu.")
            time.sleep(0.5)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(5)

    def chat_json(self, messages, schema, max_tokens):
        body = json.dumps({
            "messages": messages, "temperature": 0.2, "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
        }).encode()
        req = urllib.request.Request(self._url("/v1/chat/completions"), data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                data = json.loads(r.read())
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
            tail = self._stderr_tail() if self._log else ""
            raise ServerError(f"Model ringkasan berhenti di tengah jalan. {tail}".strip()) from e
        content = data["choices"][0]["message"]["content"]
        return json.loads(content)   # JSON rusak -> ValueError (JSONDecodeError)
