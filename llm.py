"""LLM lokal untuk memo rapat: katalog & unduhan model, proses llama-server, klien HTTP."""
import hashlib
import shutil
import threading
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
