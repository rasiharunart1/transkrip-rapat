import hashlib
import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import llm

FILES = {}       # path -> bytes
TRUNCATE = set() # path yang koneksinya diputus di tengah
HITS = []


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        HITS.append(self.path)
        data = FILES.get(self.path)
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.path in TRUNCATE:
            self.wfile.write(data[:len(data) // 2])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture(autouse=True)
def reset():
    FILES.clear()
    TRUNCATE.clear()
    HITS.clear()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def test_download_ok(server, tmp_path):
    data = bytes(range(256)) * 4096          # 1 MB
    FILES["/a.bin"] = data
    seen = []
    dest = tmp_path / "a.bin"
    llm.download(f"{server}/a.bin", dest, _sha(data), lambda d, t: seen.append((d, t)),
                 threading.Event())
    assert dest.read_bytes() == data
    assert seen[-1] == (len(data), len(data))
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)


def test_download_bad_hash(server, tmp_path):
    FILES["/a.bin"] = b"x" * 1000
    dest = tmp_path / "a.bin"
    with pytest.raises(llm.DownloadError):
        llm.download(f"{server}/a.bin", dest, "0" * 64, lambda d, t: None, threading.Event())
    assert not dest.exists() and not list(tmp_path.glob("*.part"))


def test_download_interrupted(server, tmp_path):
    data = b"y" * 3_000_000
    FILES["/big.bin"] = data
    TRUNCATE.add("/big.bin")
    dest = tmp_path / "big.bin"
    with pytest.raises(llm.DownloadError):
        llm.download(f"{server}/big.bin", dest, _sha(data), lambda d, t: None, threading.Event())
    assert not dest.exists() and not list(tmp_path.glob("*.part"))


def test_download_cancel(server, tmp_path):
    data = b"z" * 3_000_000
    FILES["/c.bin"] = data
    cancel = threading.Event()
    dest = tmp_path / "c.bin"
    with pytest.raises(llm.Cancelled):
        llm.download(f"{server}/c.bin", dest, _sha(data), lambda d, t: cancel.set(), cancel)
    assert not dest.exists() and not list(tmp_path.glob("*.part"))


def _setup_catalog(monkeypatch, tmp_path, server):
    monkeypatch.setattr(llm, "LLM_DIR", tmp_path / "llm")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("llama-b1-bin-win-vulkan-x64/llama-server.exe", b"exe")
        z.writestr("llama-b1-bin-win-vulkan-x64/ggml-vulkan.dll", b"dll")
    zdata = buf.getvalue()
    FILES["/server.zip"] = zdata
    gguf = b"g" * 5000
    FILES["/light.gguf"] = gguf
    monkeypatch.setattr(llm, "SERVER", dict(llm.SERVER, url=f"{server}/server.zip",
                                            sha256=_sha(zdata), size_mb=1))
    spec = llm.MODELS["light"]
    monkeypatch.setitem(llm.MODELS, "light", llm.ModelSpec(
        spec.key, spec.label, f"{server}/light.gguf", "light.gguf", 1, _sha(gguf), spec.ram_mb))


def test_ensure_llm_installs(monkeypatch, tmp_path, server):
    _setup_catalog(monkeypatch, tmp_path, server)
    names = []
    llm.ensure_llm("light", lambda n, d, t: names.append(n), threading.Event())
    assert llm.server_exe().read_bytes() == b"exe"
    assert (llm.server_exe().parent / "ggml-vulkan.dll").exists()
    assert llm.model_path("light").stat().st_size == 5000
    assert llm.is_installed("light")
    assert not list((tmp_path / "llm").rglob("*.zip"))
    assert names


def test_ensure_skips_existing(monkeypatch, tmp_path, server):
    _setup_catalog(monkeypatch, tmp_path, server)
    llm.ensure_llm("light", lambda n, d, t: None, threading.Event())
    HITS.clear()
    llm.ensure_llm("light", lambda n, d, t: None, threading.Event())
    assert HITS == []


def test_catalog_values():
    assert set(llm.MODELS) == {"standard", "light"}
    assert llm.MODELS["standard"].filename == "qwen2.5-3b-instruct-q4_k_m.gguf"
    assert llm.MODELS["light"].filename == "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    assert llm.SERVER["url"].endswith("llama-b13638-bin-win-vulkan-x64.zip")
