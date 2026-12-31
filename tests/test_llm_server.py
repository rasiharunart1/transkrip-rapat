import sys
import threading
import time
from pathlib import Path

import pytest

import llm
from llm import GpuDevice, LlamaServer, ServerError

FAKE = str(Path(__file__).with_name("fake_llama_server.py"))

# keluaran nyata `llama-server --list-devices` (b13638) di laptop acuan
REAL_IGPU = """Available devices:
  Vulkan0: AMD Radeon(TM) Vega 8 Graphics  (4833 MiB, 4591 MiB free)
"""
REAL_DGPU = """Available devices:
  Vulkan0: Radeon RX 560X Series (4096 MiB, 3464 MiB free)
"""


def test_parse_devices_real():
    assert llm.parse_devices(REAL_DGPU) == [
        GpuDevice("Vulkan0", "Radeon RX 560X Series", 4096, 3464)]
    assert llm.parse_devices(REAL_IGPU)[0].label == "AMD Radeon(TM) Vega 8 Graphics"


def test_parse_devices_variants():
    text = REAL_IGPU + "  Vulkan1: Radeon RX 560X Series (4096 MiB)\n"
    devices = llm.parse_devices(text)
    assert len(devices) == 2 and devices[1].free_mb is None
    assert llm.parse_devices("") == []
    assert llm.parse_devices("Available devices:\n") == []


def test_best_gpu_prefers_largest():
    devices = [GpuDevice("Vulkan0", "Vega 8", 2048, 1800),
               GpuDevice("Vulkan1", "RX 560X", 4096, 3900)]
    assert llm.best_gpu(devices).name == "Vulkan1"
    assert llm.best_gpu([]) is None


@pytest.mark.parametrize("discrete,integrated", [
    ("NVIDIA T500", "Intel(R) Iris(R) Xe Graphics"),
    ("Radeon RX 560X Series", "AMD Radeon(TM) Vega 8 Graphics"),
    ("AMD Radeon(TM) RX 6600M", "AMD Radeon(TM) Graphics"),
    ("Intel(R) Arc(TM) A370M Graphics", "Intel(R) UHD Graphics 770"),
])
def test_best_gpu_prefers_discrete_over_shared_ram(discrete, integrated):
    """Iris Xe melaporkan ~8 GB RAM pinjaman, lebih besar daripada 4 GB milik T500."""
    devices = [GpuDevice("Vulkan0", integrated, 8100, 7600), GpuDevice("Vulkan1", discrete, 4096, 3700)]
    assert llm.best_gpu(devices).label == discrete
    assert llm.best_gpu(devices[::-1]).label == discrete


def test_best_gpu_skips_discrete_too_small_for_any_model():
    devices = [GpuDevice("Vulkan0", "Intel(R) Iris(R) Xe Graphics", 8100, 7600),
               GpuDevice("Vulkan1", "NVIDIA GeForce MX110", 1024, 900)]
    assert llm.best_gpu(devices).name == "Vulkan0"


def test_server_command_cpu():
    cmd = llm.server_command(Path("s.exe"), Path("m.gguf"), 5000, 0, None, 4)
    s = " ".join(cmd)
    assert "--n-gpu-layers 0" in s and "--device none" in s
    assert "--ctx-size 8192" in s and "--host 127.0.0.1" in s and "--port 5000" in s
    assert "--threads 4" in s and cmd[:3] == ["s.exe", "-m", "m.gguf"]
    assert "--parallel 1" in s and "--log-colors off" in s


def test_server_command_gpu():
    s = " ".join(llm.server_command(Path("s.exe"), Path("m.gguf"), 5000, -1, "Vulkan1", 4))
    assert "--n-gpu-layers -1" in s and "--device Vulkan1" in s and "none" not in s


def _server(mode, timeout=30):
    port = llm.free_port()
    return LlamaServer([sys.executable, FAKE, "--port", str(port), "--mode", mode], port,
                       ready_timeout=timeout)


def test_server_ready_and_chat():
    s = _server("ok")
    try:
        s.start(threading.Event())
        out = s.chat_json([{"role": "user", "content": "x"}], {"type": "object"}, 77)
        assert out["poin"] == ["uji"]
        assert out["echo_max_tokens"] == 77 and out["echo_format"] == "json_schema"
    finally:
        s.stop()
    assert s.proc.poll() is not None
    s.stop()   # aman dipanggil dua kali


def test_server_crash_reports_stderr():
    s = _server("crash")
    with pytest.raises(ServerError, match="out of memory"):
        s.start(threading.Event())


def test_server_never_ready_times_out():
    s = _server("never-ready", timeout=2)
    t = time.monotonic()
    with pytest.raises(ServerError):
        s.start(threading.Event())
    assert time.monotonic() - t < 5
    assert s.proc.poll() is not None


def test_server_start_cancel():
    s = _server("never-ready")
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    with pytest.raises(llm.Cancelled):
        s.start(cancel)
    assert s.proc.poll() is not None


def test_chat_bad_json():
    s = _server("badjson")
    try:
        s.start(threading.Event())
        with pytest.raises(ValueError):
            s.chat_json([{"role": "user", "content": "x"}], {"type": "object"}, 10)
    finally:
        s.stop()


def test_chat_after_crash_is_server_error():
    s = _server("ok")
    s.start(threading.Event())
    s.stop()
    with pytest.raises(ServerError):
        s.chat_json([{"role": "user", "content": "x"}], {"type": "object"}, 10)


def test_free_ram_and_cores():
    assert llm.free_ram_mb() > 0
    assert llm.free_commit_mb() > 0
    assert llm.physical_cores() >= 1


def test_gpu_preference_key():
    assert llm.gpu_preference_value() == "GpuPreference=2;"
