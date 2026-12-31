from types import SimpleNamespace

import numpy as np
import pytest

import cuda_libs
import engine
from engine import Engine

AUDIO = np.zeros(16000, np.float32)


class FakeModel:
    """Pengganti WhisperModel; `broken` = perangkat yang gagal saat dipakai."""
    broken, made = set(), []

    def __init__(self, path, device, compute_type, cpu_threads):
        self.device = device
        FakeModel.made.append((path, device))

    def transcribe(self, audio, **opts):
        if self.device in FakeModel.broken:
            raise RuntimeError("CUDA out of memory")
        return iter([self.device]), None


@pytest.fixture
def make(monkeypatch):
    import faster_whisper
    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeModel)
    monkeypatch.setattr(engine, "whisper_model_path", lambda size, status: size)
    monkeypatch.setattr(engine, "compute_type", lambda device: "x")
    monkeypatch.setattr(cuda_libs, "is_ready", lambda: True)
    monkeypatch.setattr(cuda_libs, "activate", lambda: None)
    FakeModel.broken, FakeModel.made = set(), []
    Engine._model_cache.clear()
    yield lambda model="small", device="cuda": Engine(
        [], SimpleNamespace(model=model, device=device), *[lambda *a: None] * 5)
    Engine._model_cache.clear()


def test_gpu_used_when_it_works(make):
    e = make("medium")
    assert e._load_model().device == "cuda" and e.note == ""


def test_missing_libraries_use_cpu_without_touching_gpu(make, monkeypatch):
    monkeypatch.setattr(cuda_libs, "is_ready", lambda: False)
    e = make()
    assert e._load_model().device == "cpu"
    assert FakeModel.made == [("small", "cpu")] and "belum diunduh" in e.note


def test_gpu_failure_falls_back_and_is_not_cached(make):
    FakeModel.broken = {"cuda"}
    e = make("medium")
    assert e._load_model().device == "cpu"
    assert list(Engine._model_cache) == [("small", "cpu")]     # medium terlalu lambat di CPU
    assert "GPU gagal" in e.note and "model small" in e.note


def test_unloadable_dll_falls_back(make, monkeypatch):
    def activate():
        raise OSError("cudnn_ops64_9.dll")
    monkeypatch.setattr(cuda_libs, "activate", activate)
    assert make()._load_model().device == "cpu"


def test_gpu_failure_mid_meeting_keeps_the_audio(make):
    e = make()
    model = e._load_model()
    FakeModel.broken = {"cuda"}
    model, segments, _ = e._decode(model, AUDIO)
    assert model.device == "cpu" and segments == ["cpu"]


def test_cpu_error_is_not_hidden(make):
    e = make(device="cpu")
    model = e._load_model()
    FakeModel.broken = {"cpu"}
    with pytest.raises(RuntimeError):
        e._decode(model, AUDIO)
