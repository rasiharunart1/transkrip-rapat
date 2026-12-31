import ssl

import truststore

import setup_models


def _patch(monkeypatch, fail=()):
    calls = []

    def fake(name):
        def ensure(*args):
            calls.append(name)
            if name in fail:
                raise OSError("tidak ada internet")
        return ensure

    monkeypatch.setattr(setup_models, "ensure_vad_model", fake("vad"))
    monkeypatch.setattr(setup_models, "ensure_model", fake("campplus"))
    monkeypatch.setattr(setup_models, "ensure_pyannote", fake("pyannote"))
    monkeypatch.setattr(setup_models, "whisper_model_path",
                        lambda size, status: fake(f"whisper-{size}")())
    return calls


def test_all_models_prepared(monkeypatch):
    calls = _patch(monkeypatch)
    assert setup_models.main("small") == 0
    assert calls == ["vad", "campplus", "pyannote", "whisper-small"]


def test_one_failure_does_not_stop_the_rest(monkeypatch, capsys):
    calls = _patch(monkeypatch, fail=("vad",))
    assert setup_models.main() == 1
    assert calls == ["vad", "campplus", "pyannote", "whisper-base"]
    assert "gagal diunduh (tidak ada internet)" in capsys.readouterr().out


def test_downloads_verify_with_windows_store():
    ctx = ssl.create_default_context()
    assert isinstance(ctx, truststore.SSLContext)
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname


def test_every_requirement_is_pinned():
    """Laptop baru harus mendapat versi yang sudah diuji, bukan versi terbaru saat itu."""
    norm = lambda s: s.strip().lower().replace("_", "-")
    read = lambda p: [l for l in open(p, encoding="utf-8").read().splitlines()
                      if l.strip() and not l.startswith("#")]
    pinned = {norm(l.split("==")[0]) for l in read("constraints.txt")}
    assert {norm(l) for l in read("requirements.txt")} <= pinned
