import threading
from datetime import date

import pytest

import memo
from llm import Cancelled
from memo import Line, MemoError, make_memo, make_meta


class FakeClient:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def chat_json(self, messages, schema, max_tokens):
        self.calls.append((messages, schema, max_tokens))
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


def _lines(n=9):
    speakers = ["Budi", "Ani", "Citra"]
    return [Line(f"09:00:{i:02d}", speakers[i % 3],
                 f"kalimat nomor {i} tentang anggaran dan laporan kegiatan " * 3)
            for i in range(n)]


def _meta(lines):
    return make_meta(lines, "Memo Rapat", date(2026, 12, 22), "id")


def _chunk_answer(i):
    return {"poin": [f"poin {i}"],
            "keputusan": [{"teks": "Anggaran disetujui", "waktu": "09:00:00"}],
            "action_items": [{"tugas": f"Laporan kegiatan {i}", "pic": "Ani", "tenggat": "", "waktu": ""}]}


SUMMARY = {"ringkasan": ["Rapat membahas anggaran.", "Laporan dikirim."]}


def test_too_short_no_llm_call():
    lines = [Line("09:00:00", "Budi", "Halo")]
    client = FakeClient([])
    with pytest.raises(MemoError, match="Transkrip terlalu pendek untuk dibuat memo."):
        make_memo(lines, _meta(lines), client, lambda s: None, threading.Event())
    assert client.calls == []


def test_happy_path(monkeypatch):
    lines = _lines()
    monkeypatch.setattr(memo, "CHUNK_CHARS", len(memo.format_lines(lines[:3])) + 1)
    client = FakeClient([_chunk_answer(1), _chunk_answer(2), _chunk_answer(3), SUMMARY])
    progress = []
    m = make_memo(lines, _meta(lines), client, progress.append, threading.Event())
    assert len(client.calls) == 4
    assert progress == ["Membaca bagian 1 dari 3", "Membaca bagian 2 dari 3",
                        "Membaca bagian 3 dari 3", "Menyusun memo"]
    assert m.summary == SUMMARY["ringkasan"]
    assert [d.text for d in m.decisions] == ["Anggaran disetujui"]
    assert [a.task for a in m.actions] == ["Laporan kegiatan 1", "Laporan kegiatan 2",
                                           "Laporan kegiatan 3"]
    assert m.meta.participants == ["Budi", "Ani", "Citra"]
    summary_prompt = client.calls[3][0][-1]["content"]
    assert "poin 1" in summary_prompt and "poin 3" in summary_prompt


def test_bad_json_retry_then_ok():
    lines = _lines(3)
    client = FakeClient([ValueError("rusak"), _chunk_answer(1), SUMMARY])
    m = make_memo(lines, _meta(lines), client, lambda s: None, threading.Event())
    assert len(client.calls) == 3
    assert m.actions[0].task == "Laporan kegiatan 1"


def test_bad_json_twice_fails():
    lines = _lines(3)
    client = FakeClient([ValueError("rusak"), ValueError("rusak lagi")])
    with pytest.raises(MemoError, match="jawaban yang tidak bisa dibaca"):
        make_memo(lines, _meta(lines), client, lambda s: None, threading.Event())


def test_cancel_between_chunks(monkeypatch):
    lines = _lines()
    monkeypatch.setattr(memo, "CHUNK_CHARS", len(memo.format_lines(lines[:3])) + 1)
    client = FakeClient([_chunk_answer(1)] * 4)
    cancel = threading.Event()

    def progress(s):
        if s == "Membaca bagian 2 dari 3":
            cancel.set()

    with pytest.raises(Cancelled):
        make_memo(lines, _meta(lines), client, progress, cancel)
    assert len(client.calls) == 1


def test_prompt_contains_rules():
    lines = _lines(3)
    client = FakeClient([_chunk_answer(1), SUMMARY])
    make_memo(lines, _meta(lines), client, lambda s: None, threading.Event())
    messages, schema, max_tokens = client.calls[0]
    system = messages[0]["content"]
    assert messages[0]["role"] == "system"
    assert "Budi, Ani, Citra" in system
    assert "Jangan" in system
    assert schema is memo.CHUNK_SCHEMA and max_tokens == 1024
    assert client.calls[1][1] is memo.SUMMARY_SCHEMA and client.calls[1][2] == 768
    assert "[09:00:00] Budi:" in messages[-1]["content"]


def test_empty_summary_falls_back_to_points():
    lines = _lines(3)
    client = FakeClient([_chunk_answer(1), {"ringkasan": []}])
    m = make_memo(lines, _meta(lines), client, lambda s: None, threading.Event())
    assert m.summary == ["poin 1"]


def test_schema_bounds_output():
    """Model kecil bisa mengulang tanpa henti; skema membatasi panjang agar JSON tidak terpotong."""
    props = memo.CHUNK_SCHEMA["properties"]
    assert props["poin"]["maxItems"] == 6
    assert props["keputusan"]["maxItems"] == 8
    assert props["action_items"]["maxItems"] == 10
    assert props["poin"]["items"]["maxLength"] == 200
    assert memo.SUMMARY_SCHEMA["properties"]["ringkasan"]["maxItems"] == 6


def test_retry_doubles_max_tokens():
    """Jawaban terpotong di batas token: ulang dengan batas dua kali lipat, bukan permintaan yang sama."""
    lines = _lines(3)
    client = FakeClient([ValueError("terpotong"), _chunk_answer(1), SUMMARY])
    make_memo(lines, _meta(lines), client, lambda s: None, threading.Event())
    assert [c[2] for c in client.calls[:2]] == [1024, 2048]


def test_schema_constrains_fields():
    item = memo.CHUNK_SCHEMA["properties"]["action_items"]["items"]["properties"]
    assert item["waktu"]["pattern"] == r"^(\d{2}:\d{2}:\d{2})?$"
    assert item["tenggat"]["maxLength"] == 40 and item["pic"]["maxLength"] == 40
