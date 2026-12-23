from datetime import date

import docx

from memo import ActionItem, Decision, Memo, Meta
from memo_docx import FOOTER, build_docx


def _memo(lang="id", decisions=True, actions=True):
    meta = Meta("Memo Rapat Anggaran", date(2026, 12, 22), "08:21:06", "09:30:00",
                ["Budi", "Ani"], lang)
    return Memo(meta, ["Membahas anggaran 2027.", "Target dikejar Q1."],
                [Decision("Anggaran disetujui", "08:40:00"), Decision("Rapat lanjutan", "-")]
                if decisions else [],
                [ActionItem("Kirim laporan", "Ani", "Jumat", "08:45:00"),
                 ActionItem("Cek vendor", "Belum ditentukan", "-", "-")] if actions else [])


def _texts(d):
    return [p.text for p in d.paragraphs]


def test_docx_sections(tmp_path):
    path = tmp_path / "memo.docx"
    build_docx(_memo(), path)
    d = docx.Document(str(path))
    texts = _texts(d)
    assert texts[0] == "Memo Rapat Anggaran"
    for h in ("Ringkasan", "Keputusan", "Action Item"):
        assert h in texts
    assert "Peserta: Budi, Ani" in texts
    assert "Waktu: 08:21–09:30" in texts
    assert "Anggaran disetujui (08:40:00)" in texts
    assert "Rapat lanjutan" in texts
    table = d.tables[0]
    assert [c.text for c in table.rows[0].cells] == ["No", "Tugas", "PIC", "Tenggat", "Waktu"]
    assert len(table.rows) == 3
    assert [c.text for c in table.rows[1].cells] == ["1", "Kirim laporan", "Ani", "Jumat", "08:45:00"]
    assert texts[-1] == FOOTER["id"]
    assert not list(tmp_path.glob("*.part"))


def test_docx_empty_sections(tmp_path):
    path = tmp_path / "memo.docx"
    build_docx(_memo(decisions=False, actions=False), path)
    d = docx.Document(str(path))
    texts = _texts(d)
    assert "Tidak ada keputusan yang tercatat." in texts
    assert "Tidak ada action item yang tercatat." in texts
    assert d.tables == []


def test_docx_indonesian_month(tmp_path):
    path = tmp_path / "memo.docx"
    build_docx(_memo(), path)
    assert "Tanggal: 22 Desember 2026" in _texts(docx.Document(str(path)))


def test_docx_english_headings(tmp_path):
    path = tmp_path / "memo.docx"
    build_docx(_memo(lang="en"), path)
    d = docx.Document(str(path))
    texts = _texts(d)
    assert "Summary" in texts and "Decisions" in texts
    assert "Date: 22 December 2026" in texts
    assert [c.text for c in d.tables[0].rows[0].cells] == ["No", "Task", "Owner", "Due", "Time"]
    assert texts[-1] == FOOTER["en"]
    assert FOOTER["id"] == "Memo ini dibuat otomatis oleh AI dari transkrip. Periksa sebelum dibagikan."
