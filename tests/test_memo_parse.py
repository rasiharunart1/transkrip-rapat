import os
import time
from datetime import date
from pathlib import Path

from memo import Line, date_from_path, make_meta, parse_transcript


def test_parse_basic():
    text = "[08:21:06] Peserta: halo semua\n[08:21:23] Pembicara 2: oke"
    assert parse_transcript(text) == [Line("08:21:06", "Peserta", "halo semua"),
                                      Line("08:21:23", "Pembicara 2", "oke")]


def test_parse_speaker_with_colon_in_text():
    lines = parse_transcript("[09:00:00] Budi: jam 10:30 kita mulai")
    assert lines == [Line("09:00:00", "Budi", "jam 10:30 kita mulai")]


def test_parse_continuation_and_blank():
    text = "\ufeff[09:00:00] Budi: satu\nlanjutan dua\n\n[09:00:05] Ani: tiga"
    lines = parse_transcript(text)
    assert lines == [Line("09:00:00", "Budi", "satu lanjutan dua"),
                     Line("09:00:05", "Ani", "tiga")]


def test_parse_garbage_before_first_stamp_dropped():
    lines = parse_transcript("catatan bebas\n[09:00:00] Budi: satu")
    assert lines == [Line("09:00:00", "Budi", "satu")]


def test_make_meta():
    lines = [Line("08:00:00", "Budi", "a"), Line("08:10:00", "Ani", "b"),
             Line("08:30:15", "Budi", "c")]
    meta = make_meta(lines, "Memo Rapat", date(2026, 12, 22), "id")
    assert (meta.start, meta.end) == ("08:00:00", "08:30:15")
    assert meta.participants == ["Budi", "Ani"]
    assert meta.title == "Memo Rapat" and meta.date == date(2026, 12, 22) and meta.lang == "id"


def test_date_from_path_name():
    assert date_from_path(Path("transkrip_20261222_082045.txt")) == date(2026, 12, 22)


def test_date_from_path_mtime(tmp_path):
    p = tmp_path / "catatan.txt"
    p.write_text("x", encoding="utf-8")
    ts = time.mktime((2025, 3, 4, 10, 0, 0, 0, 0, -1))
    os.utime(p, (ts, ts))
    assert date_from_path(p) == date(2025, 3, 4)
