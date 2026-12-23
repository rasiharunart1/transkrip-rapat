from memo import (ActionItem, ChunkResult, Decision, Line, chunk_lines, clean_chunk,
                  format_lines, merge_results)


def _lines(n, size):
    return [Line(f"09:{i // 60:02d}:{i % 60:02d}", "Budi", "x" * size) for i in range(n)]


def test_chunk_respects_limit():
    lines = _lines(100, 300)
    chunks = chunk_lines(lines, max_chars=3000)
    assert len(chunks) > 1
    assert all(len(format_lines(c)) <= 3000 for c in chunks)
    assert [l for c in chunks for l in c] == lines


def test_chunk_single_huge_line():
    lines = _lines(1, 5000)
    assert chunk_lines(lines, max_chars=3000) == [lines]


CHUNK = [Line("09:00:00", "Budi", "kita perlu kirim laporan minggu ini"),
         Line("09:00:10", "Ani", "baik, saya setuju")]


def test_clean_pic_must_appear():
    raw = {"action_items": [{"tugas": "Kirim laporan", "pic": "Pak Joko", "tenggat": "",
                             "waktu": "09:00:00"}]}
    r = clean_chunk(raw, CHUNK, ["Budi", "Ani"])
    assert r.actions == [ActionItem("Kirim laporan", "Belum ditentukan", "-", "09:00:00")]

    chunk = CHUNK + [Line("09:00:20", "Budi", "joko tolong kirim ya")]
    r = clean_chunk(raw, chunk, ["Budi", "Ani"])
    assert r.actions[0].pic == "Pak Joko"


def test_clean_pic_participant_ok():
    raw = {"action_items": [{"tugas": "Kirim laporan", "pic": "Ani", "tenggat": "Jumat",
                             "waktu": "09:00:10"}]}
    r = clean_chunk(raw, CHUNK, ["Budi", "Ani"])
    # "Jumat" tidak diucapkan di bagian ini, jadi tenggatnya dibuang
    assert r.actions == [ActionItem("Kirim laporan", "Ani", "-", "09:00:10")]


def test_clean_stamp_must_exist():
    raw = {"keputusan": [{"teks": "Laporan dikirim minggu ini", "waktu": "10:00:00"}]}
    r = clean_chunk(raw, CHUNK, ["Budi", "Ani"])
    assert r.decisions == [Decision("Laporan dikirim minggu ini", "-")]


def test_clean_tolerates_missing_keys():
    assert clean_chunk({}, CHUNK, []) == ChunkResult([], [], [])
    raw = {"poin": ["a", "", 5], "keputusan": [{"waktu": "09:00:00"}, "x"],
           "action_items": [{"pic": "Ani"}]}
    assert clean_chunk(raw, CHUNK, ["Ani"]) == ChunkResult(["a"], [], [])


def test_merge_dedupes():
    r1 = ChunkResult(["p1"], [Decision("Rapat berikutnya hari Senin.", "09:00:00")],
                     [ActionItem("Kirim laporan", "Ani", "-", "09:00:10")])
    r2 = ChunkResult(["p2"], [Decision("rapat  berikutnya hari senin", "09:30:00")],
                     [ActionItem("kirim laporan!", "ani", "Jumat", "09:31:00"),
                      ActionItem("Kirim laporan", "Budi", "-", "09:32:00")])
    points, decisions, actions = merge_results([r1, r2])
    assert points == ["p1", "p2"]
    assert decisions == [Decision("Rapat berikutnya hari Senin.", "09:00:00")]
    assert actions == [ActionItem("Kirim laporan", "Ani", "-", "09:00:10"),
                       ActionItem("Kirim laporan", "Budi", "-", "09:32:00")]


def test_clean_due_must_appear_in_chunk():
    chunk = CHUNK + [Line("09:00:30", "Budi", "draf dikirim paling lambat hari Jumat ini")]
    raw = {"action_items": [
        {"tugas": "Kirim draf", "pic": "Budi", "tenggat": "Jumat", "waktu": "09:00:30"},
        {"tugas": "Draf dikirim", "pic": "Budi", "tenggat": "Senin 5 Januari 2023", "waktu": ""}]}
    r = clean_chunk(raw, chunk, ["Budi", "Ani"])
    assert [a.due for a in r.actions] == ["Jumat", "-"]


def test_clean_drops_items_not_grounded_in_chunk():
    """Model menyalin contoh dari prompt: tanpa stempel valid dan katanya tidak ada di transkrip."""
    chunk = [Line("09:03:42", "Bu Rina", "Pak Dodi tolong susun draf RAB detailnya ya, dikirim hari Jumat"),
             Line("09:04:00", "Sari", "minggu ini saya cek aula")]
    raw = {"keputusan": [{"teks": "Seminar dilaksanakan tanggal tiga", "waktu": ""},
                         {"teks": "Draf RAB dikirim hari Jumat", "waktu": ""}],
           "action_items": [
               {"tugas": "Memesan ruangan seminar", "pic": "Pak Dodi", "tenggat": "minggu ini", "waktu": ""},
               {"tugas": "Susun draf RAB detail", "pic": "Pak Dodi", "tenggat": "hari Jumat", "waktu": ""},
               {"tugas": "Kirim undangan peserta", "pic": "Sari", "tenggat": "", "waktu": "09:04:00"}]}
    r = clean_chunk(raw, chunk, ["Bu Rina", "Sari"])
    assert [d.text for d in r.decisions] == ["Draf RAB dikirim hari Jumat"]
    assert [a.task for a in r.actions] == ["Susun draf RAB detail", "Kirim undangan peserta"]
