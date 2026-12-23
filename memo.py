"""Memo rapat dari transkrip: parsing, pemotongan, penggabungan, dan pipeline LLM."""
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

_LINE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s+(.+?):\s(.*)$")
_NAME_DATE = re.compile(r"_(\d{8})_")


@dataclass
class Line:
    stamp: str
    speaker: str
    text: str


@dataclass
class Meta:
    title: str
    date: date
    start: str
    end: str
    participants: list
    lang: str = "id"


@dataclass
class Decision:
    text: str
    stamp: str          # "HH:MM:SS" atau "-"


@dataclass
class ActionItem:
    task: str
    pic: str
    due: str
    stamp: str


@dataclass
class Memo:
    meta: Meta
    summary: list
    decisions: list
    actions: list


def parse_transcript(text):
    """Baris `[HH:MM:SS] Nama: teks`. Baris tanpa stempel digabung ke baris sebelumnya."""
    lines = []
    for raw in text.lstrip("\ufeff").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        m = _LINE.match(raw)
        if m:
            lines.append(Line(m.group(1), m.group(2).strip(), m.group(3).strip()))
        elif lines:
            lines[-1].text = f"{lines[-1].text} {raw}".strip()
    return lines


def make_meta(lines, title, day, lang):
    participants = list(dict.fromkeys(l.speaker for l in lines))
    start = lines[0].stamp if lines else ""
    end = lines[-1].stamp if lines else ""
    return Meta(title, day, start, end, participants, lang)


def date_from_path(path):
    path = Path(path)
    m = _NAME_DATE.search(path.name)
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y%m%d").date()
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime).date()


# ---------- pemotongan dan penggabungan ----------
CHUNK_CHARS = 15000      # ~5000 token pada 3 karakter/token: muat dengan prompt + jawaban di ctx 8192
NO_PIC = "Belum ditentukan"
_HONORIFICS = {"pak", "bapak", "bu", "ibu", "mas", "mbak", "sdr", "sdri", "kak", "bang",
               "mr", "mrs", "ms"}


def format_lines(lines):
    return "\n".join(f"[{l.stamp}] {l.speaker}: {l.text}" for l in lines)


def chunk_lines(lines, max_chars=CHUNK_CHARS):
    """Potong di batas baris; satu ucapan tidak pernah dipecah."""
    chunks, cur, size = [], [], 0
    for l in lines:
        n = len(format_lines([l])) + (1 if cur else 0)
        if cur and size + n > max_chars:
            chunks.append(cur)
            cur, size = [], 0
            n -= 1
        cur.append(l)
        size += n
    if cur:
        chunks.append(cur)
    return chunks


@dataclass
class ChunkResult:
    points: list
    decisions: list
    actions: list


def _str(v):
    return v.strip() if isinstance(v, str) else ""


def _words(text):
    return set(re.findall(r"\w+", text.casefold()))


def _pic_ok(pic, chunk, participants):
    names = [w for w in re.findall(r"\w+", pic.casefold())
             if w not in _HONORIFICS and len(w) >= 3]
    if not names:
        return False
    known = _words(" ".join(l.text for l in chunk)) | _words(" ".join(participants))
    return any(w in known for w in names)


def _due_ok(due, chunk):
    """Tenggat harus diucapkan: semua katanya (termasuk angka) ada di bagian transkrip ini."""
    words = re.findall(r"\w+", due.casefold())
    return bool(words) and set(words) <= _words(" ".join(l.text for l in chunk))


def _grounded(text, chunk, stamp):
    """Item harus bisa ditunjuk di transkrip: stempel barisnya valid, atau sebagian besar katanya
    (yang panjangnya >= 4 huruf) memang diucapkan. Menyaring isi yang disalin dari contoh/dikarang."""
    if stamp != "-":
        return True
    words = [w for w in re.findall(r"\w+", text.casefold()) if len(w) >= 4]
    if not words:
        return False
    spoken = _words(" ".join(l.text for l in chunk))
    return sum(w in spoken for w in words) / len(words) >= 0.5


def clean_chunk(raw, chunk, participants):
    """Saring jawaban LLM: buang item kosong, PIC dan stempel yang tidak ada di transkrip."""
    raw = raw if isinstance(raw, dict) else {}
    stamps = {l.stamp for l in chunk}

    def stamp(v):
        v = _str(v)
        return v if v in stamps else "-"

    def items(key):
        v = raw.get(key)
        return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []

    poin = raw.get("poin") if isinstance(raw.get("poin"), list) else []
    points = [p.strip() for p in poin if isinstance(p, str) and p.strip()]
    decisions = [Decision(_str(d.get("teks")), stamp(d.get("waktu")))
                 for d in items("keputusan") if _str(d.get("teks"))]
    decisions = [d for d in decisions if _grounded(d.text, chunk, d.stamp)]
    actions = []
    for a in items("action_items"):
        task = _str(a.get("tugas"))
        if not task:
            continue
        pic = _str(a.get("pic"))
        actions.append(ActionItem(task, pic if pic and _pic_ok(pic, chunk, participants) else NO_PIC,
                                  due if (due := _str(a.get("tenggat"))) and _due_ok(due, chunk)
                                  else "-", stamp(a.get("waktu"))))
    actions = [a for a in actions if _grounded(a.task, chunk, a.stamp)]
    return ChunkResult(points, decisions, actions)


def _norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def merge_results(results):
    points, decisions, actions = [], [], []
    seen_d, seen_a = set(), set()
    for r in results:
        points += r.points
        for d in r.decisions:
            k = _norm(d.text)
            if k not in seen_d:
                seen_d.add(k)
                decisions.append(d)
        for a in r.actions:
            k = (_norm(a.task), _norm(a.pic))
            if k not in seen_a:
                seen_a.add(k)
                actions.append(a)
    return points, decisions, actions


# ---------- pipeline LLM ----------
class MemoError(Exception):
    """Kegagalan dengan pesan yang siap ditampilkan ke pengguna."""


MIN_CHARS = 200
_STR = {"type": "string", "maxLength": 200}
_SHORT = {"type": "string", "maxLength": 40}
_STAMP = {"type": "string", "pattern": r"^(\d{2}:\d{2}:\d{2})?$"}
CHUNK_SCHEMA = {
    "type": "object",
    "properties": {
        "poin": {"type": "array", "items": _STR, "maxItems": 6},
        "keputusan": {"type": "array", "maxItems": 8, "items": {
            "type": "object", "properties": {"teks": _STR, "waktu": _STAMP},
            "required": ["teks", "waktu"]}},
        "action_items": {"type": "array", "maxItems": 10, "items": {
            "type": "object",
            "properties": {"tugas": _STR, "pic": _SHORT, "tenggat": _SHORT, "waktu": _STAMP},
            "required": ["tugas", "pic", "tenggat", "waktu"]}},
    },
    "required": ["poin", "keputusan", "action_items"],
}
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"ringkasan": {"type": "array", "items": _STR, "maxItems": 6}},
    "required": ["ringkasan"],
}

_EXTRACT = {
    "id": """Anda adalah notulis rapat. Anda menerima satu bagian transkrip rapat.
Setiap baris berformat [jam] nama pembicara: ucapan.
Peserta rapat: {people}.

Aturan:
- Hanya catat yang tersurat di transkrip. Jangan menambah keputusan, tugas, nama, atau tanggal yang tidak diucapkan.
- Transkrip ini hasil pengenalan suara dan bisa salah dengar. Perbaiki salah ketik yang jelas, tetapi jangan menebak isi yang tidak jelas.
- "poin": 2 sampai 6 butir singkat tentang hal yang dibahas di bagian ini.
- "keputusan": hanya hal yang disetujui atau ditetapkan, biasanya ditandai kata seperti "kita putuskan", "setuju", "disepakati", "tetap". Agenda, daftar topik, pertanyaan, dan usulan yang belum disetujui BUKAN keputusan.
- "action_items": setiap permintaan agar seseorang mengerjakan sesuatu setelah rapat, misalnya "tolong ...", "saya yang ...", "nanti saya hubungi ...". Catat SEMUA, satu tugas per butir.
  - "pic": nama orang yang akan mengerjakan, sesuai transkrip. Jika tidak jelas siapa, isi "".
  - "tenggat": salin kata batas waktu persis seperti diucapkan (misalnya "hari Jumat", "minggu depan"). Jika tidak disebut, isi "". Jangan menambah tahun atau tanggal.
- "waktu" = jam dari baris tempat hal itu muncul, persis seperti di transkrip (HH:MM:SS).
- Jika tidak ada keputusan atau tugas, kembalikan daftar kosong.
- Tulis dalam bahasa Indonesia.""",
    "en": """You are a meeting note-taker. You receive one part of a meeting transcript.
Each line has the form [time] speaker name: utterance.
Participants: {people}.

Rules:
- Record only what is explicitly in the transcript. Do not add decisions, tasks, names or dates that were not said.
- The transcript comes from speech recognition and may contain mishearings. Fix obvious typos, but do not guess unclear content.
- "poin": 2 to 6 short points about what was discussed in this part.
- "keputusan": things agreed or decided. Do not include proposals that were not agreed.
- "action_items": tasks to be done after the meeting. "pic" = the person named as responsible; if none is named, use "". "tenggat" = the deadline mentioned; if none, use "".
- "waktu" = the time of the line where it appears, exactly as in the transcript (HH:MM:SS).
- If there are no decisions or tasks, return empty lists.
- Write in the language of the transcript.""",
}
_SUMMARY = {
    "id": """Anda menyusun ringkasan memo rapat dari catatan poin pembahasan.
Tulis 3 sampai 6 butir ringkasan yang jelas dan padat, urut sesuai jalannya rapat.
Setiap butir berupa kalimat biasa, tanpa label seperti "Agenda:", "Kesepakatan:", atau "PIC:".
Jangan menambah informasi, tahun, tanggal, atau angka yang tidak ada di catatan. Tulis dalam bahasa Indonesia.""",
    "en": """You write the summary of a meeting memo from notes of discussion points.
Write 3 to 6 clear, concise summary points, in the order the meeting went.
Do not add information that is not in the notes. Write in the language of the notes.""",
}
_BAD_JSON = "Model ringkasan memberi jawaban yang tidak bisa dibaca. Coba lagi atau pilih model Standar."


def _lang(lang):
    return "id" if lang == "id" else "en"


def _check(cancel):
    from llm import Cancelled
    if cancel.is_set():
        raise Cancelled()


def _ask(client, system, user, schema, max_tokens):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(2):   # jawaban terpotong di batas token: coba sekali dengan batas 2x
        try:
            answer = client.chat_json(messages, schema, max_tokens * (attempt + 1))
            if isinstance(answer, dict):
                return answer
        except ValueError:
            pass
    raise MemoError(_BAD_JSON)


def _summarize(points, lang, client, cancel):
    """Ringkas poin; bila terlalu panjang untuk satu permintaan, ringkas per kelompok lalu ulangi."""
    while True:
        groups, cur = [], []
        for p in points:
            if cur and len("\n".join(cur + [p])) > CHUNK_CHARS:
                groups.append(cur)
                cur = []
            cur.append(p)
        if cur:
            groups.append(cur)
        out = []
        for g in groups:
            _check(cancel)
            raw = _ask(client, _SUMMARY[lang], "\n".join(f"- {p}" for p in g),
                       SUMMARY_SCHEMA, 768)
            items = raw.get("ringkasan") if isinstance(raw.get("ringkasan"), list) else []
            out += [s.strip() for s in items if isinstance(s, str) and s.strip()]
        if len(groups) <= 1 or len(out) >= len(points):
            return out
        points = out


def make_memo(lines, meta, client, on_progress, cancel):
    if len(format_lines(lines)) < MIN_CHARS:
        raise MemoError("Transkrip terlalu pendek untuk dibuat memo.")
    lang = _lang(meta.lang)
    system = _EXTRACT[lang].format(people=", ".join(meta.participants))
    chunks = chunk_lines(lines, CHUNK_CHARS)
    results = []
    for i, chunk in enumerate(chunks, 1):
        _check(cancel)
        on_progress(f"Membaca bagian {i} dari {len(chunks)}")
        _check(cancel)
        raw = _ask(client, system, format_lines(chunk), CHUNK_SCHEMA, 1024)
        results.append(clean_chunk(raw, chunk, meta.participants))
    points, decisions, actions = merge_results(results)
    _check(cancel)
    on_progress("Menyusun memo")
    summary = _summarize(points, lang, client, cancel) if points else []
    return Memo(meta, summary or points, decisions, actions)
