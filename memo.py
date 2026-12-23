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
    actions = []
    for a in items("action_items"):
        task = _str(a.get("tugas"))
        if not task:
            continue
        pic = _str(a.get("pic"))
        actions.append(ActionItem(task, pic if pic and _pic_ok(pic, chunk, participants) else NO_PIC,
                                  _str(a.get("tenggat")) or "-", stamp(a.get("waktu"))))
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
