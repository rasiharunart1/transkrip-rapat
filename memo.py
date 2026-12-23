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
