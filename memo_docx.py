"""Menulis memo rapat ke dokumen Word (.docx)."""
from pathlib import Path

import docx
from docx.shared import Pt

MONTHS = {
    "id": ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus",
           "September", "Oktober", "November", "Desember"],
    "en": ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"],
}
FOOTER = {
    "id": "Memo ini dibuat otomatis oleh AI dari transkrip. Periksa sebelum dibagikan.",
    "en": "This memo was generated automatically by AI from the transcript. Review before sharing.",
}
TEXT = {
    "id": {"date": "Tanggal", "time": "Waktu", "people": "Peserta", "summary": "Ringkasan",
           "decisions": "Keputusan", "actions": "Action Item",
           "no_decisions": "Tidak ada keputusan yang tercatat.",
           "no_actions": "Tidak ada action item yang tercatat.",
           "cols": ["No", "Tugas", "PIC", "Tenggat", "Waktu"]},
    "en": {"date": "Date", "time": "Time", "people": "Participants", "summary": "Summary",
           "decisions": "Decisions", "actions": "Action Items",
           "no_decisions": "No decisions recorded.", "no_actions": "No action items recorded.",
           "cols": ["No", "Task", "Owner", "Due", "Time"]},
}


def _lang(lang):
    return "id" if lang == "id" else "en"


def build_docx(memo, path):
    lang = _lang(memo.meta.lang)
    t, meta = TEXT[lang], memo.meta
    d = docx.Document()
    d.add_heading(meta.title, 0)
    day = f"{meta.date.day} {MONTHS[lang][meta.date.month - 1]} {meta.date.year}"
    d.add_paragraph(f"{t['date']}: {day}")
    if meta.start:
        d.add_paragraph(f"{t['time']}: {meta.start[:5]}–{meta.end[:5]}")
    d.add_paragraph(f"{t['people']}: {', '.join(meta.participants)}")

    d.add_heading(t["summary"], 1)
    for s in memo.summary:
        d.add_paragraph(s, style="List Bullet")

    d.add_heading(t["decisions"], 1)
    if not memo.decisions:
        d.add_paragraph(t["no_decisions"])
    for dec in memo.decisions:
        text = dec.text if dec.stamp == "-" else f"{dec.text} ({dec.stamp})"
        d.add_paragraph(text, style="List Bullet")

    d.add_heading(t["actions"], 1)
    if not memo.actions:
        d.add_paragraph(t["no_actions"])
    else:
        table = d.add_table(rows=1, cols=5)
        table.style = "Table Grid"
        for cell, name in zip(table.rows[0].cells, t["cols"]):
            cell.text = name
            cell.paragraphs[0].runs[0].bold = True
        for i, a in enumerate(memo.actions, 1):
            for cell, value in zip(table.add_row().cells, (str(i), a.task, a.pic, a.due, a.stamp)):
                cell.text = value

    d.add_paragraph()
    run = d.add_paragraph().add_run(FOOTER[lang])
    run.italic = True
    run.font.size = Pt(9)

    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    d.save(str(tmp))
    tmp.replace(path)
