"""
GUI transkripsi realtime untuk rapat Zoom, Google Meet, dan MS Teams.

Jalankan:
    venv\\Scripts\\python gui.py
"""
import math
import os
import sys
import tempfile
import threading
import time
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QObject, QRect, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QGuiApplication, QIcon, QKeySequence, QPixmap, QShortcut,
                           QTextBlockFormat, QTextCharFormat, QTextCursor, QTextLength,
                           QTextTableFormat, QTextFrameFormat)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QMainWindow, QMessageBox, QProgressBar, QPushButton,
                               QScrollArea, QSizePolicy, QSpinBox, QTabWidget, QTextBrowser,
                               QVBoxLayout, QWidget)

import cuda_libs
from diarize import SpeakerTracker
from engine import Engine, list_devices
import llm
from memo import Line, MemoError, date_from_path, make_meta, parse_transcript
from memo_job import JobRequest, run_job

from paths import ASSETS_DIR, DEFAULT_TRANSCRIPT_DIR

LANGUAGES = [("Indonesia", "id"), ("Inggris", "en"), ("Deteksi otomatis", "auto"),
             ("Jepang", "ja"), ("Mandarin", "zh"), ("Arab", "ar"), ("Belanda", "nl"),
             ("Jerman", "de"), ("Prancis", "fr"), ("Korea", "ko"), ("Spanyol", "es")]
# Diukur pada FLEURS Indonesia di Ryzen 5 3550H: base WER 41% (RTF 0,25), small WER 23% (RTF 0,66).
MODELS = [("tiny", "tiny, paling cepat"), ("base", "base, cepat, kurang akurat"),
          ("small", "small, akurat (disarankan)"), ("medium", "medium (GPU)"),
          ("large-v3", "large-v3, paling akurat (GPU)")]
SETTINGS_VERSION = 4

# Warna diambil dari logo RH PetroGas: hijau tua #00833D (aksen tema terang), hijau muda
# #78C143 (aksen tema gelap), abu-abu kebiruan #4D6571 (netral). Merah hanya untuk rekam/error.
THEMES = {
    "light": dict(bg="#F3F6F5", surface="#FFFFFF", border="#D3DBDD", field="#7F9098",
                  text="#1C272C", text2="#4D6571", disabled="#84929A", accent="#007A39",
                  accent_hover="#00622E", on_accent="#FFFFFF", red="#B3261E",
                  red_soft="#FBEBEA", hover="#E6ECEB", select="#D3EBD9", track="#DCE3E4"),
    "dark": dict(bg="#141A1D", surface="#1B2327", border="#323D43", field="#6B7C85",
                 text="#E6EBEC", text2="#AFBDC4", disabled="#74838B", accent="#78C143",
                 accent_hover="#93D364", on_accent="#0D1A08", red="#FF7B72",
                 red_soft="#3A2225", hover="#273237", select="#2C4A2A", track="#2C373C"),
}

LOGO_CROP = QRect(6, 76, 213, 73)   # bagian logo.png yang berisi gambar, tanpa tepi putih
LOGO_HEIGHT = 40
PANEL_WIDTH = 320
PAGE_MARGIN = 24
ICON_SIZE = QSize(24, 18)    # lebih lebar dari gambarnya: sisa di kanan jadi jarak ke teks
QSS_ICONS = ("down", "up", "check")    # dipakai stylesheet, kanvasnya persegi

_LINE = ('fill="none" stroke="{c}" stroke-width="1.4" '
         'stroke-linecap="round" stroke-linejoin="round"')
# nama -> (peran warna di THEMES, isi SVG pada kisi 16x16)
ICONS = {
    "down": ("text", f'<path d="M3 6l5 5 5-5" {_LINE}/>'),
    "up": ("text", f'<path d="M3 10l5-5 5 5" {_LINE}/>'),
    "check": ("on_accent", '<path d="M3.5 8.5l3 3 6-7" fill="none" stroke="{c}" '
                           'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'),
    "record": ("on_accent", '<circle cx="8" cy="8" r="5" fill="{c}"/>'),
    "stop": ("red", '<rect x="3.5" y="3.5" width="9" height="9" rx="1.5" fill="{c}"/>'),
    "memo": ("text", f'<path d="M9.5 1.5h-6v13h9v-10zM9.5 1.5v3h3M5.5 8h5M5.5 11h5" {_LINE}/>'),
    "open": ("text", f'<path d="M1.5 13V3h4.5l1.5 2h5.5v2M1.5 13l2-6h11l-2 6z" {_LINE}/>'),
    "copy": ("text", f'<path d="M5.5 5.5h8v9h-8zM10.5 5.5v-4h-8v9h3" {_LINE}/>'),
    "save": ("text", f'<path d="M8 1.5v8.5M4.5 6.5L8 10l3.5-3.5M2 11v3.5h12V11" {_LINE}/>'),
    "clear": ("text", f'<path d="M2 4h12M6 4V2h4v2M3.5 4l.7 10.5h7.6L12.5 4M6.7 7v4.5M9.3 7v4.5" '
                      f'{_LINE}/>'),
    "settings": ("text", f'<path d="M1.5 4.5h7M12.5 4.5h2M1.5 11.5h2M7.5 11.5h7" {_LINE}/>'
                         f'<circle cx="10.5" cy="4.5" r="2" {_LINE}/>'
                         f'<circle cx="5.5" cy="11.5" r="2" {_LINE}/>'),
}


def icon_paths(theme, c):
    """Tulis ikon SVG sesuai warna tema, kembalikan path untuk QSS dan QIcon."""
    folder = Path(tempfile.gettempdir()) / "stt_rhea_icons"
    folder.mkdir(exist_ok=True)
    paths = {}
    for name, (role, body) in ICONS.items():
        p = folder / f"{theme}_{name}.svg"
        w, h = (16, 16) if name in QSS_ICONS else (ICON_SIZE.width(), ICON_SIZE.height())
        p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
                     f'viewBox="0 0 {16 * w / h:.2f} 16">{body.format(c=c[role])}</svg>', encoding="utf-8")
        paths[name] = p.as_posix()
    return paths


def stylesheet(c, icons):
    return f"""
    * {{ font-family: "Segoe UI"; font-size: 15px; color: {c['text']}; }}
    QMainWindow, QDialog, #panel, #panelPage {{ background: {c['bg']}; }}
    #topbar {{ background: {c['surface']}; border-bottom: 1px solid {c['border']}; }}
    #actions {{ background: {c['surface']}; }}
    #panel {{ border-left: 1px solid {c['border']}; }}
    QLabel#logo {{ background: #FFFFFF; border-radius: 6px; padding: 4px 8px; }}
    QLabel {{ background: transparent; }}
    QLabel[role="section"] {{ font-size: 16px; font-weight: 600; }}
    QLabel[role="hint"] {{ color: {c['text2']}; }}
    QLabel#recDot {{ background: {c['red']}; border-radius: 6px; }}
    QLabel#recText {{ color: {c['red']}; font-weight: 600; }}
    QLabel#status[error="true"] {{ color: {c['red']}; }}
    QLabel#status, QLabel#pending {{ color: {c['text2']}; }}
    QLabel#pending[lagging="true"] {{ color: {c['text']}; font-weight: 600; }}

    QTextBrowser {{ background: {c['surface']}; border: none;
                   selection-background-color: {c['select']}; selection-color: {c['text']}; }}

    QPushButton {{ background: {c['surface']}; border: 1px solid {c['field']};
                  border-radius: 6px; min-height: 38px; padding: 0 14px; }}
    QPushButton:hover {{ background: {c['hover']}; }}
    QPushButton:checked {{ background: {c['hover']}; }}
    QPushButton:disabled {{ color: {c['disabled']}; border-color: {c['border']}; }}
    QPushButton#primary {{ background: {c['accent']}; border-color: {c['accent']};
                          color: {c['on_accent']}; font-weight: 600; }}
    QPushButton#primary:hover {{ background: {c['accent_hover']}; border-color: {c['accent_hover']}; }}
    QPushButton#stop {{ background: {c['red_soft']}; border-color: {c['red']};
                       color: {c['red']}; font-weight: 600; }}
    QPushButton#stop:disabled {{ color: {c['disabled']}; border-color: {c['border']}; }}
    QPushButton[role="quiet"] {{ background: transparent; border-color: transparent;
                                min-height: 32px; padding: 0 8px; }}
    QPushButton[role="quiet"]:hover {{ background: {c['hover']}; }}
    QPushButton:focus {{ border: 2px solid {c['accent']}; padding: 0 13px; min-height: 36px; }}
    QPushButton[role="quiet"]:focus {{ border-color: {c['accent']}; padding: 0 7px;
                                      min-height: 30px; }}
    QPushButton#primary:focus {{ border-color: {c['text']}; }}
    QPushButton#stop:focus {{ border-color: {c['red']}; }}

    QTabWidget::pane {{ border: none; border-top: 1px solid {c['border']}; }}
    QTabBar {{ background: {c['bg']}; }}
    QTabBar::tab {{ background: transparent; color: {c['text2']}; min-height: 40px;
                   padding: 0 12px; border: none; border-bottom: 3px solid transparent; }}
    QTabBar::tab:hover {{ color: {c['text']}; background: {c['hover']}; }}
    QTabBar::tab:selected {{ color: {c['text']}; font-weight: 600;
                            border-bottom-color: {c['accent']}; }}
    QTabBar::tab:focus {{ background: {c['select']}; }}

    QComboBox, QLineEdit, QAbstractSpinBox {{ background: {c['surface']};
        border: 1px solid {c['field']}; border-radius: 6px; min-height: 36px; padding: 0 8px; }}
    QComboBox:disabled, QLineEdit:disabled, QAbstractSpinBox:disabled {{
        background: {c['bg']}; color: {c['disabled']}; border-color: {c['border']}; }}
    QComboBox:focus, QLineEdit:focus, QAbstractSpinBox:focus {{
        border: 2px solid {c['accent']}; padding: 0 7px; min-height: 34px; }}
    QComboBox::drop-down {{ border: none; width: 32px; }}
    QComboBox::down-arrow {{ image: url({icons['down']}); width: 16px; height: 16px; }}
    QAbstractSpinBox::up-arrow {{ image: url({icons['up']}); width: 14px; height: 14px; }}
    QAbstractSpinBox::down-arrow {{ image: url({icons['down']}); width: 14px; height: 14px; }}
    QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{
        background: {c['hover']}; }}
    QComboBox QAbstractItemView {{ background: {c['surface']}; border: 1px solid {c['border']};
        selection-background-color: {c['select']}; selection-color: {c['text']}; outline: 0; }}
    QComboBox QAbstractItemView::item {{ min-height: 32px; padding: 0 8px; }}
    QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ width: 24px; border: none; }}

    QCheckBox {{ spacing: 8px; min-height: 32px; }}
    QCheckBox::indicator {{ width: 18px; height: 18px; border: 1px solid {c['text2']};
        border-radius: 4px; background: {c['surface']}; }}
    QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']};
        image: url({icons['check']}); }}
    QCheckBox::indicator:focus {{ border: 2px solid {c['text']}; }}
    QCheckBox:disabled {{ color: {c['disabled']}; }}

    QProgressBar {{ background: {c['track']}; border: none; border-radius: 3px; max-height: 6px; }}
    QProgressBar::chunk {{ background: {c['text2']}; border-radius: 3px; }}
    QProgressBar[speech="true"]::chunk {{ background: {c['accent']}; }}

    QStatusBar {{ background: {c['bg']}; border-top: 1px solid {c['border']}; }}
    QStatusBar::item {{ border: none; }}
    QToolTip {{ background: {c['surface']}; color: {c['text']}; border: 1px solid {c['border']};
               padding: 4px 8px; font-size: 15px; }}
    QMenu {{ background: {c['surface']}; border: 1px solid {c['border']}; padding: 4px; }}
    QMenu::item {{ padding: 8px 24px; border-radius: 4px; }}
    QMenu::item:selected {{ background: {c['select']}; }}

    QScrollArea {{ border: none; }}
    QScrollBar:vertical {{ background: transparent; width: 12px; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {c['border']}; border-radius: 4px; min-height: 40px;
        margin: 2px; }}
    QScrollBar::handle:vertical:hover {{ background: {c['text2']}; }}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
        height: 0; background: none; }}
    """


def cuda_available():
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


class Bridge(QObject):
    """Meneruskan callback dari thread latar ke thread GUI."""
    line = Signal(str, str, str)
    status = Signal(str)
    error = Signal(str)
    level = Signal(str, float)
    stopped = Signal()
    pending = Signal(int)
    tuning = Signal(str, float, float, float)
    memo_status = Signal(str)
    memo_download = Signal(str, object, object)   # byte bisa > 2 GB, terlalu besar untuk int Qt
    memo_done = Signal(str)
    memo_failed = Signal(str, bool)               # pesan, dibatalkan
    gpu_download = Signal(str, object, object)
    gpu_done = Signal(str)                        # pesan galat, kosong bila berhasil


class Transcript(QTextBrowser):
    """Transkrip sebagai tabel tiga kolom: jam, pembicara, teks. Rata dan mudah dipindai."""

    def __init__(self, colors):
        super().__init__()
        self.lines = []
        self.names = {}          # kunci pembicara -> nama yang diberikan pengguna
        self.self_labels = {"Saya"}
        self._prev = None
        self.font_px = 18
        self.colors = colors
        self.table = None
        self.setOpenLinks(False)
        self.setFrameShape(QFrame.NoFrame)
        self.document().setDocumentMargin(PAGE_MARGIN)
        # placeholder bawaan Qt hanya menampilkan satu paragraf
        self.empty = QLabel("Belum ada transkrip.\n\n"
                            "Pilih sumber audio di Pengaturan, lalu tekan Mulai (Ctrl+R).\n"
                            "Untuk membuat memo dari rapat lama, tekan Buka transkrip.",
                            self.viewport())
        self.empty.setProperty("role", "hint")
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.empty.setAttribute(Qt.WA_TransparentForMouseEvents)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        m = PAGE_MARGIN
        self.empty.setGeometry(self.viewport().rect().adjusted(m, m, -m, -m))

    def set_style(self, colors=None, font_px=None):
        if colors:
            self.colors = colors
        if font_px:
            self.font_px = font_px
        self.rebuild()

    def rebuild(self):
        self.clear()
        self.table = None
        self._prev = None
        self.empty.setVisible(not self.lines)
        f = QFont("Segoe UI")
        f.setPixelSize(self.font_px)
        self.document().setDefaultFont(f)
        for item in self.lines:
            self._append(*item)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    def add_line(self, stamp, label, text):
        bar = self.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 8
        self.lines.append((stamp, label, text))
        self.empty.hide()
        self._append(stamp, label, text)
        if at_bottom:
            bar.setValue(bar.maximum())

    def clear_lines(self):
        self.lines = []
        self.rebuild()

    def display(self, key):
        return self.names.get(key) or key

    def plain_text(self, lines=None):
        lines = self.lines if lines is None else lines
        return "\n".join(f"[{s}] {self.display(k)}: {t}" for s, k, t in lines)

    def _append(self, stamp, label, text):
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.End)
        px = self.font_px
        if self.table is None:
            fmt = QTextTableFormat()
            fmt.setBorder(0)
            fmt.setBorderStyle(QTextFrameFormat.BorderStyle_None)
            fmt.setCellSpacing(0)
            fmt.setCellPadding(px * 0.45)
            fmt.setWidth(QTextLength(QTextLength.PercentageLength, 100))
            fmt.setColumnWidthConstraints([
                QTextLength(QTextLength.FixedLength, px * 5.2),
                QTextLength(QTextLength.FixedLength, px * 8),
                QTextLength(QTextLength.VariableLength, 0)])
            self.table = cursor.insertTable(1, 3, fmt)
            row = 0
        else:
            self.table.appendRows(1)
            row = self.table.rows() - 1

        block = QTextBlockFormat()
        block.setLineHeight(150, QTextBlockFormat.ProportionalHeight.value)

        def put(col, value, color, bold=False, tabular=False):
            cell = self.table.cellAt(row, col)
            c = cell.firstCursorPosition()
            c.setBlockFormat(block)
            ch = QTextCharFormat()
            ch.setForeground(QColor(color))
            f = QFont("Segoe UI")
            f.setPixelSize(px)
            if bold:
                f.setWeight(QFont.DemiBold)
            if tabular and hasattr(QFont, "setFeature"):
                f.setFeature(QFont.Tag("tnum"), 1)  # angka selebar sama agar kolom jam rata
            ch.setFont(f)
            c.insertText(value, ch)

        put(0, stamp, self.colors["text2"], tabular=True)
        # nama hanya ditulis saat pembicara berganti, agar pergantian giliran mudah dipindai
        if label != self._prev:
            color = self.colors["text"] if label in self.self_labels else self.colors["accent"]
            put(1, self.display(label), color, bold=True)
        self._prev = label
        put(2, text, self.colors["text"])


def section(text):
    lbl = QLabel(text)
    lbl.setProperty("role", "section")
    return lbl


def field_label(text, buddy):
    lbl = QLabel(text)
    lbl.setBuddy(buddy)
    return lbl


def add_field(lay, text, widget):
    """Label dan isian yang berdekatan, supaya jelas label itu milik isian yang mana."""
    box = QVBoxLayout()
    box.setSpacing(4)
    box.addWidget(field_label(text, widget))
    box.addWidget(widget)
    lay.addLayout(box)
    return box


def hint_label(text=""):
    lbl = QLabel(text)
    lbl.setProperty("role", "hint")
    lbl.setWordWrap(True)
    return lbl


def compact_combo():
    combo = QComboBox()
    combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(8)
    combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return combo


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("STT-RHEA", "Transkrip")
        self.theme = self.settings.value("theme", "dark")
        self.engine = None
        self.started_at = None
        self.output_path = None
        self.file_lines = []      # baris sesi rekam ini, untuk menulis ulang file saat nama diganti
        self.tracker = SpeakerTracker()
        self.name_edits = {}      # kunci pembicara -> QLineEdit
        self.rename_timer = QTimer(self, singleShot=True, interval=300,
                                   timeout=self.apply_names)
        self.loopbacks, self.inputs = [], []
        self.loaded_path = None   # file transkrip yang dibuka lewat "Buka transkrip…"
        self.memo_thread = None
        self.memo_cancel = None
        self.gpu_thread = None    # unduhan pustaka CUDA
        self.gpu_cancel = None

        self.setWindowTitle("Transkrip Rapat")
        self.resize(1100, 700)
        self.setMinimumSize(900, 600)

        self.bridge = Bridge()
        self.bridge.line.connect(self.on_line)
        self.bridge.status.connect(lambda t: self.set_status(t))
        self.bridge.error.connect(lambda t: self.set_status(t, error=True))
        self.bridge.level.connect(self.on_level)
        self.bridge.stopped.connect(self.on_stopped)
        self.bridge.pending.connect(self.on_pending)
        self.bridge.tuning.connect(self.on_tuning)
        self.bridge.memo_status.connect(lambda t: self.set_status(t))
        self.bridge.memo_download.connect(self.on_memo_download)
        self.bridge.memo_done.connect(self.on_memo_done)
        self.bridge.memo_failed.connect(self.on_memo_failed)
        self.bridge.gpu_download.connect(self.on_gpu_download)
        self.bridge.gpu_done.connect(self.on_gpu_done)
        self.live_tuning = {}     # label -> (jeda, potongan maks, ambang) dari mode otomatis

        self.icon_buttons = []    # (tombol, nama ikon), diwarnai ulang saat tema berganti
        self.transcript = Transcript(THEMES[self.theme])

        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_topbar())
        body = QHBoxLayout()
        body.setSpacing(0)
        main = QVBoxLayout()
        main.setSpacing(0)
        main.addWidget(self._build_actions())
        main.addWidget(self.transcript, 1)
        body.addLayout(main, 1)
        self.panel = self._build_panel()
        body.addWidget(self.panel)
        outer.addLayout(body, 1)
        self.setCentralWidget(root)
        self._build_statusbar()

        self.timer = QTimer(self, interval=500, timeout=self.tick)
        QShortcut(QKeySequence.ZoomIn, self, lambda: self.font_spin.stepBy(1))
        QShortcut(QKeySequence("Ctrl+="), self, lambda: self.font_spin.stepBy(1))
        QShortcut(QKeySequence.ZoomOut, self, lambda: self.font_spin.stepBy(-1))

        self.load_settings()
        self.refresh_devices()
        self.apply_theme()
        self._sync_memo_btn()
        self.transcript.setFocus()

    # ---------- tata letak ----------
    def _icon_button(self, text, icon, tip, slot=None, quiet=False):
        btn = QPushButton(text)
        btn.setIconSize(ICON_SIZE)
        btn.setToolTip(tip)
        if quiet:
            btn.setProperty("role", "quiet")
        if slot:
            btn.clicked.connect(slot)
        self.icon_buttons.append((btn, icon))
        return btn

    def _build_logo(self):
        logo = QLabel(objectName="logo")
        logo.setAccessibleName("RH PetroGas")
        source = QPixmap(str(ASSETS_DIR / "logo.png"))
        if source.isNull():
            logo.setText("RH PetroGas")
            return logo
        ratio = self.devicePixelRatioF()
        pix = source.copy(LOGO_CROP).scaledToHeight(round(LOGO_HEIGHT * ratio),
                                                   Qt.SmoothTransformation)
        pix.setDevicePixelRatio(ratio)
        logo.setPixmap(pix)
        return logo

    def _build_topbar(self):
        bar = QWidget(objectName="topbar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 8, 16, 8)
        lay.setSpacing(8)
        lay.addWidget(self._build_logo())
        lay.addSpacing(8)

        self.start_btn = QPushButton()
        self.start_btn.setIconSize(ICON_SIZE)
        self.start_btn.setToolTip("Mulai atau hentikan rekaman (Ctrl+R)")
        self.start_btn.setMinimumWidth(128)
        self.start_btn.clicked.connect(self.toggle_recording)
        lay.addWidget(self.start_btn)

        lay.addSpacing(8)
        self.rec_dot = QLabel(objectName="recDot")
        self.rec_dot.setFixedSize(12, 12)
        self.rec_text = QLabel(objectName="recText")
        self.rec_dot.hide()
        self.rec_text.hide()
        lay.addWidget(self.rec_dot)
        lay.addWidget(self.rec_text)
        lay.addStretch(1)

        self.memo_btn = self._icon_button("Buat Memo", "memo",
                                          "Buat memo rapat Word dari transkrip", self.memo_clicked)
        self.panel_btn = self._icon_button("Pengaturan", "settings",
                                           "Tampilkan atau sembunyikan pengaturan (Ctrl+,)")
        self.panel_btn.setCheckable(True)
        self.panel_btn.setChecked(True)
        self.panel_btn.setShortcut("Ctrl+,")
        self.panel_btn.toggled.connect(lambda on: self.panel.setVisible(on))
        lay.addWidget(self.memo_btn)
        lay.addWidget(self.panel_btn)
        return bar

    def _build_actions(self):
        """Aksi untuk isi transkrip, tepat di atas transkripnya."""
        bar = QWidget(objectName="actions")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 8, 16, 0)
        lay.setSpacing(4)
        self.open_btn = self._icon_button(
            "Buka transkrip…", "open",
            "Buka file transkrip .txt lama, misalnya untuk dibuat memonya",
            self.open_transcript, quiet=True)
        copy_btn = self._icon_button("Salin", "copy", "Salin seluruh transkrip ke clipboard",
                                     self.copy_all, quiet=True)
        save_btn = self._icon_button("Simpan sebagai", "save", "Simpan transkrip ke file .txt lain",
                                     self.save_as, quiet=True)
        self.clear_btn = self._icon_button(
            "Bersihkan", "clear", "Bersihkan tampilan dan daftar pembicara. "
            "File yang sudah tersimpan tidak terhapus.", self.clear_all, quiet=True)
        for b in (self.open_btn, copy_btn, save_btn, self.clear_btn):
            lay.addWidget(b)
        lay.addStretch(1)
        return bar

    def _set_start_state(self, recording):
        """Tombol utama: hijau "Mulai" saat diam, merah "Berhenti" saat merekam."""
        self.start_btn.setText("Berhenti" if recording else "Mulai")
        self.start_btn.setShortcut("Ctrl+R")     # setText menghapus pintasan
        self.start_btn.setObjectName("stop" if recording else "primary")
        self.start_btn.setIcon(QIcon(self.icons["stop" if recording else "record"]))
        self.start_btn.setStyle(self.start_btn.style())

    def _panel_page(self, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page = QWidget(objectName="panelPage")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 16, 16, 24)
        lay.setSpacing(12)
        scroll.setWidget(page)
        self.tabs.addTab(scroll, title)
        return lay

    def _build_panel(self):
        panel = QWidget(objectName="panel")
        panel.setAttribute(Qt.WA_StyledBackground)
        panel.setFixedWidth(PANEL_WIDTH)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(1, 0, 0, 0)     # sisakan garis tepi kiri
        self.tabs = QTabWidget(documentMode=True)
        self.tabs.tabBar().setDrawBase(False)
        outer.addWidget(self.tabs)
        lay = self._panel_page("Rapat")

        # Sumber audio
        lay.addWidget(section("Sumber audio"))
        self.source_combo = compact_combo()
        box = add_field(lay, "Sumber utama", self.source_combo)
        box.addWidget(hint_label("Pilih Audio Windows di perangkat tempat suara Zoom, Meet, "
                                 "atau Teams terdengar."))
        self.source_label = QLineEdit()
        add_field(lay, "Nama pembicara", self.source_label)

        self.mic_combo = compact_combo()
        add_field(lay, "Mikrofon Anda", self.mic_combo)
        self.mic_label = QLineEdit()
        add_field(lay, "Nama Anda", self.mic_label)
        self.refresh_btn = QPushButton("Muat ulang perangkat")
        self.refresh_btn.clicked.connect(self.refresh_devices)
        lay.addWidget(self.refresh_btn)

        # Pembicara
        lay.addSpacing(12)
        lay.addWidget(section("Pembicara"))
        self.diarize_check = QCheckBox("Bedakan pembicara")
        self.diarize_check.setToolTip("Kenali suara yang berbeda di sumber utama dan beri "
                                      "label Pembicara 1, 2, dan seterusnya")
        self.diarize_check.toggled.connect(self._sync_diarize)
        lay.addWidget(self.diarize_check)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.spk_spin = QDoubleSpinBox(decimals=2, minimum=0.30, maximum=0.80, singleStep=0.05)
        self.spk_spin.setToolTip("Lebih tinggi: suara yang agak berbeda dianggap orang lain. "
                                 "Lebih rendah: lebih jarang membuat pembicara baru.")
        self.spk_label = field_label("Kepekaan", self.spk_spin)
        row.addWidget(self.spk_label, 1)
        row.addWidget(self.spk_spin)
        lay.addLayout(row)
        self.names_box = QVBoxLayout()
        self.names_box.setSpacing(8)
        lay.addLayout(self.names_box)
        self.names_hint = hint_label("Pembicara yang terdeteksi muncul di sini "
                                     "dan bisa diberi nama.")
        lay.addWidget(self.names_hint)

        # Transkripsi
        lay.addStretch(1)
        lay = self._panel_page("Transkripsi")
        self.lang_combo = compact_combo()
        for name, code in LANGUAGES:
            self.lang_combo.addItem(name, code)
        add_field(lay, "Bahasa", self.lang_combo)
        self.model_combo = compact_combo()
        for code, name in MODELS:
            self.model_combo.addItem(name, code)
        add_field(lay, "Model", self.model_combo)
        self.device_combo = compact_combo()
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("GPU NVIDIA (CUDA)", "cuda")
        box = add_field(lay, "Prosesor transkrip", self.device_combo)
        self.gpu_hint = hint_label()
        self.gpu_btn = QPushButton()
        self.gpu_btn.clicked.connect(self.gpu_clicked)
        box.addWidget(self.gpu_hint)
        box.addWidget(self.gpu_btn)
        self.device_combo.currentIndexChanged.connect(lambda _: self._sync_gpu())

        self.auto_check = QCheckBox("Atur jeda dan ambang otomatis")
        self.auto_check.setToolTip(
            "Jeda baris menyesuaikan kebiasaan jeda pembicara dan memendek saat kalimat sudah "
            "panjang. Ambang hening diukur dari derau latar. Potongan maks. mengikuti jendela "
            "segmentasi pembicara (10 dtk).")
        self.auto_check.toggled.connect(lambda _: self._sync_auto())
        lay.addWidget(self.auto_check)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.pause_spin = QDoubleSpinBox(decimals=1, minimum=0.3, maximum=3.0, singleStep=0.1,
                                         suffix=" dtk")
        self.pause_spin.setToolTip("Lama hening sebelum satu baris transkrip dikirim")
        self.chunk_spin = QSpinBox(minimum=5, maximum=30, suffix=" dtk")
        self.chunk_spin.setToolTip("Panjang maksimum satu potongan audio")
        self.thresh_spin = QDoubleSpinBox(decimals=3, minimum=0.001, maximum=0.03,
                                          singleStep=0.001)
        self.thresh_spin.setToolTip("Volume di bawah nilai ini dianggap hening dan tidak "
                                    "ditranskrip. Bilah level abu-abu berarti di bawah ambang.")
        for r, (text, w) in enumerate((("Jeda baris", self.pause_spin),
                                       ("Potongan maks.", self.chunk_spin),
                                       ("Ambang hening", self.thresh_spin))):
            grid.addWidget(field_label(text, w), r, 0)
            grid.addWidget(w, r, 1)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        self.auto_hint = hint_label()
        lay.addWidget(self.auto_hint)

        # File
        lay.addStretch(1)
        lay = self._panel_page("Umum")
        lay.addWidget(section("File"))
        self.autosave = QCheckBox("Simpan otomatis ke .txt")
        lay.addWidget(self.autosave)
        self.folder_edit = QLineEdit()
        self.folder_edit.setReadOnly(True)
        add_field(lay, "Folder", self.folder_edit)
        row = QHBoxLayout()
        row.setSpacing(8)
        pick = QPushButton("Pilih folder")
        pick.clicked.connect(self.pick_folder)
        open_btn = QPushButton("Buka")
        open_btn.clicked.connect(lambda: os.startfile(self.folder_edit.text())
                                 if os.path.isdir(self.folder_edit.text()) else None)
        row.addWidget(pick, 1)
        row.addWidget(open_btn)
        lay.addLayout(row)

        # Memo AI
        lay.addSpacing(12)
        lay.addWidget(section("Memo AI"))
        self.memo_model_combo = compact_combo()
        for text, key in (("Otomatis", "auto"), ("Standar, 3B (lebih akurat, ~2 GB)", "standard"),
                          ("Ringan, 1.5B (lebih cepat, ~1 GB)", "light")):
            self.memo_model_combo.addItem(text, key)
        self.memo_model_combo.setToolTip("Otomatis: Standar bila memakai GPU, Ringan bila CPU")
        add_field(lay, "Model ringkasan", self.memo_model_combo)
        self.memo_device_combo = compact_combo()
        for text, key in (("Otomatis", "auto"), ("GPU (Vulkan)", "gpu"), ("CPU", "cpu")):
            self.memo_device_combo.addItem(text, key)
        self.memo_device_combo.setToolTip("Otomatis: GPU bila ada, pindah ke CPU bila GPU gagal")
        add_field(lay, "Prosesor ringkasan", self.memo_device_combo)

        # Tampilan
        lay.addSpacing(12)
        lay.addWidget(section("Tampilan"))
        grid2 = QGridLayout()
        grid2.setHorizontalSpacing(8)
        grid2.setVerticalSpacing(8)
        self.font_spin = QSpinBox(minimum=16, maximum=32, suffix=" px")
        self.font_spin.setToolTip("Ukuran teks transkrip (Ctrl + / Ctrl -)")
        self.font_spin.valueChanged.connect(lambda v: self.transcript.set_style(font_px=v))
        self.theme_combo = QComboBox()
        self.theme_combo.addItem("Gelap", "dark")
        self.theme_combo.addItem("Terang", "light")
        self.theme_combo.currentIndexChanged.connect(self.change_theme)
        grid2.addWidget(field_label("Ukuran teks", self.font_spin), 0, 0)
        grid2.addWidget(self.font_spin, 0, 1)
        grid2.addWidget(field_label("Tema", self.theme_combo), 1, 0)
        grid2.addWidget(self.theme_combo, 1, 1)
        grid2.setColumnStretch(1, 1)
        lay.addLayout(grid2)
        lay.addStretch(1)

        self.locked_widgets = [self.diarize_check, self.spk_spin, self.clear_btn,
                               self.source_combo, self.source_label, self.mic_combo,
                               self.mic_label, self.refresh_btn, self.lang_combo,
                               self.model_combo, self.device_combo, self.pause_spin,
                               self.chunk_spin, self.thresh_spin, self.autosave, pick,
                               self.auto_check]
        return panel

    def _build_statusbar(self):
        sb = self.statusBar()
        sb.setSizeGripEnabled(False)
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(16, 4, 16, 4)
        lay.setSpacing(8)
        self.status = QLabel("Siap", objectName="status")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.status, 1)
        self.pending = QLabel(objectName="pending")
        lay.addWidget(self.pending)
        lay.addSpacing(8)
        self.levels = {}
        self.level_box = QHBoxLayout()
        self.level_box.setSpacing(8)
        lay.addLayout(self.level_box)
        sb.addWidget(box, 1)

    # ---------- pengaturan ----------
    def load_settings(self):
        s = self.settings
        version = int(s.value("version", 1))
        if version < 2:
            # default lama (small, potongan 15 dtk) terlalu lambat untuk CPU laptop
            s.setValue("model", "base")
            s.setValue("max_chunk", 8)
        if version < 3 and float(s.value("threshold", 0.005)) > 0.03:
            # ambang setinggi ini membuat ucapan normal dianggap hening
            s.setValue("threshold", 0.005)
        if version < 4:
            s.setValue("speaker_threshold", 0.6)   # 0,5 terlalu longgar untuk suara rapat nyata
        s.setValue("version", SETTINGS_VERSION)
        self.source_label.setText(s.value("source_label", "Peserta"))
        self.mic_label.setText(s.value("mic_label", "Saya"))
        self._select(self.lang_combo, s.value("lang", "id"))
        self._select(self.model_combo, s.value("model", "base"))
        self._select(self.device_combo, s.value("device", "cpu"))
        if not cuda_available():
            # tanpa GPU NVIDIA, pilihan CUDA hanya akan gagal saat memuat model
            self.device_combo.model().item(1).setEnabled(False)
            self.device_combo.setItemData(1, "Tidak ada GPU NVIDIA yang terdeteksi",
                                          Qt.ToolTipRole)
            self._select(self.device_combo, "cpu")
        self.pause_spin.setValue(float(s.value("pause", 0.8)))
        self.chunk_spin.setValue(int(s.value("max_chunk", 8)))
        self.thresh_spin.setValue(float(s.value("threshold", 0.005)))
        self.autosave.setChecked(s.value("autosave", "true") == "true")
        self.folder_edit.setText(s.value("folder", str(DEFAULT_TRANSCRIPT_DIR)))
        self.font_spin.setValue(int(s.value("font_px", 18)))
        self._select(self.theme_combo, self.theme)
        self.diarize_check.setChecked(s.value("diarize", "true") == "true")
        self.spk_spin.setValue(float(s.value("speaker_threshold", 0.6)))
        self.auto_check.setChecked(s.value("auto_tune", "true") == "true")
        self._select(self.memo_model_combo, s.value("memo_model", "auto"))
        self._select(self.memo_device_combo, s.value("memo_device", "auto"))
        self._sync_diarize()
        self._sync_auto()
        self._sync_gpu()

    def save_settings(self):
        s = self.settings
        s.setValue("source_label", self.source_label.text())
        s.setValue("mic_label", self.mic_label.text())
        s.setValue("lang", self.lang_combo.currentData())
        s.setValue("model", self.model_combo.currentData())
        s.setValue("device", self.device_combo.currentData())
        s.setValue("pause", self.pause_spin.value())
        s.setValue("max_chunk", self.chunk_spin.value())
        s.setValue("threshold", self.thresh_spin.value())
        s.setValue("autosave", "true" if self.autosave.isChecked() else "false")
        s.setValue("folder", self.folder_edit.text())
        s.setValue("font_px", self.font_spin.value())
        s.setValue("theme", self.theme)
        s.setValue("diarize", "true" if self.diarize_check.isChecked() else "false")
        s.setValue("speaker_threshold", self.spk_spin.value())
        s.setValue("auto_tune", "true" if self.auto_check.isChecked() else "false")
        s.setValue("source_name", self.source_combo.currentText())
        s.setValue("mic_name", self.mic_combo.currentText())
        s.setValue("memo_model", self.memo_model_combo.currentData())
        s.setValue("memo_device", self.memo_device_combo.currentData())

    @staticmethod
    def _select(combo, data):
        i = combo.findData(data)
        if i >= 0:
            combo.setCurrentIndex(i)

    def refresh_devices(self):
        try:
            self.loopbacks, self.inputs = list_devices()
        except Exception as e:
            self.set_status(f"Gagal membaca perangkat audio: {e}", error=True)
            return
        prev_src = self.source_combo.currentText() or self.settings.value("source_name", "")
        prev_mic = self.mic_combo.currentText() or self.settings.value("mic_name", "")
        self.source_combo.clear()
        for d in self.loopbacks + self.inputs:
            self.source_combo.addItem(d.display, d)
            self.source_combo.setItemData(self.source_combo.count() - 1, d.display, Qt.ToolTipRole)
        self.mic_combo.clear()
        self.mic_combo.addItem("Tidak dipakai", None)
        for d in self.inputs:
            self.mic_combo.addItem(d.display, d)
            self.mic_combo.setItemData(self.mic_combo.count() - 1, d.display, Qt.ToolTipRole)
        for combo, prev in ((self.source_combo, prev_src), (self.mic_combo, prev_mic)):
            i = combo.findText(prev)
            if i >= 0:
                combo.setCurrentIndex(i)
            combo.view().setMinimumWidth(420)
        if not self.loopbacks and not self.inputs:
            self.set_status("Tidak ada perangkat audio WASAPI yang ditemukan.", error=True)

    def pick_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Pilih folder transkrip",
                                                  self.folder_edit.text())
        if folder:
            self.folder_edit.setText(folder)

    # ---------- tema ----------
    def change_theme(self):
        self.theme = self.theme_combo.currentData()
        self.apply_theme()

    def apply_theme(self):
        c = THEMES[self.theme]
        self.icons = icon_paths(self.theme, c)
        self.setStyleSheet(stylesheet(c, self.icons))
        for btn, name in self.icon_buttons:
            btn.setIcon(QIcon(self.icons[name]))
        self._set_start_state(bool(self.engine and self.engine.running))
        self.transcript.set_style(colors=c, font_px=self.font_spin.value())

    # ---------- rekam ----------
    def toggle_recording(self):
        if self.engine and self.engine.running:
            self.engine.stop()
            self.start_btn.setEnabled(False)
            self.start_btn.setText("Menghentikan")
            return
        if self.memo_running():
            if QMessageBox.question(self, "Transkrip Rapat",
                                    "Batalkan pembuatan memo dan mulai merekam?") \
                    != QMessageBox.Yes:
                return
            self.stop_memo()

        src = self.source_combo.currentData()
        if src is None:
            self.set_status("Pilih sumber audio terlebih dahulu.", error=True)
            return
        sources = [(self.source_label.text().strip() or "Peserta", src)]
        mic = self.mic_combo.currentData()
        if mic is not None:
            if mic.index == src.index:
                self.set_status("Mikrofon sama dengan sumber utama. Pilih perangkat lain.",
                                error=True)
                return
            mic_name = self.mic_label.text().strip() or "Saya"
            if mic_name == sources[0][0]:
                mic_name += " (mic)"
            sources.append((mic_name, mic))

        self.output_path = None
        if self.autosave.isChecked():
            folder = Path(self.folder_edit.text())
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                self.set_status(f"Folder tidak bisa dibuat: {e}", error=True)
                return
            self.output_path = str(folder / f"transkrip_{datetime.now():%Y%m%d_%H%M%S}.txt")

        cfg = SimpleNamespace(model=self.model_combo.currentData(),
                              lang=self.lang_combo.currentData(),
                              device=self.device_combo.currentData(),
                              pause=self.pause_spin.value(), max_chunk=self.chunk_spin.value(),
                              threshold=self.thresh_spin.value(), beam=1,
                              auto=self.auto_check.isChecked())
        tracker = None
        if self.diarize_check.isChecked():
            tracker = self.tracker
            tracker.threshold = self.spk_spin.value()
        self.file_lines = []
        self.transcript.self_labels = {label for label, _ in sources[1:]}
        b = self.bridge
        self.engine = Engine(sources, cfg, b.line.emit, b.status.emit, b.error.emit,
                             b.level.emit, b.stopped.emit, b.pending.emit, tracker=tracker,
                             on_tuning=b.tuning.emit)
        self.live_tuning = {}
        self._setup_levels([label for label, _ in sources])
        self.save_settings()
        for w in self.locked_widgets:
            w.setEnabled(False)
        self.loaded_path = None
        self._set_start_state(True)
        self.set_status("Menyiapkan")
        self._sync_memo_btn(recording=True)
        self.engine.start()

    def _setup_levels(self, labels):
        while self.level_box.count():
            item = self.level_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.levels = {}
        for label in labels:
            name = QLabel(label)
            name.setProperty("role", "hint")
            name.setMaximumWidth(96)
            name.setToolTip(label)
            bar = QProgressBar(maximum=100, textVisible=False)
            bar.setFixedWidth(96)
            bar.setToolTip(f"Level suara {label}")
            self.level_box.addWidget(name)
            self.level_box.addWidget(bar)
            self.levels[label] = bar

    def on_level(self, label, rms):
        bar = self.levels.get(label)
        if bar:
            # skala logaritmik: -60 dB .. 0 dB
            db = 20 * math.log10(max(rms, 1e-6))
            bar.setValue(int(max(0, min(100, (db + 60) / 60 * 100))))
            thresh = self.thresh_spin.value()
            if self.auto_check.isChecked() and label in self.live_tuning:
                thresh = self.live_tuning[label][2]
            speech = rms >= thresh
            if bar.property("speech") != speech:
                bar.setProperty("speech", speech)
                bar.setStyle(bar.style())

    def on_tuning(self, label, pause, max_chunk, threshold):
        self.live_tuning[label] = (pause, max_chunk, threshold)
        if self.auto_check.isChecked():
            self._show_tuning()

    def _show_tuning(self):
        if not self.auto_check.isChecked():
            self.auto_hint.hide()
            return
        if not self.live_tuning:
            text = "Nilai disesuaikan dari audio saat merekam."
        else:
            fmt = lambda v, d: f"{v:.{d}f}".replace(".", ",")
            text = "\n".join(
                f"{label}: jeda {fmt(p, 1)} dtk · potongan {fmt(c, 1)} dtk · ambang {fmt(t, 3)}"
                for label, (p, c, t) in self.live_tuning.items())
        self.auto_hint.setText(text)
        self.auto_hint.show()

    def _sync_auto(self, recording=None):
        auto = self.auto_check.isChecked()
        if recording is None:
            recording = bool(self.engine and self.engine.running)
        for w in (self.pause_spin, self.chunk_spin, self.thresh_spin):
            w.setEnabled(not auto and not recording)
        self._show_tuning()

    def on_pending(self, n):
        # antrean beberapa potongan wajar: potongan yang menunggu digabung dan diproses sekaligus
        lagging = n > 8
        if n == 0:
            text = ""
        elif lagging:
            text = f"Tertinggal {n} potongan, coba model lebih kecil"
        else:
            text = f"Memproses {n} potongan"
        self.pending.setText(text)
        self.pending.setToolTip("Matikan mikrofon bila tidak perlu, atau pilih model lebih kecil."
                                if lagging else "")
        if self.pending.property("lagging") != lagging:
            self.pending.setProperty("lagging", lagging)
            self.pending.setStyle(self.pending.style())

    def on_line(self, stamp, label, text):
        self.transcript.add_line(stamp, label, text)
        if label.startswith("Pembicara ") and label not in self.name_edits:
            self._add_speaker(label)
        self.file_lines.append((stamp, label, text))
        if self.output_path:
            try:
                with open(self.output_path, "a", encoding="utf-8") as f:
                    f.write(f"[{stamp}] {self.transcript.display(label)}: {text}\n")
            except OSError as e:
                self.set_status(f"Tidak bisa menulis file: {e}", error=True)

    # ---------- pembicara ----------
    def _sync_diarize(self):
        on = self.diarize_check.isChecked()
        self.spk_label.setVisible(on)
        self.spk_spin.setVisible(on)
        self.source_label.setEnabled(not on)
        self.source_label.setToolTip("Tidak dipakai saat pembicara dibedakan" if on else "")

    def _add_speaker(self, key):
        edit = QLineEdit()
        edit.setPlaceholderText("Nama")
        edit.textEdited.connect(self.rename_timer.start)
        row = QHBoxLayout()
        row.setSpacing(8)
        lbl = field_label(key, edit)
        lbl.setFixedWidth(104)
        row.addWidget(lbl)
        row.addWidget(edit, 1)
        self.names_box.addLayout(row)
        self.name_edits[key] = edit
        self.names_hint.hide()

    def apply_names(self):
        self.transcript.names = {k: e.text().strip() for k, e in self.name_edits.items()
                                 if e.text().strip()}
        self.transcript.rebuild()
        if self.output_path and self.file_lines:
            try:
                Path(self.output_path).write_text(
                    self.transcript.plain_text(self.file_lines) + "\n", encoding="utf-8")
            except OSError as e:
                self.set_status(f"Tidak bisa menulis file: {e}", error=True)

    def clear_all(self):
        self.transcript.clear_lines()
        self.tracker.reset()
        self.file_lines, self.output_path = [], None
        while self.names_box.count():
            row = self.names_box.takeAt(0).layout()
            while row.count():
                row.takeAt(0).widget().deleteLater()
        self.name_edits = {}
        self.transcript.names = {}
        self.names_hint.show()
        self.loaded_path = None
        self._sync_memo_btn()

    def set_status(self, text, error=False):
        if text == "Merekam" and self.started_at is None:
            self.started_at = time.time()
            self.rec_dot.show()
            self.rec_text.show()
            self.timer.start()
            self.tick()
            text = "Merekam" + (f" ke {self.output_path}" if self.output_path else "")
            if self.engine and self.engine.note:      # mis. GPU gagal, memakai CPU
                text = f"{self.engine.note}. {text}"
        self.status.setText(text)
        self.status.setToolTip(text)
        self.status.setProperty("error", "true" if error else "false")
        self.status.setStyle(self.status.style())

    def tick(self):
        if self.started_at:
            s = int(time.time() - self.started_at)
            self.rec_text.setText(f"Merekam {s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}")

    def on_stopped(self):
        self.timer.stop()
        self.started_at = None
        self.rec_dot.hide()
        self.rec_text.hide()
        for w in self.locked_widgets:
            w.setEnabled(True)
        self._sync_diarize()
        self._sync_auto(recording=False)
        for bar in self.levels.values():
            bar.setValue(0)
        self.start_btn.setEnabled(True)
        self._set_start_state(False)
        if self.status.property("error") != "true":
            self.set_status("Selesai" + (f". File: {self.output_path}" if self.output_path else ""))
        self._sync_memo_btn(recording=False)

    # ---------- aksi ----------
    def copy_all(self):
        QGuiApplication.clipboard().setText(self.transcript.plain_text())
        self.set_status(f"{len(self.transcript.lines)} baris disalin")

    def save_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Simpan transkrip",
            str(Path(self.folder_edit.text()) / f"transkrip_{datetime.now():%Y%m%d_%H%M}.txt"),
            "Teks (*.txt)")
        if path:
            try:
                Path(path).write_text(self.transcript.plain_text() + "\n", encoding="utf-8")
                self.set_status(f"Tersimpan: {path}")
            except OSError as e:
                self.set_status(f"Gagal menyimpan: {e}", error=True)

    # ---------- pustaka GPU ----------
    def gpu_downloading(self):
        return self.gpu_thread is not None and self.gpu_thread.is_alive()

    def _sync_gpu(self, message=""):
        """Tombol unduh hanya muncul bila GPU dipilih dan pustakanya belum ada."""
        busy = self.gpu_downloading()
        missing = self.device_combo.currentData() == "cuda" and not cuda_libs.is_ready()
        if not message and missing:
            message = ("Perlu pustaka NVIDIA sekali saja. Selama belum ada, "
                       "transkripsi memakai CPU.")
        self.gpu_hint.setText(message)
        self.gpu_hint.setVisible(busy or bool(message))
        self.gpu_btn.setText("Batalkan unduhan" if busy else
                             f"Unduh pustaka GPU ({cuda_libs.DOWNLOAD_MB / 1000:.1f} GB)"
                             .replace(".", ","))
        self.gpu_btn.setEnabled(True)
        self.gpu_btn.setVisible(busy or missing)

    def gpu_clicked(self):
        if self.gpu_downloading():
            self.gpu_cancel.set()
            self.gpu_btn.setEnabled(False)
            return
        self.gpu_cancel = threading.Event()
        self.gpu_thread = threading.Thread(target=self._run_gpu_install, args=(self.gpu_cancel,),
                                           daemon=True)
        self.gpu_thread.start()
        self._sync_gpu("Menyiapkan unduhan")

    def _run_gpu_install(self, cancel):
        try:
            cuda_libs.install(self.bridge.gpu_download.emit, cancel)
            self.bridge.gpu_done.emit("")
        except llm.Cancelled:
            self.bridge.gpu_done.emit("Unduhan dibatalkan.")
        except Exception as e:
            self.bridge.gpu_done.emit(str(e))

    def on_gpu_download(self, name, done, total):
        if total and done >= total:
            self.gpu_hint.setText(f"Memasang {name}")
        else:
            self.gpu_hint.setText(f"Mengunduh {name}: {done * 100 // total if total else 0}%")

    def on_gpu_done(self, error):
        self.gpu_thread.join(timeout=5)
        self.gpu_thread = None
        self._sync_gpu(error or "Pustaka GPU siap dipakai.")

    # ---------- memo ----------
    def memo_running(self):
        return self.memo_thread is not None and self.memo_thread.is_alive()

    def _sync_memo_btn(self, recording=None):
        if recording is None:
            recording = bool(self.engine and self.engine.running)
        running = self.memo_running()
        self.memo_btn.setText("Batal Memo" if running else "Buat Memo")
        self.memo_btn.setEnabled(running or (not recording and bool(self.transcript.lines)))
        self.open_btn.setEnabled(not recording and not running)
        for w in (self.memo_model_combo, self.memo_device_combo):
            w.setEnabled(not running)

    def stop_memo(self):
        if not self.memo_running():
            return
        self.set_status("Menghentikan pembuatan memo")
        QApplication.processEvents()
        self.memo_cancel.set()
        self.memo_thread.join(timeout=10)

    def _memo_out_path(self):
        if self.output_path:
            p = Path(self.output_path)
            stem = p.stem[len("transkrip_"):] if p.stem.startswith("transkrip_") else p.stem
            return p.with_name(f"memo_{stem}.docx")
        return Path(self.folder_edit.text()) / f"memo_{datetime.now():%Y%m%d_%H%M%S}.docx"

    def _memo_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Buat Memo")
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(8)
        title = QLineEdit("Memo Rapat")
        lay.addWidget(field_label("Judul memo", title))
        lay.addWidget(title)
        if not any(llm.model_path(k).exists() for k in llm.MODELS):
            info = QLabel("Perlu mengunduh model ringkasan sekali, sekitar 1–2 GB, tergantung GPU. "
                          "Setelah itu memo dibuat tanpa internet.")
        else:
            info = QLabel("Memo dibuat di laptop ini. Transkrip tidak dikirim ke mana pun.")
        info.setProperty("role", "hint")
        info.setWordWrap(True)
        lay.addWidget(info)
        lay.addSpacing(8)
        buttons = QDialogButtonBox()
        buttons.addButton("Buat", QDialogButtonBox.AcceptRole).setObjectName("primary")
        buttons.addButton("Batal", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        dlg.setMinimumWidth(380)
        if dlg.exec() != QDialog.Accepted:
            return None
        return title.text().strip() or "Memo Rapat"

    def memo_clicked(self):
        if self.memo_running():
            self.memo_cancel.set()
            self.memo_btn.setEnabled(False)
            self.set_status("Menghentikan pembuatan memo")
            return
        title = self._memo_dialog()
        if title is None:
            return
        lines = [Line(s, self.transcript.display(k), t) for s, k, t in self.transcript.lines]
        lang = self.lang_combo.currentData()
        lang = "id" if lang in (None, "auto") else lang
        day = date_from_path(self.loaded_path) if self.loaded_path else date.today()
        req = JobRequest(lines, make_meta(lines, title, day, lang), self._memo_out_path(),
                         self.memo_model_combo.currentData(), self.memo_device_combo.currentData())
        self.save_settings()
        Engine.release_models()
        self.memo_cancel = threading.Event()
        self.memo_thread = threading.Thread(target=self._run_memo, args=(req, self.memo_cancel),
                                            daemon=True)
        self.memo_thread.start()
        self._sync_memo_btn()

    def _run_memo(self, req, cancel):
        b = self.bridge
        try:
            b.memo_done.emit(str(run_job(req, b.memo_status.emit, b.memo_download.emit, cancel)))
        except llm.Cancelled:
            b.memo_failed.emit("Pembuatan memo dibatalkan", True)
        except (MemoError, llm.DownloadError) as e:
            b.memo_failed.emit(str(e), False)
        except PermissionError:
            b.memo_failed.emit("Tidak bisa menulis memo. Tutup file memo di Word lalu coba lagi.",
                               False)
        except Exception as e:
            b.memo_failed.emit(f"Gagal membuat memo: {e}", False)

    def on_memo_download(self, name, done, total):
        mb = lambda n: f"{n / (1 << 20):,.0f}".replace(",", ".")
        self.set_status(f"Mengunduh {name}: {mb(done)} / {mb(total)} MB" if total
                        else f"Mengunduh {name}: {mb(done)} MB")

    def _memo_finished(self):
        if self.memo_thread:
            self.memo_thread.join(timeout=5)
        self.memo_thread = None
        self._sync_memo_btn()

    def on_memo_done(self, path):
        self._memo_finished()
        self.set_status(f"Memo tersimpan: {path}")
        try:
            os.startfile(path)
        except OSError:
            pass

    def on_memo_failed(self, message, cancelled):
        self._memo_finished()
        self.set_status(message, error=not cancelled)

    def open_transcript(self):
        if self.output_path is None and self.transcript.lines:
            if QMessageBox.question(self, "Transkrip Rapat",
                                    "Transkrip di layar belum disimpan dan akan diganti. "
                                    "Lanjutkan?") != QMessageBox.Yes:
                return
        path, _ = QFileDialog.getOpenFileName(self, "Buka transkrip", self.folder_edit.text(),
                                              "Teks (*.txt)")
        if not path:
            return
        try:
            lines = parse_transcript(Path(path).read_text(encoding="utf-8", errors="replace"))
        except OSError as e:
            self.set_status(f"Tidak bisa membuka file: {e}", error=True)
            return
        if not lines:
            self.set_status("File ini bukan transkrip (tidak ada baris [jam] Nama: teks).",
                            error=True)
            return
        self.clear_all()
        self.transcript.lines = [(l.stamp, l.speaker, l.text) for l in lines]
        self.transcript.rebuild()
        for key in dict.fromkeys(l.speaker for l in lines):
            self._add_speaker(key)
        self.output_path = path
        self.file_lines = list(self.transcript.lines)
        self.loaded_path = Path(path)
        self._sync_memo_btn()
        self.set_status(f"{len(lines)} baris dimuat dari {path}")

    def closeEvent(self, event):
        if self.memo_running():
            if QMessageBox.question(self, "Transkrip Rapat",
                                    "Pembuatan memo sedang berjalan. Hentikan dan keluar?") \
                    != QMessageBox.Yes:
                event.ignore()
                return
            self.stop_memo()
        if self.gpu_downloading():
            self.gpu_cancel.set()
            self.gpu_thread.join(timeout=10)
        self.save_settings()
        if self.engine and self.engine.running:
            self.engine.stop()
            self.engine._thread.join(timeout=30)
        super().closeEvent(event)


def selftest(model="small"):
    """`Transkrip Rapat.exe --selftest [model]`: muat semua komponen, tulis selftest.log."""
    import traceback
    import numpy as np
    from paths import APP_DIR
    log = []
    try:
        t = time.time()
        from types import SimpleNamespace
        from diarize import SpeakerTracker, TurnSegmenter
        from main import make_segmenter, uses_vad, whisper_model_path
        from faster_whisper import WhisperModel
        import queue as _q
        rng = np.random.default_rng(0)
        audio = (0.05 * np.sin(np.arange(48000) / 16000 * 2 * np.pi * 220)
                 * (1 + rng.normal(0, 0.1, 48000))).astype(np.float32)
        seg = make_segmenter("x", _q.Queue(), SimpleNamespace(pause=0.8, max_chunk=8,
                                                              threshold=0.005, auto=True))
        log.append(f"VAD Silero: {uses_vad([seg])}")
        ts = TurnSegmenter(); ts.load()
        log.append(f"pyannote: {len(ts.turns(audio))} giliran")
        tr = SpeakerTracker(); tr.load()
        log.append(f"CAM++: {tr.identify(audio)}")
        m = WhisperModel(whisper_model_path(model, log.append), device="cpu", compute_type="int8")
        segs, info = m.transcribe(audio, language="id", beam_size=1)
        list(segs)
        log.append(f"Whisper {model}: OK ({info.duration:.1f} dtk audio)")
        import memo_job
        memo_job.selftest(log.append)
        log.append(f"SELESAI tanpa error dalam {time.time() - t:.1f} dtk")
    except Exception:
        log.append("GAGAL:\n" + traceback.format_exc())
    for folder in (APP_DIR, Path(tempfile.gettempdir())):
        try:
            (folder / "selftest.log").write_text("\n".join(log) + "\n", encoding="utf-8")
            break
        except OSError:
            continue
    return 0 if log and log[-1].startswith("SELESAI") else 1


def main():
    # .exe tanpa konsol: sys.stdout/stderr = None, padahal progres unduhan model menulis ke sana
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    if "--selftest" in sys.argv:
        args = [a for a in sys.argv[1:] if a != "--selftest"]
        sys.exit(selftest(*args[:1]))
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    if sys.platform == "win32":
        # tanpa ini taskbar memakai ikon python.exe saat dijalankan dari sumber
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("STT-RHEA.Transkrip")
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setWindowIcon(QIcon(str(ASSETS_DIR / "app.ico")))
    font = QFont("Segoe UI")
    font.setPixelSize(15)
    app.setFont(font)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
