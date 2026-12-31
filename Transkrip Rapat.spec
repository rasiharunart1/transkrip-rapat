# Build: venv\Scripts\pyinstaller --noconfirm "Transkrip Rapat.spec"   (lalu jalankan build.ps1)
from PyInstaller.utils.hooks import collect_all

datas, binaries, hidden = [("logo.png", "."), ("app.ico", ".")], [], []
# docx: python-docx membawa templat XML (default.docx) yang tidak terdeteksi otomatis
for pkg in ("ctranslate2", "faster_whisper", "sherpa_onnx", "onnxruntime", "pyaudiowpatch", "docx"):
    d, b, h = collect_all(pkg)
    datas += d; binaries += b; hidden += h

a = Analysis(
    ["gui.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "torch", "transformers",
              "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtPdf",
              "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore", "PySide6.QtMultimedia",
              "PySide6.QtCharts", "PySide6.QtDataVisualization"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Transkrip Rapat",
          console=False, upx=False, icon="app.ico")
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="Transkrip Rapat")
