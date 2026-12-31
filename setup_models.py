"""Unduh model suara yang belum ada, supaya rekaman pertama tidak menunggu unduhan.

    venv\\Scripts\\python setup_models.py [model Whisper, bawaan: base]
"""
import sys

from diarize import ensure_model, ensure_pyannote
from main import ensure_vad_model, whisper_model_path


def main(size="base"):
    failed = 0
    for name, ensure in (("pendeteksi ucapan", ensure_vad_model),
                         ("pengenal pembicara", ensure_model),
                         ("segmentasi pembicara", ensure_pyannote),
                         (f"Whisper {size}", lambda status: whisper_model_path(size, status))):
        try:
            ensure(print)
            print(f"  {name}: siap")
        except Exception as e:      # satu unduhan gagal tidak menghalangi model lain
            failed += 1
            print(f"  {name}: gagal diunduh ({e})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
