"""Pengenalan pembicara online: sidik suara (CAM++) + pengelompokan berdasarkan kemiripan."""
import threading
import urllib.request
from pathlib import Path

import numpy as np

from paths import MODELS_DIR

MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
             "speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx")
MODEL_PATH = MODELS_DIR / "campplus_en_voxceleb_16k.onnx"
RATE = 16000
MIN_NEW_SEC = 1.0     # segmen lebih pendek tidak boleh membuat pembicara baru
MIN_EMBED_SEC = 0.5   # segmen lebih pendek mengikuti pembicara sebelumnya


def ensure_model(on_status=lambda t: None):
    if not MODEL_PATH.exists():
        on_status("Mengunduh model pengenal pembicara (28 MB)")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(MODEL_PATH)
    return MODEL_PATH


class SpeakerTracker:
    """Menetapkan setiap potongan suara ke 'Pembicara N'.

    Tiap pembicara menyimpan beberapa contoh sidik suara (bukan satu rata-rata), sehingga
    satu segmen yang salah tebak tidak mencemari profilnya.
    threshold: kemiripan minimum agar dianggap orang yang sama.
    Lebih tinggi = lebih mudah membuat pembicara baru.
    """

    MAX_EXAMPLES = 30   # contoh per pembicara
    TOP_K = 3           # skor = rata-rata k kecocokan terbaik
    CONFIDENT = 0.08    # contoh baru disimpan hanya jika skor >= threshold + CONFIDENT

    def __init__(self, threshold=0.6):
        self.threshold = threshold
        self._extractor = None
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.profiles, self.last = [], None   # profiles: list of list of embeddings

    @property
    def count(self):
        return len(self.profiles)

    def load(self, on_status=lambda t: None):
        if self._extractor is None:
            import sherpa_onnx
            path = ensure_model(on_status)
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=2)
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def _embed(self, audio):
        stream = self._extractor.create_stream()
        stream.accept_waveform(RATE, audio)
        stream.input_finished()
        e = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    @staticmethod
    def key(index):
        return f"Pembicara {index + 1}"

    def _score(self, profile, emb):
        sims = np.sort(np.stack(profile) @ emb)[::-1]
        return float(sims[:self.TOP_K].mean())

    def identify(self, audio):
        """Kembalikan nama kunci pembicara untuk potongan audio 16 kHz mono."""
        dur = len(audio) / RATE
        with self._lock:
            if dur < MIN_EMBED_SEC and self.last is not None:
                return self.key(self.last)
            emb = self._embed(audio)
            if self.profiles:
                scores = [self._score(p, emb) for p in self.profiles]
                best = int(np.argmax(scores))
                if scores[best] >= self.threshold or dur < MIN_NEW_SEC:
                    profile = self.profiles[best]
                    if scores[best] >= self.threshold + self.CONFIDENT:
                        profile.append(emb)
                        del profile[:-self.MAX_EXAMPLES]
                    self.last = best
                    return self.key(best)
            self.profiles.append([emb])
            self.last = len(self.profiles) - 1
            return self.key(self.last)


PYANNOTE_PATH = MODELS_DIR / "pyannote-segmentation-3.0" / "model.int8.onnx"
PYANNOTE_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
                "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")

# Kelas powerset pyannote 3.0 (maks 3 pembicara lokal, maks 2 bersamaan).
_POWERSET = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]


def ensure_pyannote(on_status=lambda t: None):
    if not PYANNOTE_PATH.exists():
        import tarfile
        on_status("Mengunduh model segmentasi pyannote (6 MB)")
        PYANNOTE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PYANNOTE_PATH.parent / "download.tar.bz2"
        urllib.request.urlretrieve(PYANNOTE_URL, tmp)
        with tarfile.open(tmp) as tar:
            for m in tar.getmembers():
                if m.name.endswith("model.int8.onnx"):
                    m.name = PYANNOTE_PATH.name
                    tar.extract(m, PYANNOTE_PATH.parent)
        tmp.unlink()
    return PYANNOTE_PATH


class TurnSegmenter:
    """Pergantian pembicara di dalam satu potongan memakai pyannote segmentation-3.0 (ONNX int8).

    Hasilnya giliran (mulai_detik, akhir_detik, id_lokal). Id lokal hanya berlaku dalam satu
    jendela 10 detik; identitas lintas waktu ditentukan SpeakerTracker dari sidik suara.
    """

    WINDOW = 160000      # 10 detik
    STEP = 270           # sampel per frame keluaran
    FIELD = 991          # receptive field
    MIN_TURN = 0.3       # giliran lebih pendek dilebur ke tetangganya

    def __init__(self):
        self._sess = None

    def load(self, on_status=lambda t: None):
        if self._sess is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._sess = ort.InferenceSession(str(ensure_pyannote(on_status)), opts,
                                              providers=["CPUExecutionProvider"])

    def _frames(self, window):
        """Label per frame: id pembicara lokal, -1 = hening."""
        n = len(window)
        if n < self.WINDOW:      # model dilatih dengan jendela 10 detik penuh
            window = np.pad(window, (0, self.WINDOW - n))
        y = self._sess.run(None, {"x": window[None, None, :].astype(np.float32)})[0][0]
        classes = y.argmax(axis=1)
        labels, prev = [], -1
        for c in classes:
            spk = _POWERSET[c]
            if not spk:
                labels.append(-1)
            elif len(spk) == 1:
                labels.append(spk[0])
            else:   # tumpang tindih: pertahankan pembicara yang sedang bicara
                labels.append(prev if prev in spk else spk[0])
            if labels[-1] != -1:
                prev = labels[-1]
        n_frames = 1 + max(0, (n - self.FIELD) // self.STEP)
        return labels[:n_frames]

    def turns(self, audio):
        out = []
        for w, off in enumerate(range(0, len(audio), self.WINDOW)):
            labels = self._frames(audio[off:off + self.WINDOW])
            base = off / RATE
            runs = []   # [mulai_frame, akhir_frame, id]
            for i, lab in enumerate(labels):
                if lab == -1:
                    continue
                lab += 3 * w     # id unik per jendela
                if runs and runs[-1][2] == lab:
                    runs[-1][1] = i + 1
                else:
                    runs.append([i, i + 1, lab])
            sec = self.STEP / RATE
            # lebur giliran yang sangat pendek (biasanya salah deteksi)
            merged = []
            for r in runs:
                if merged and (r[1] - r[0]) * sec < self.MIN_TURN:
                    merged[-1][1] = r[1]
                elif merged and merged[-1][2] == r[2]:
                    merged[-1][1] = r[1]
                else:
                    merged.append(r)
            if len(merged) > 1 and (merged[0][1] - merged[0][0]) * sec < self.MIN_TURN:
                merged[1][0] = merged[0][0]
                merged.pop(0)
            off_fr = self.FIELD / 2 / RATE
            out += [(base + a * sec + off_fr * (a > 0), base + b * sec + off_fr, lab)
                    for a, b, lab in merged]
        return out


def label_turns(tracker, audio, turns):
    """Petakan id lokal ke 'Pembicara N' global: gabungkan audio tiap id agar sidik suara akurat."""
    by_id = {}
    for a, b, lab in turns:
        by_id.setdefault(lab, []).append(audio[int(a * RATE):int(b * RATE)])
    # yang terpanjang dulu: profil yang kuat dibuat sebelum potongan pendek dicocokkan
    ids = sorted(by_id, key=lambda k: -sum(len(x) for x in by_id[k]))
    names = {}
    for lab in ids:
        clip = np.concatenate(by_id[lab])
        if len(clip):
            names[lab] = tracker.identify(clip)
    return [(a, b, names.get(lab)) for a, b, lab in turns if names.get(lab)]
