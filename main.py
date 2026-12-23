"""
Transkripsi realtime audio Windows (YouTube, Google Meet, Zoom, dll.) ke file .txt

Instalasi (Windows, Python 3.9+):
    pip install PyAudioWPatch faster-whisper numpy scipy

Contoh:
    python transkrip_realtime.py                  # suara speaker/headset saja
    python transkrip_realtime.py --mic            # ditambah suara mikrofon Anda
    python transkrip_realtime.py --lang en --model medium
Tekan Ctrl+C untuk berhenti.
"""
import argparse
import os
import queue
import threading
import time
from datetime import datetime, timedelta
from math import gcd
from pathlib import Path

import numpy as np
import pyaudiowpatch as pyaudio
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

TARGET_RATE = 16000   # sample rate yang dipakai Whisper
BLOCK_SEC = 0.1       # ukuran blok rekaman
# Mencegah model terjebak mengulang kata ("berapa berapa berapa ..."), yang memicu
# decode ulang berkali-kali (temperature fallback) dan membuat satu potongan butuh puluhan detik.
from paths import MODELS_DIR


def whisper_model_path(size, on_status=print):
    """Model faster-whisper disimpan di folder models/ workspace, bukan cache pengguna."""
    path = MODELS_DIR / f"faster-whisper-{size}"
    if not (path / "model.bin").exists():
        on_status(f"Mengunduh model {size} ke {path}")
        from faster_whisper import download_model
        download_model(size, output_dir=str(path))
    return str(path)


DECODE_OPTS = dict(temperature=0.0, no_repeat_ngram_size=3, repetition_penalty=1.1)


class Segmenter:
    """Mengumpulkan audio sampai ada jeda bicara atau durasi maksimum."""

    def __init__(self, label, jobs, args):
        self.label, self.jobs, self.args = label, jobs, args
        self.reset()

    def reset(self):
        self.blocks, self.duration, self.silence = [], 0.0, 0.0
        self.started, self.last_data = None, time.time()

    def add(self, audio):
        self.last_data = time.time()
        length = len(audio) / TARGET_RATE
        loud = np.sqrt(np.mean(audio ** 2)) >= self.args.threshold
        if not self.blocks:
            if not loud:
                return  # abaikan hening di awal
            self.started = datetime.now()
        self.blocks.append(audio)
        self.duration += length
        self.silence = 0.0 if loud else self.silence + length
        if self.silence >= self.args.pause or self.duration >= self.args.max_chunk:
            self.flush()

    def check_idle(self):
        # WASAPI loopback tidak mengirim data saat tidak ada suara diputar
        if self.blocks and time.time() - self.last_data >= self.args.pause:
            self.flush()

    def flush(self):
        if self.blocks and self.duration - self.silence >= 0.4:
            self.jobs.put((self.label, self.started, np.concatenate(self.blocks)))
        self.reset()


VAD_MODEL = MODELS_DIR / "silero_vad.onnx"
VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"


def ensure_vad_model(on_status=print):
    if not VAD_MODEL.exists():
        on_status("Mengunduh model Silero VAD")
        import urllib.request
        VAD_MODEL.parent.mkdir(parents=True, exist_ok=True)
        tmp = VAD_MODEL.with_suffix(".part")
        urllib.request.urlretrieve(VAD_URL, tmp)
        tmp.replace(VAD_MODEL)
    return VAD_MODEL


class VadSegmenter:
    """Pemotong berbasis Silero VAD (C++ via sherpa-onnx): hanya bagian berisi ucapan dikirim.

    VAD memotong halus (hening 0,25 dtk); kelas ini lalu menggabungkan potongan menjadi satu
    baris sampai ada jeda yang cukup panjang. Antarmuka sama dengan Segmenter.

    Mode manual: args.pause, args.max_chunk, args.threshold dipakai apa adanya.
    Mode otomatis (args.auto):
      - jeda: belajar dari jeda wajar pembicara di tengah kalimat, lalu makin pendek saat
        baris sudah panjang (endpointing ala ASR streaming): cepat tampil tanpa memotong kalimat.
      - potongan maks.: mengikuti jendela pyannote (10 dtk) agar segmentasi pembicara utuh.
      - ambang hening: 3x tingkat derau latar (persentil ke-10 level 30 dtk terakhir; dalam
        rapat selalu ada jeda, jadi bagian paling pelan = derau, tanpa bergantung pada VAD).
    """

    PAD = int(0.3 * TARGET_RATE)   # sedikit konteks sebelum/sesudah ucapan membantu Whisper
    VAD_SILENCE = 0.25
    AUTO_MAX_CHUNK = 9.4           # + padding 2 x 0,3 dtk = 10 dtk, satu jendela pyannote

    def __init__(self, label, jobs, args):
        import sherpa_onnx
        self.label, self.jobs, self.args = label, jobs, args
        self.auto = bool(getattr(args, "auto", False))
        self.max_chunk = self.AUTO_MAX_CHUNK if self.auto else float(args.max_chunk)
        self.threshold = 0.002 if self.auto else float(args.threshold)
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad = sherpa_onnx.SileroVadModelConfig(
            model=str(ensure_vad_model()), threshold=0.4,
            min_silence_duration=self.VAD_SILENCE, min_speech_duration=0.25,
            max_speech_duration=self.max_chunk)
        cfg.sample_rate = TARGET_RATE
        cfg.num_threads = 1
        self.vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)
        self.fed = 0                  # total sampel yang sudah diumpankan
        self.marks = []               # (indeks sampel, waktu dinding) per blok, utk cap waktu
        self.history = np.zeros(0, np.float32)   # ekor audio untuk menyusun potongan
        self.history_start = 0
        self.last_data = time.time()
        self.group = []               # (mulai, akhir) segmen VAD yang belum dikirim
        self.gap_ema = 0.45           # jeda khas di tengah kalimat (dipelajari)
        self.levels = []              # RMS per blok, 30 dtk terakhir, untuk estimasi derau
        self.noise = None             # tingkat derau latar (RMS)

    # ---------- parameter ----------
    def pause(self):
        """Hening yang dianggap akhir baris, untuk panjang baris saat ini."""
        if not self.auto:
            return float(self.args.pause)
        base = min(1.2, max(0.5, 2.0 * self.gap_ema))
        dur = self._span() / TARGET_RATE
        factor = 1.0 if dur < 2 else 0.7 if dur < 5 else 0.45
        return max(0.3, base * factor)

    def stats(self):
        return self.pause(), self.max_chunk, self.threshold

    def _span(self):
        return self.group[-1][1] - self.group[0][0] if self.group else 0

    # ---------- aliran audio ----------
    def _wall(self, sample):
        """Waktu dinding untuk indeks sampel (loopback bisa diam, jadi tak linear)."""
        best = self.marks[0] if self.marks else (0, datetime.now())
        for idx, when in self.marks:
            if idx > sample:
                break
            best = (idx, when)
        return best[1] + timedelta(seconds=(sample - best[0]) / TARGET_RATE)

    def add(self, audio, real=True):
        if real:
            self.last_data = time.time()
            if self.auto and len(audio):
                self._learn_noise(float(np.sqrt(np.mean(audio ** 2))))
        self.marks.append((self.fed, datetime.now() - timedelta(seconds=len(audio) / TARGET_RATE)))
        self.history = np.concatenate([self.history, audio])
        self.fed += len(audio)
        self.vad.accept_waveform(audio)
        self._drain()
        if (self.group and not self.vad.is_speech_detected()
                and (self.fed - self.group[-1][1]) / TARGET_RATE >= self.pause()):
            self._emit()
        keep = int((self.max_chunk + 4) * TARGET_RATE)
        if len(self.history) > keep:
            cut = len(self.history) - keep
            self.history = self.history[cut:]
            self.history_start += cut
        floor = self.fed - keep
        while len(self.marks) > 1 and self.marks[1][0] <= floor:
            self.marks.pop(0)

    def _learn_noise(self, rms):
        self.levels.append(rms)
        del self.levels[:-300]
        if len(self.levels) >= 20:          # tunggu ~2 dtk data dulu
            self.noise = float(np.percentile(self.levels, 10))
            # batas atas 0,01: ucapan normal (~0,02-0,1) tidak pernah terbuang
            self.threshold = min(0.01, max(0.001, 3 * self.noise))

    def _drain(self):
        while not self.vad.empty():
            seg = self.vad.front
            start, samples = seg.start, np.asarray(seg.samples, dtype=np.float32)
            self.vad.pop()
            # ucapan latar yang sangat pelan diabaikan
            if not len(samples) or np.sqrt(np.mean(samples ** 2)) < self.threshold:
                continue
            end = start + len(samples)
            if self.group:
                gap = (start - self.group[-1][1]) / TARGET_RATE
                if gap >= self.pause() or (end - self.group[0][0]) / TARGET_RATE > self.max_chunk:
                    self._emit()
                elif self.auto and gap < 1.5:
                    self.gap_ema = 0.85 * self.gap_ema + 0.15 * gap
            self.group.append((start, end))

    def _emit(self):
        first, last = self.group[0][0], self.group[-1][1]
        self.group = []
        lo = max(self.history_start, first - self.PAD)
        hi = min(self.fed, last + self.PAD)
        audio = self.history[lo - self.history_start:hi - self.history_start]
        if len(audio):
            self.jobs.put((self.label, self._wall(lo), audio.copy()))

    def check_idle(self):
        # WASAPI loopback tidak mengirim data saat tidak ada suara diputar: tutup ucapan
        # yang menggantung dengan hening buatan.
        if ((self.vad.is_speech_detected() or self.group)
                and time.time() - self.last_data >= self.VAD_SILENCE + 0.1):
            self.last_data = time.time()
            self.add(np.zeros(int((self.pause() + self.VAD_SILENCE + 0.1) * TARGET_RATE),
                              np.float32), real=False)

    def flush(self):
        self.vad.flush()
        self._drain()
        if self.group:
            self._emit()


def make_segmenter(label, jobs, args):
    """Silero VAD bila tersedia, jika gagal kembali ke pemotong berbasis volume."""
    try:
        return VadSegmenter(label, jobs, args)
    except Exception as e:
        print(f"Silero VAD tidak tersedia ({e}), memakai pemotong volume")
        return Segmenter(label, jobs, args)


def uses_vad(segmenters):
    return all(isinstance(s, VadSegmenter) for s in segmenters)


def whisper_threads():
    """Diukur di Ryzen 5 3550H: semua thread logis (8) ~20% lebih cepat daripada 4 core fisik."""
    return os.cpu_count() or 4


def to_whisper(data, channels, rate):
    """PCM int16 -> float32 mono 16 kHz."""
    audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != TARGET_RATE:
        g = gcd(rate, TARGET_RATE)
        audio = resample_poly(audio, TARGET_RATE // g, rate // g)
    return audio.astype(np.float32)


def open_stream(pa, device, label, raw):
    channels = int(device["maxInputChannels"])
    rate = int(device["defaultSampleRate"])

    def callback(data, frames, time_info, status):
        raw.put((label, data, channels, rate))
        return (None, pyaudio.paContinue)

    print(f"[{label}] {device['name']} ({rate} Hz, {channels} ch)")
    return pa.open(format=pyaudio.paInt16, channels=channels, rate=rate,
                   input=True, input_device_index=device["index"],
                   frames_per_buffer=int(rate * BLOCK_SEC),
                   stream_callback=callback)


def transcriber(model, jobs, args, vad_done=False):
    language = None if args.lang == "auto" else args.lang
    while True:
        job = jobs.get()
        if job is None:
            break
        label, started, audio = job
        try:
            segments, _ = model.transcribe(
                audio, language=language, beam_size=1 if jobs.qsize() else args.beam,
                vad_filter=not vad_done, condition_on_previous_text=False, **DECODE_OPTS)
            text = " ".join(s.text.strip() for s in segments).strip()
        except Exception as e:
            print(f"Gagal transkrip: {e}")
            continue
        if not text:
            continue
        line = f"[{started:%H:%M:%S}] {label}: {text}"
        print(line)
        # dibuka-tutup tiap baris agar hasil tetap aman jika program tertutup
        with open(args.output, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if jobs.qsize() > 3:
            print("(transkripsi tertinggal, coba model yang lebih kecil)")


def main():
    ap = argparse.ArgumentParser(description="Transkrip realtime audio Windows")
    ap.add_argument("--model", default="small",
                    help="tiny, base, small, medium, large-v3")
    ap.add_argument("--lang", default="id", help="id, en, ja, ... atau auto")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--mic", action="store_true", help="rekam mikrofon juga")
    ap.add_argument("--output", default=f"transkrip_{datetime.now():%Y%m%d_%H%M%S}.txt")
    ap.add_argument("--pause", type=float, default=0.8, help="jeda pemisah kalimat (detik)")
    ap.add_argument("--max-chunk", type=float, default=15, help="durasi maksimum potongan (detik)")
    ap.add_argument("--threshold", type=float, default=0.005, help="ambang volume hening")
    ap.add_argument("--beam", type=int, default=1,
                    help="1 = greedy; di uji FLEURS Indonesia sama akuratnya dengan 3, 27%% lebih cepat")
    args = ap.parse_args()

    print(f"Memuat model '{args.model}' (pertama kali akan diunduh)...")
    compute = "float16" if args.device == "cuda" else "int8"
    model = WhisperModel(whisper_model_path(args.model), device=args.device, compute_type=compute,
                         cpu_threads=whisper_threads())

    raw, jobs = queue.Queue(), queue.Queue()
    segmenters = {"Speaker": make_segmenter("Speaker", jobs, args)}
    if args.mic:
        segmenters["Saya"] = make_segmenter("Saya", jobs, args)
    worker = threading.Thread(target=transcriber,
                              args=(model, jobs, args, uses_vad(segmenters.values())), daemon=True)
    worker.start()

    with pyaudio.PyAudio() as pa:
        streams = [open_stream(pa, pa.get_default_wasapi_loopback(), "Speaker", raw)]
        if args.mic:
            wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            mic = pa.get_device_info_by_index(wasapi["defaultInputDevice"])
            streams.append(open_stream(pa, mic, "Saya", raw))

        print(f"\nMerekam... hasil disimpan ke {args.output}. Ctrl+C untuk berhenti.\n")
        try:
            while True:
                try:
                    label, data, channels, rate = raw.get(timeout=0.2)
                    segmenters[label].add(to_whisper(data, channels, rate))
                except queue.Empty:
                    pass
                for seg in segmenters.values():
                    seg.check_idle()
        except KeyboardInterrupt:
            print("\nMenghentikan, menyelesaikan transkripsi tersisa...")
        finally:
            for s in streams:
                s.stop_stream()
                s.close()

    for seg in segmenters.values():
        seg.flush()
    jobs.put(None)
    worker.join()
    print(f"Selesai. File: {args.output}")


if __name__ == "__main__":
    main()