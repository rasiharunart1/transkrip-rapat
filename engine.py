"""Mesin rekam + transkripsi untuk GUI. Memakai ulang Segmenter & to_whisper dari main.py."""
import queue
import re
import threading
import time
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pyaudiowpatch as pyaudio

import cuda_libs
from diarize import TurnSegmenter, label_turns
from main import (BLOCK_SEC, DECODE_OPTS, TARGET_RATE, make_segmenter, whisper_threads, to_whisper,
                  uses_vad, whisper_model_path)


@dataclass
class AudioDevice:
    index: int
    name: str
    kind: str          # "loopback" (audio Windows) atau "input" (soundcard/mikrofon)
    channels: int
    rate: int
    is_default: bool = False

    @property
    def display(self):
        prefix = "Audio Windows" if self.kind == "loopback" else "Soundcard"
        name = self.name.replace(" [Loopback]", "")
        return f"{prefix}: {name}" + (" (default)" if self.is_default else "")


def list_devices():
    """Daftar perangkat WASAPI: loopback output dan input fisik/virtual."""
    loopbacks, inputs = [], []
    with pyaudio.PyAudio() as pa:
        try:
            wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError:
            return loopbacks, inputs
        default_out = default_in = None
        try:
            default_out = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])["name"]
        except OSError:
            pass
        default_in = wasapi.get("defaultInputDevice", -1)
        for i in range(pa.get_device_count()):
            d = pa.get_device_info_by_index(i)
            if d["hostApi"] != wasapi["index"] or d["maxInputChannels"] < 1:
                continue
            dev = AudioDevice(i, d["name"], "loopback" if d.get("isLoopbackDevice") else "input",
                              int(d["maxInputChannels"]), int(d["defaultSampleRate"]))
            if dev.kind == "loopback":
                dev.is_default = bool(default_out) and d["name"].startswith(default_out)
                loopbacks.append(dev)
            else:
                dev.is_default = i == default_in
                inputs.append(dev)
    loopbacks.sort(key=lambda d: not d.is_default)
    inputs.sort(key=lambda d: not d.is_default)
    return loopbacks, inputs


# Kalimat yang sering "dikarang" Whisper saat audio berisi musik atau hening.
_HALLUCINATIONS = re.compile(
    r"terima kasih (kerana|karena|telah|sudah)? ?(menonton|menyaksikan)|"
    r"thanks? (you )?for watching|subscribe|subtitle[s]? by|amara\.org|"
    r"sampai jumpa (di|pada) video", re.I)


def is_hallucination(seg):
    text = seg.text.strip()
    if not text:
        return True
    if _HALLUCINATIONS.search(text) and len(text) < 80:
        return True
    if seg.compression_ratio > 2.4:   # teks berulang-ulang
        return True
    # model ragu ada ucapan dan keyakinannya rendah
    return seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.8


def compute_type(device):
    """GPU laptop sering hanya 4 GB: bobot int8 dengan hitungan float16 menghemat memori."""
    if device != "cuda":
        return "int8"
    import ctranslate2
    supported = ctranslate2.get_supported_compute_types("cuda")
    return next((t for t in ("int8_float16", "int8_float32") if t in supported), "default")


class Clock:
    """Memetakan posisi (detik) dalam audio gabungan ke potongan asal dan jam dindingnya."""

    def __init__(self, parts):
        self.parts = parts            # [(offset_detik, datetime_mulai)], urut naik

    def part(self, t):
        i = 0
        for j, (off, _) in enumerate(self.parts):
            if off <= t + 0.05:
                i = j
        return i

    def when(self, t):
        off, started = self.parts[self.part(t)]
        return started + timedelta(seconds=max(0.0, t - off))


class Engine:
    """Merekam satu atau dua sumber dan mentranskripsi di thread terpisah.

    Callback (dipanggil dari thread latar):
      on_line(time_str, label, text), on_status(text), on_error(text),
      on_level(label, rms), on_stopped(), on_pending(n_potongan),
      on_tuning(label, jeda, potongan_maks, ambang)  -- nilai yang sedang dipakai, tiap ~1 dtk
    Jika tracker diberikan, label baris dari sumber pertama menjadi "Pembicara N".
    """

    _model_cache = {}
    BATCH_SEC = 28.0      # batas audio gabungan (< 30 dtk jendela Whisper)
    BATCH_GAP = 0.3       # hening penyekat antar potongan gabungan

    def __init__(self, sources, cfg, on_line, on_status, on_error, on_level, on_stopped,
                 on_pending=lambda n: None, tracker=None, on_tuning=lambda *a: None):
        self.sources = sources        # list of (label, AudioDevice)
        self.cfg = cfg                # SimpleNamespace: model, lang, device, pause, max_chunk, threshold, beam
        self.tracker = tracker        # SpeakerTracker: bedakan pembicara pada sumber pertama
        self.on_line, self.on_status, self.on_error = on_line, on_status, on_error
        self.on_level, self.on_stopped, self.on_pending = on_level, on_stopped, on_pending
        self.on_tuning = on_tuning
        self._busy = False
        self._vad_done = False        # potongan dari Silero VAD: VAD Whisper tidak perlu lagi
        self._turns = None            # TurnSegmenter (pyannote) bila tersedia
        self._stop = threading.Event()
        self._thread = None
        self._device, self._size = cfg.device, cfg.model   # bisa berubah bila GPU gagal
        self.note = ""                # alasan pindah ke CPU, ditampilkan GUI saat merekam

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    @staticmethod
    def release_models():
        """Lepas Whisper dari memori (mis. sebelum LLM memo dimuat). Dimuat ulang saat Mulai."""
        import gc
        Engine._model_cache.clear()
        gc.collect()

    GPU_ONLY = ("medium", "large-v3")   # terlalu lambat di CPU untuk realtime
    CPU_MODEL = "small"

    def _load_model(self):
        if self._device == "cuda":
            if not cuda_libs.is_ready():
                self._use_cpu("Pustaka GPU belum diunduh")
            else:
                try:
                    cuda_libs.activate()
                    return self._load()
                except Exception as e:
                    self._use_cpu(f"GPU gagal ({e})")
        return self._load()

    def _use_cpu(self, reason):
        self._device = "cpu"
        self.note = f"{reason}, memakai CPU"
        if self._size in self.GPU_ONLY:
            self._size = self.CPU_MODEL
            self.note += f" dan model {self._size}"
        self.on_status(self.note)

    def _load(self):
        key = (self._size, self._device)
        if key not in Engine._model_cache:
            from faster_whisper import WhisperModel
            path = whisper_model_path(self._size, self.on_status)
            self.on_status(f"Memuat model {self._size}")
            Engine._model_cache.clear()
            model = WhisperModel(path, device=self._device, compute_type=compute_type(self._device),
                                 cpu_threads=whisper_threads())
            # pemanasan: panggilan pertama ke model jauh lebih lambat, dan pustaka GPU baru
            # benar-benar dipakai di sini. Disimpan setelah lolos agar model rusak tidak dipakai lagi.
            list(model.transcribe(np.zeros(16000, np.float32))[0])
            Engine._model_cache[key] = model
        return Engine._model_cache[key]

    def _decode(self, model, audio, **opts):
        """Kembalikan (model, segmen, info). Bila GPU gagal di tengah rapat (mis. memori habis),
        potongan yang sama diulang di CPU supaya ucapannya tidak hilang."""
        try:
            segments, info = model.transcribe(audio, **opts)
            return model, list(segments), info
        except Exception as e:
            if self._device != "cuda":
                raise
            self._use_cpu(f"GPU gagal ({e})")
        model = self._load()
        self.on_status(f"Merekam. {self.note}")
        segments, info = model.transcribe(audio, **opts)
        return model, list(segments), info

    def _next_batch(self, jobs):
        """Ambil pekerjaan berikutnya; saat antrean menumpuk, gabungkan potongan dari sumber yang
        sama hingga BATCH_SEC. Encoder Whisper selalu memproses 30 dtk, jadi potongan 2 dtk
        nyaris semahal potongan 28 dtk (diukur: RTF 1,48 vs 0,21)."""
        if not self._backlog:
            job = jobs.get()
            if job is None:
                return None
            self._backlog.append(job)
        while True:
            try:
                job = jobs.get_nowait()
            except queue.Empty:
                break
            if job is None:
                self._closing = True
                break
            self._backlog.append(job)
        label, started, audio = self._backlog.pop(0)
        parts, pieces, total = [(0.0, started)], [audio], len(audio) / TARGET_RATE
        gap = np.zeros(int(self.BATCH_GAP * TARGET_RATE), np.float32)
        rest = []
        for job in self._backlog:
            dur = len(job[2]) / TARGET_RATE
            if job[0] == label and total + self.BATCH_GAP + dur <= self.BATCH_SEC:
                total += self.BATCH_GAP
                parts.append((total, job[1]))
                pieces += [gap, job[2]]
                total += dur
            else:
                rest.append(job)   # sumber lain / tak muat: tunggu giliran berikutnya
        self._backlog = rest
        return label, Clock(parts), np.concatenate(pieces)

    def _transcribe_loop(self, model, jobs):
        language = None if self.cfg.lang == "auto" else self.cfg.lang
        votes = {}            # deteksi otomatis: kunci bahasa setelah beberapa potongan
        diarized = self.sources[0][0] if self.tracker else None
        self._backlog, self._closing = [], False
        while True:
            if self._closing and not self._backlog:
                break
            batch = self._next_batch(jobs)
            if batch is None:
                break
            label, clock, audio = batch
            self._busy = True
            try:
                # masih ada antrean -> greedy (beam 1) supaya kembali realtime
                beam = 1 if (jobs.qsize() or self._backlog or len(clock.parts) > 1) else self.cfg.beam
                model, segments, info = self._decode(
                    model, audio, language=language, beam_size=beam,
                    vad_filter=not self._vad_done, condition_on_previous_text=False,
                    word_timestamps=label == diarized and bool(self._turns), **DECODE_OPTS)
                segments = [s for s in segments if not is_hallucination(s)]
                if language is None and segments:
                    language = self._vote_language(votes, info)
                if label == diarized:
                    lines = self._by_speaker(segments, audio, clock)
                else:
                    lines = []
                    for s in segments:
                        text, part = s.text.strip(), clock.part(s.start)
                        if not text:
                            continue
                        if lines and lines[-1][3] == part:
                            lines[-1][2] += " " + text
                        else:
                            lines.append([clock.parts[part][1], label, text, part])
                    lines = [(w, l, t) for w, l, t, _ in lines]
            except Exception as e:
                self.on_error(f"Gagal transkrip: {e}")
                continue
            finally:
                self._busy = False
            for when, who, text in lines:
                self.on_line(f"{when:%H:%M:%S}", who, text)

    LANG_VOTES = 3
    # Whisper sering tertukar antara Indonesia dan Melayu; aplikasi ini untuk rapat Indonesia
    LANG_ALIAS = {"ms": "id", "jw": "id", "su": "id"}

    def _vote_language(self, votes, info):
        """Kembalikan bahasa yang dikunci setelah LANG_VOTES potongan, atau None."""
        lang = self.LANG_ALIAS.get(info.language, info.language)
        votes[lang] = votes.get(lang, 0) + info.language_probability
        if sum(votes.values()) >= self.LANG_VOTES * 0.5:   # ~3 potongan yang cukup yakin
            best = max(votes, key=votes.get)
            self.on_status(f"Merekam (bahasa terdeteksi: {best})")
            return best
        return None

    @property
    def pending(self):
        return len(getattr(self, "_backlog", [])) + int(self._busy)

    def _by_speaker(self, segments, audio, clock):
        if self._turns:
            try:
                return self._by_turns(segments, audio, clock)
            except Exception as e:
                self.on_error(f"Segmentasi pembicara gagal, memakai cara sederhana: {e}")
        return self._by_segment(segments, audio, clock)

    def _by_turns(self, segments, audio, clock):
        """pyannote menentukan kapan pembicara berganti, CAM++ siapa orangnya, lalu tiap kata
        Whisper diberi label menurut giliran yang memuat titik tengahnya."""
        turns = label_turns(self.tracker, audio, self._turns.turns(audio))
        words = [w for s in segments for w in (s.words or [])]
        if not turns or not words:
            return self._by_segment(segments, audio, clock)

        def who(t):
            for a, b, name in turns:
                if a <= t <= b:
                    return name
            return min(turns, key=lambda x: min(abs(t - x[0]), abs(t - x[1])))[2]

        # satu baris = satu pembicara di dalam satu potongan asli
        lines = []
        for w in words:
            mid = (w.start + w.end) / 2
            name, part = who(mid), clock.part(mid)
            if lines and lines[-1][1] == name and lines[-1][3] == part:
                lines[-1][2].append(w.word)
            else:
                lines.append([clock.when(w.start), name, [w.word], part])
        out = []
        for when, name, ws, part in lines:
            text = "".join(ws).strip()
            if not text:
                continue
            if out and out[-1][1] == name and out[-1][3] == part:
                out[-1] = (out[-1][0], name, out[-1][2] + " " + text, part)
            else:
                out.append((when, name, text, part))
        return [(w, n, t) for w, n, t, _ in out]

    def _by_segment(self, segments, audio, clock):
        """Beri label pembicara per segmen, gabungkan segmen berurutan dari orang yang sama."""
        lines = []
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            a = audio[int(seg.start * TARGET_RATE):int(seg.end * TARGET_RATE)]
            who = self.tracker.identify(a) if len(a) else None
            if who is None:
                who = lines[-1][1] if lines else self.tracker.key(0)
            part = clock.part(seg.start)
            if lines and lines[-1][1] == who and lines[-1][3] == part:
                lines[-1] = (lines[-1][0], who, lines[-1][2] + " " + text, part)
            else:
                lines.append((clock.when(seg.start), who, text, part))
        return [(w, n, t) for w, n, t, _ in lines]

    def _run(self):
        streams, worker = [], None
        jobs, raw = queue.Queue(), queue.Queue()
        try:
            model = self._load_model()
            if self.tracker:
                self.tracker.load(self.on_status)
                try:
                    turns = TurnSegmenter()
                    turns.load(self.on_status)
                    self._turns = turns
                except Exception as e:
                    self.on_error(f"Model pyannote tidak tersedia, pembicara dibedakan per segmen: {e}")
            seg_args = SimpleNamespace(threshold=self.cfg.threshold, pause=self.cfg.pause,
                                       max_chunk=self.cfg.max_chunk,
                                       auto=getattr(self.cfg, "auto", False))
            segmenters = {label: make_segmenter(label, jobs, seg_args) for label, _ in self.sources}
            self._vad_done = uses_vad(segmenters.values())
            if self._stop.is_set():
                return
            worker = threading.Thread(target=self._transcribe_loop, args=(model, jobs), daemon=True)
            worker.start()

            with pyaudio.PyAudio() as pa:
                for label, dev in self.sources:
                    streams.append(self._open(pa, dev, label, raw))
                self.on_status("Merekam")
                last_level = last_tuning = 0.0
                levels = {label: 0.0 for label in segmenters}
                while not self._stop.is_set():
                    try:
                        label, data, channels, rate = raw.get(timeout=0.1)
                        audio = to_whisper(data, channels, rate)
                        levels[label] = max(levels[label], float(np.sqrt(np.mean(audio ** 2))))
                        segmenters[label].add(audio)
                    except queue.Empty:
                        pass
                    for seg in segmenters.values():
                        seg.check_idle()
                    now = time.time()
                    if now - last_level >= 0.1:
                        for label in levels:
                            self.on_level(label, levels[label])
                            levels[label] = 0.0
                        self.on_pending(jobs.qsize() + self.pending)
                        last_level = now
                    if now - last_tuning >= 1.0:
                        for label, seg in segmenters.items():
                            if hasattr(seg, "stats"):
                                self.on_tuning(label, *seg.stats())
                        last_tuning = now
                for s in streams:
                    s.stop_stream()
                    s.close()
                streams = []
            self.on_pending(0)
            self.on_status("Menyelesaikan transkripsi tersisa")
            for seg in segmenters.values():
                seg.flush()
        except Exception as e:
            self.on_error(str(e))
        finally:
            for s in streams:
                try:
                    s.stop_stream()
                    s.close()
                except Exception:
                    pass
            if worker:
                jobs.put(None)
                worker.join()
            self.on_stopped()

    @staticmethod
    def _open(pa, dev, label, raw):
        def callback(data, frames, time_info, status):
            raw.put((label, data, dev.channels, dev.rate))
            return (None, pyaudio.paContinue)

        return pa.open(format=pyaudio.paInt16, channels=dev.channels, rate=dev.rate,
                       input=True, input_device_index=dev.index,
                       frames_per_buffer=int(dev.rate * BLOCK_SEC), stream_callback=callback)
