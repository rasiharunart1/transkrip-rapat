"""
Local Meeting Transcriber - private, offline speech-to-text for Windows.

Captures what you HEAR (Meet, Zoom, Teams... via WASAPI loopback) and what you SAY
(microphone), and writes a live transcript with timestamps and speaker names.

Install:  py -m pip install sherpa-onnx numpy PyAudioWPatch
Run:      py meeting_transcriber.py

Network use: the ONLY outbound request in this file is ModelStore.download(), which
fetches the AI models once from GitHub. After that you can run it with no internet.
"""
import argparse, collections, difflib, hashlib, hmac, json, math, os, queue, re, secrets
import shutil, sys, tarfile, threading, time, traceback, urllib.request, wave, webbrowser
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import sherpa_onnx

SR = 16000
# %LOCALAPPDATA% is not synced by OneDrive, so recordings stay on this PC.
DATA = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local/share") / "MeetingTranscriber"
MODELS, SESSIONS = DATA / "models", DATA / "sessions"

LIVE_SPEAKER_SIM = 0.60      # live: higher = splits voices into more speakers
SPEECH_THRESHOLD = 0.15      # lower = catches quieter speech; raise to 0.3 if noise creates junk text
REFINE_THRESHOLD = 0.80      # refine: lower = more speakers
PAD = int(0.25 * SR)         # context kept around each utterance
MAX_LIVE_SEGMENT = 12.0      # seconds before a long monologue is cut into a new line


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ models
class ModelStore:
    BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    FILES = {  # name: (url path, sha256, file that must exist afterwards)
        "vad": ("asr-models/silero_vad.onnx",
                "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6", "silero_vad.onnx"),
        "voice": ("speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
                  "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b",
                  "wespeaker_en_voxceleb_resnet34_LM.onnx"),
        "turns": ("speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
                  "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
                  "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"),
        "base": ("asr-models/sherpa-onnx-whisper-base.tar.bz2",
                 "911b2083efd7c0dca2ac3b358b75222660dc09fb716d64fbfc417ba6c99ff3de",
                 "sherpa-onnx-whisper-base/base-tokens.txt"),
        "small": ("asr-models/sherpa-onnx-whisper-small.tar.bz2",
                  "486a46afbb7ba798507190ffe02fea2dd726049af212e774537efac6afb210a6",
                  "sherpa-onnx-whisper-small/small-tokens.txt"),
        "turbo": ("asr-models/sherpa-onnx-whisper-turbo.tar.bz2",
                  "b11acbbcd660b44a8e0df33724feb5aaa709cf65668f2823d59f656312544f22",
                  "sherpa-onnx-whisper-turbo/turbo-tokens.txt"),
    }

    @classmethod
    def path(cls, name):
        return str(MODELS / cls.FILES[name][2])

    @classmethod
    def ensure(cls, name, progress):
        if not Path(cls.path(name)).exists():
            cls.download(name, progress)

    @classmethod
    def download(cls, name, progress):
        url, sha, _ = cls.FILES[name]
        MODELS.mkdir(parents=True, exist_ok=True)
        dst = MODELS / url.split("/")[-1]
        tmp = dst.with_name(dst.name + ".part")
        if not dst.exists():
            log("downloading", cls.BASE + url)
            with urllib.request.urlopen(cls.BASE + url, timeout=60) as r, open(tmp, "wb") as f:
                total, got = int(r.headers.get("Content-Length") or 0), 0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
                    progress(f"Downloading {name} model (first run only): "
                             f"{got >> 20} of {total >> 20} MB")
            os.replace(tmp, dst)
        progress(f"Checking {name} model")
        h = hashlib.sha256()
        with open(dst, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        if h.hexdigest() != sha:
            dst.unlink()
            raise RuntimeError(f"The {name} model file is damaged or was altered. Restart to download it again.")
        if dst.name.endswith(".tar.bz2"):
            progress(f"Unpacking {name} model")
            out = MODELS / (name + ".unpack")
            shutil.rmtree(out, ignore_errors=True)
            with tarfile.open(dst) as t:
                t.extractall(out, filter="data")
            for d in out.iterdir():
                shutil.rmtree(MODELS / d.name, ignore_errors=True)
                os.replace(d, MODELS / d.name)
            shutil.rmtree(out, ignore_errors=True)
            dst.unlink()


# ------------------------------------------------------------------ speech engine
class Engine:
    """Whisper + voice fingerprints + speaker turns, all on the local CPU."""
    JUNK = re.compile(r"^(thanks for watching|thank you for watching|please subscribe|"
                      r"terima kasih (telah|sudah) menonton|jangan lupa subscribe)[\s.!]*$", re.I)

    def __init__(self, model, progress):
        for n in ("vad", "voice", "turns", model):
            ModelStore.ensure(n, progress)
        progress("Loading models")
        self.threads = max(2, min(8, (os.cpu_count() or 4) // 2))
        base = str(Path(ModelStore.path(model)).parent / model)
        self.asr = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=base + "-encoder.int8.onnx", decoder=base + "-decoder.int8.onnx",
            tokens=base + "-tokens.txt", language="", num_threads=self.threads)
        self.voice_cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=ModelStore.path("voice"), num_threads=self.threads)
        self.voice = sherpa_onnx.SpeakerEmbeddingExtractor(self.voice_cfg)
        self.lock = threading.Lock()

    def transcribe(self, x, lang):
        with self.lock:
            st = self.asr.create_stream()
            if "," in lang:
                st.set_option("language_candidates", lang)
            elif lang != "auto":
                st.set_option("language", lang)
            # The default cap (6 tokens/s) cuts off fast speech, and Indonesian needs more tokens per word.
            st.set_option("max_tokens_per_second", "16")
            st.set_option("max_context_tokens", "440")
            st.accept_waveform(SR, x)
            self.asr.decode_stream(st)
            return self.clean(st.result.text), st.result.lang

    @classmethod
    def clean(cls, text):
        text = re.sub(r"\s+", " ", text).strip()
        # Whisper invents "[Music]" or subtitle credits on noise, and can loop a phrase.
        text = re.sub(r"^[\[(][^\])]*[\])]$", "", text)
        text = re.sub(r"\b(\w.{0,60}?)(?:[\s,.\-]+\1\b){4,}", r"\1", text)
        return "" if cls.JUNK.match(text) or not re.search(r"\w", text) else text

    def fingerprint(self, x):
        st = self.voice.create_stream()
        st.accept_waveform(SR, x)
        st.input_finished()
        if not self.voice.is_ready(st):
            return None
        v = np.asarray(self.voice.compute(st), np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def new_vad(self):
        c = sherpa_onnx.VadModelConfig()
        c.silero_vad.model = ModelStore.path("vad")
        c.silero_vad.threshold = SPEECH_THRESHOLD
        c.silero_vad.min_silence_duration = 0.45
        c.silero_vad.min_speech_duration = 0.25
        c.silero_vad.max_speech_duration = MAX_LIVE_SEGMENT
        c.sample_rate = SR
        return sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=60)

    def diarize(self, x, speakers, progress):
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=ModelStore.path("turns")), num_threads=self.threads),
            embedding=self.voice_cfg,
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=speakers or -1, threshold=REFINE_THRESHOLD),
            min_duration_on=0.3, min_duration_off=0.5)
        d = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        return [(s.start, s.end, s.speaker) for s in
                d.process(x, callback=lambda a, b: progress(a / max(b, 1))).sort_by_start_time()]


class LiveSpeakers:
    """Assigns each new utterance to the closest known voice, or creates a new one."""
    def __init__(self, prefix):
        self.prefix, self.sums, self.last = prefix, [], None

    def assign(self, v, dur):
        if v is None:
            return self.last or f"{self.prefix} 1"
        sims = [float(v @ (s / np.linalg.norm(s))) for s in self.sums]
        best = int(np.argmax(sims)) if sims else -1
        # Very short utterances make unreliable fingerprints: never found a new speaker on them.
        if best < 0 or (sims[best] < LIVE_SPEAKER_SIM and dur >= 1.5):
            self.sums.append(v * dur)
            best = len(self.sums) - 1
        elif sims[best] >= LIVE_SPEAKER_SIM and dur >= 1.0:
            self.sums[best] = self.sums[best] + v * dur
        self.last = f"{self.prefix} {best + 1}"
        return self.last


# ------------------------------------------------------------------ audio
class Resampler:
    """Streaming: low-pass filter, then pick samples at 16 kHz positions."""
    def __init__(self, rate):
        self.step = rate / SR
        n = np.arange(-48, 49)
        fc = min(0.5, 7600 / rate)
        h = np.sinc(2 * fc * n) * np.blackman(len(n))
        self.h = (h / h.sum()).astype(np.float32)
        self.tail = np.zeros(len(n) - 1, np.float32)
        self.pos, self.prev = 0.0, np.zeros(1, np.float32)

    def __call__(self, x):
        if self.step == 1 or not len(x):
            return x
        buf = np.concatenate([self.tail, x])
        self.tail = buf[-(len(self.h) - 1):]
        y = np.concatenate([self.prev, np.convolve(buf, self.h, "valid")])
        idx = np.arange(self.pos, len(y) - 1, self.step)
        out = np.interp(idx, np.arange(len(y)), y).astype(np.float32)
        self.pos = (idx[-1] + self.step if len(idx) else self.pos) - (len(y) - 1)
        self.prev = y[-1:]
        return out


class Source:
    """One audio channel ('system' or 'mic') on a wall-clock timeline."""
    def __init__(self, name, engine, folder, t0):
        self.name, self.t0 = name, t0
        self.raw = collections.deque()
        self.fmt = (SR, 1)
        self.resample = Resampler(SR)
        self.vad = engine.new_vad()
        self.pending = np.zeros(0, np.float32)
        self.count, self.level = 0, 0.0
        self.recent = np.zeros(0, np.float32)    # last 40 s, to add context around each utterance
        self.done = 0
        self.muted, self.last_sound = False, t0
        self.wav = wave.open(str(folder / f"{name}.wav"), "wb")
        self.wav.setnchannels(1); self.wav.setsampwidth(2); self.wav.setframerate(SR)

    def set_format(self, rate, channels):
        self.raw.clear()
        self.fmt, self.resample = (rate, channels), Resampler(rate)

    def pump(self, final=False):
        """Move captured audio into the WAV file and the speech detector."""
        parts = []
        while self.raw:
            parts.append(self.raw.popleft())
        x = np.zeros(0, np.float32)
        if parts:
            x = np.frombuffer(b"".join(parts), np.int16).astype(np.float32) / 32768
            x = self.resample(x.reshape(-1, self.fmt[1]).mean(axis=1))
            if self.muted:
                x = np.zeros_like(x)
        peak = float(np.abs(x).max()) if len(x) else 0.0
        self.level = max(peak, self.level * 0.6)
        if peak > 0.003:
            self.last_sound = time.monotonic()
        # Windows sends NO loopback data while nothing is playing. Fill those gaps with
        # silence, otherwise every later timestamp would drift.
        lag = (time.monotonic() - self.t0) - (self.count + len(x)) / SR
        if lag > 0.5:
            x = np.concatenate([np.zeros(int(min(lag - 0.2, 20) * SR), np.float32), x])
        if len(x):
            self.count += len(x)
            self.wav.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            buf = np.concatenate([self.pending, x])
            n = len(buf) // 512 * 512
            for i in range(0, n, 512):
                self.vad.accept_waveform(buf[i:i + 512])
            self.pending = buf[n:]
            self.recent = np.concatenate([self.recent, x])[-40 * SR:]
        if final:
            self.vad.flush()
        while not self.vad.empty():
            seg = self.vad.front
            a, b = seg.start, seg.start + len(seg.samples)
            self.vad.pop()
            # The detector trims soft first and last syllables, so take a little more audio.
            base = self.count - len(self.recent)
            lo, hi = max(base, a - PAD, self.done), min(self.count, b + PAD)
            self.done = b
            yield a / SR, self.recent[lo - base:hi - base].copy()


class Capture(threading.Thread):
    """Owns every PyAudio call: Windows audio objects belong to the thread that made them."""
    def __init__(self):
        super().__init__(daemon=True)
        self.cmd, self.devices, self.error = queue.Queue(), {"system": [], "mic": []}, ""
        self.streams, self.want, self.pa, self.lib = {}, None, None, None
        self.start()

    def call(self, name, *args):
        done = {"e": threading.Event()}
        self.cmd.put((name, args, done))
        if not done["e"].wait(20):
            raise RuntimeError("Windows audio did not respond. Close and reopen this app.")
        if "err" in done:
            raise RuntimeError(done["err"])

    def run(self):
        try:
            import pyaudiowpatch
            self.lib = pyaudiowpatch
        except ImportError:
            self.error = ("Audio capture is not installed. Run: py -m pip install PyAudioWPatch"
                          if os.name == "nt" else "Live capture works on Windows only.")
        while True:
            try:
                name, args, done = self.cmd.get(timeout=2)
            except queue.Empty:
                self.watch()
                continue
            try:
                if not self.lib:
                    raise RuntimeError(self.error)
                getattr(self, "do_" + name)(*args)
            except Exception as e:
                done["err"] = str(e) or type(e).__name__
            done["e"].set()

    def reopen_library(self):
        # PortAudio only sees newly plugged devices after a restart.
        if self.pa:
            self.pa.terminate()
        self.pa = self.lib.PyAudio()

    def do_scan(self):
        if self.want:
            return
        self.reopen_library()
        api = self.pa.get_host_api_info_by_type(self.lib.paWASAPI)["index"]
        self.devices = {
            "system": [d["name"] for d in self.pa.get_loopback_device_info_generator()],
            "mic": [d["name"] for d in self.pa.get_device_info_generator_by_host_api(host_api_index=api)
                    if d["maxInputChannels"] > 0 and not d.get("isLoopbackDevice")]}

    def do_open(self, sources, chosen):
        self.close_streams()
        self.reopen_library()
        self.want = (sources, chosen)
        problems = []
        for kind, src in sources.items():
            try:
                self.open_one(kind, src, chosen.get(kind) or "")
            except Exception as e:
                problems.append(f"{'System audio' if kind == 'system' else 'Microphone'}: {e or type(e).__name__}")
        self.error = " | ".join(problems)
        if not self.streams:
            self.want = None
            raise RuntimeError(self.error or "No audio device could be opened.")

    def open_one(self, kind, src, name):
        if kind == "system":
            devs = list(self.pa.get_loopback_device_info_generator())
            dev = next((d for d in devs if d["name"] == name), None) or self.pa.get_default_wasapi_loopback()
        else:
            api = self.pa.get_host_api_info_by_type(self.lib.paWASAPI)["index"]
            devs = list(self.pa.get_device_info_generator_by_host_api(host_api_index=api))
            dev = next((d for d in devs if d["name"] == name and d["maxInputChannels"] > 0), None) \
                or self.pa.get_default_wasapi_device(d_in=True)
        rate, ch = int(dev["defaultSampleRate"]), int(dev["maxInputChannels"])
        src.set_format(rate, ch)

        def on_audio(data, frames, info, status):
            src.raw.append(data)
            return None, self.lib.paContinue

        self.streams[kind] = self.pa.open(format=self.lib.paInt16, channels=ch, rate=rate, input=True,
                                          input_device_index=dev["index"], frames_per_buffer=rate // 20,
                                          stream_callback=on_audio)
        log("capturing", kind, "from", dev["name"], rate, "Hz", ch, "ch")

    def watch(self):
        """Reopen audio if a device vanished (headset unplugged, dock removed)."""
        if not self.want:
            return
        try:
            dead = len(self.streams) < len(self.want[0]) or any(not s.is_active() for s in self.streams.values())
        except Exception:
            dead = True
        if dead:
            log("audio device changed, reconnecting")
            want = self.want
            try:
                self.do_open(*want)
            except Exception as e:
                self.want, self.error = want, str(e)

    def close_streams(self):
        for s in self.streams.values():
            try:
                s.stop_stream(); s.close()
            except Exception:
                pass
        self.streams = {}

    def do_close(self):
        self.want, self.error = None, ""
        self.close_streams()


class FakeCapture:
    """--simulate: plays WAV files into the app in real time, for testing without a meeting."""
    def __init__(self, files):
        self.files, self.error, self.devices, self.on = files, "", {"system": [], "mic": []}, False

    def call(self, name, *args):
        if name == "open":
            self.on = True
            for kind, src in args[0].items():
                if self.files.get(kind):
                    threading.Thread(target=self.play, args=(src, self.files[kind]), daemon=True).start()
        elif name == "close":
            self.on = False

    def play(self, src, path):
        with wave.open(path) as w:
            src.set_format(w.getframerate(), w.getnchannels())
            n, t0, i = w.getframerate() // 20, time.monotonic(), 0
            while self.on and (d := w.readframes(n)):
                src.raw.append(d)
                i += 1
                time.sleep(max(0, t0 + i * 0.05 - time.monotonic()))


# ------------------------------------------------------------------ the app
def hms(t, sep=None):
    ms = int(round(t * 1000))
    s = f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}"
    return s + (f"{sep}{ms % 1000:03d}" if sep else "")


def same_words(a, b):
    a, b = (re.sub(r"[^\w ]", "", t.lower()).split() for t in (a, b))
    if min(len(a), len(b)) < 3:
        return False
    m = sum(x.size for x in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return m / min(len(a), len(b)) > 0.65


class App:
    DEFAULTS = {"model": "turbo", "lang": "id,en", "mic_mode": "me", "system_dev": "", "mic_dev": ""}
    CHOICES = {"model": ("base", "small", "turbo"), "lang": ("id,en", "id", "en", "auto"),
               "mic_mode": ("me", "room", "off")}

    def __init__(self, capture):
        self.capture = capture
        self.lock = threading.RLock()
        self.phase, self.message = "loading", "Starting"      # loading|ready|recording|finishing|refining|error
        self.engine, self.session, self.version = None, None, 0
        self.jobs, self.partial, self.partial_text = queue.Queue(), None, {}
        self.busy, self.backlog, self.cancel = False, 0.0, False
        self.sources, self.t0, self.partial_ready_at = {}, 0, 0
        self.settings = dict(self.DEFAULTS)
        try:
            self.settings.update(self.valid(json.loads((DATA / "settings.json").read_text("utf-8"))))
        except (OSError, ValueError):
            pass
        threading.Thread(target=self.worker, daemon=True).start()
        self.load_engine()

    def valid(self, d):
        return {k: v for k, v in d.items() if k in self.DEFAULTS and isinstance(v, str)
                and v in self.CHOICES.get(k, (v,))}

    def bump(self):
        self.version += 1

    # ---- models
    def load_engine(self):
        self.phase, self.message = "loading", "Loading models"

        def go():
            try:
                self.engine = Engine(self.settings["model"], lambda m: setattr(self, "message", m))
                self.phase, self.message = "ready", ""
                log("ready, model:", self.settings["model"])
            except Exception as e:
                traceback.print_exc()
                self.phase, self.message = "error", f"Could not load models: {e}"
        threading.Thread(target=go, daemon=True).start()

    def update_settings(self, d):
        d = self.valid(d)
        if self.phase not in ("ready", "error"):
            raise RuntimeError("Settings can be changed when nothing is running.")
        reload = d.get("model", self.settings["model"]) != self.settings["model"] or self.phase == "error"
        self.settings.update(d)
        (DATA / "settings.json").write_text(json.dumps(self.settings), "utf-8")
        if reload:
            self.load_engine()

    # ---- recording
    def start(self):
        with self.lock:
            if self.phase != "ready":
                raise RuntimeError("Not ready yet.")
            now = datetime.now()
            folder = SESSIONS / now.strftime("%Y-%m-%d_%H-%M-%S")
            folder.mkdir(parents=True)
            self.t0 = time.monotonic()
            kinds = ["system"] + (["mic"] if self.settings["mic_mode"] != "off" else [])
            self.sources = {k: Source(k, self.engine, folder, self.t0) for k in kinds}
            try:
                self.capture.call("open", self.sources, {k: self.settings[k + "_dev"] for k in kinds})
            except Exception:
                for s in self.sources.values():
                    s.wav.close()
                shutil.rmtree(folder, ignore_errors=True)
                raise
            self.session = {"id": folder.name, "started": now.isoformat(timespec="seconds"), "duration": 0,
                            "mic_mode": self.settings["mic_mode"], "refined": False, "names": {},
                            "segments": [], "next": 1}
            self.speakers = {"system": LiveSpeakers("Speaker"), "mic": LiveSpeakers("Room")}
            self.partial_text, self.backlog = {}, 0.0
            self.phase = "recording"
            self.save()
            threading.Thread(target=self.pump_loop, daemon=True).start()

    def stop(self):
        with self.lock:
            if self.phase != "recording":
                return
            self.phase, self.message = "finishing", "Finishing the last sentences"

    def pump_loop(self):
        try:
            while self.phase == "recording":
                time.sleep(0.1)
                self.pump_once()
        except Exception as e:
            traceback.print_exc()
            self.capture.error = f"Recording stopped: {e}"
            self.stop()
        try:
            self.capture.call("close")
        except Exception as e:
            log("closing audio:", e)
        try:
            self.pump_once(final=True)
        except Exception:
            traceback.print_exc()
        for s in self.sources.values():
            s.wav.close()
        self.session["duration"] = max(s.count for s in self.sources.values()) / SR
        self.jobs.join()
        self.partial, self.partial_text = None, {}
        self.save()
        self.phase, self.message = "ready", ""
        self.bump()

    def pump_once(self, final=False):
        for s in self.sources.values():
            for start, x in s.pump(final):
                self.backlog += len(x) / SR
                self.partial_text.pop(s.name, None)
                self.jobs.put((s.name, start, x))
        # Grey "typing" preview of an unfinished sentence, only when the CPU has time for it.
        if not final and not self.busy and self.jobs.empty() and time.monotonic() > self.partial_ready_at:
            for s in sorted(self.sources.values(), key=lambda s: -s.level):
                if s.vad.is_speech_detected():
                    x = np.array(s.vad.current_segment.samples, np.float32)
                    if len(x) > SR:
                        self.partial = (s.name, x)
                        break

    def worker(self):
        while True:
            try:
                job = self.jobs.get(timeout=0.1)
            except queue.Empty:
                p, self.partial = self.partial, None
                if p and self.phase == "recording":
                    self.busy, t = True, time.monotonic()
                    try:
                        text, _ = self.engine.transcribe(p[1], self.settings["lang"])
                        if self.jobs.empty():
                            self.partial_text = {p[0]: text}
                    except Exception:
                        traceback.print_exc()
                    self.partial_ready_at = time.monotonic() + max(1.0, time.monotonic() - t)
                    self.busy = False
                continue
            self.busy = True
            try:
                self.handle(*job)
            except Exception:
                traceback.print_exc()
            self.backlog = max(0.0, self.backlog - len(job[2]) / SR)
            self.busy = False
            self.jobs.task_done()

    def handle(self, source, start, x):
        text, lang = self.engine.transcribe(x, self.settings["lang"])
        if not text:
            return
        dur = len(x) / SR
        if source == "mic" and self.session["mic_mode"] == "me":
            who = "Me"
        else:
            who = self.speakers[source].assign(self.engine.fingerprint(x), dur)
        seg = {"source": source, "speaker": who, "start": round(start, 2), "end": round(start + dur, 2),
               "lang": lang, "text": text}
        with self.lock:
            self.add(self.session, seg)
        self.save()

    @staticmethod
    def add(session, seg):
        """Insert in time order; drop microphone echo of what the loudspeakers just played."""
        segs = session["segments"]
        for o in [o for o in segs[-12:] if o["source"] != seg["source"]
                  and o["start"] < seg["end"] + 1 and seg["start"] < o["end"] + 1]:
            if same_words(o["text"], seg["text"]):
                if seg["source"] == "mic":
                    return
                segs.remove(o)
        seg["id"] = session["next"]
        session["next"] += 1
        segs.append(seg)
        segs.sort(key=lambda s: s["start"])

    def save(self):
        with self.lock:
            if not self.session:
                return
            self.bump()
            p = SESSIONS / self.session["id"] / "transcript.json"
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.session, ensure_ascii=False, indent=1), "utf-8")
            os.replace(tmp, p)

    # ---- refine: slower second pass over the full recording
    def refine(self, count):
        with self.lock:
            if self.phase != "ready" or not self.session:
                raise RuntimeError("Open a finished recording first.")
            if not (SESSIONS / self.session["id"] / "system.wav").exists():
                raise RuntimeError("The audio of this recording was deleted, so it cannot be refined.")
            self.phase, self.message, self.cancel = "refining", "Finding who spoke when", False
        threading.Thread(target=self.refine_run, args=(count,), daemon=True).start()

    def refine_run(self, count):
        try:
            old, folder, turns = self.session, SESSIONS / self.session["id"], []
            for kind in ("system", "mic"):
                if not (folder / f"{kind}.wav").exists():
                    continue
                with wave.open(str(folder / f"{kind}.wav")) as w:
                    x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
                found = self.speech_regions(x)
                if not found:
                    continue
                if kind == "mic" and old["mic_mode"] == "me":
                    parts = [(a, b, "Me") for a, b in found]
                else:
                    label = "system audio" if kind == "system" else "microphone"

                    def prog(f):
                        self.message = f"Finding who spoke when in {label}: {f:.0%}"
                        return 1 if self.cancel else 0
                    parts = self.engine.diarize(x, count if kind == "system" else 0, prog)
                    if self.cancel:
                        raise InterruptedError
                    parts = self.name_clusters(parts, [s for s in old["segments"] if s["source"] == kind],
                                               "Speaker" if kind == "system" else "Room")
                turns += [(a, b, who, kind, x) for a, b, who in self.split_long(self.merge(parts), x)]
            new = dict(old, segments=[], next=1, refined=True)
            turns.sort(key=lambda t: t[0])
            for i, (a, b, who, kind, x) in enumerate(turns):
                if self.cancel:
                    raise InterruptedError
                self.message = f"Transcribing again: {i / len(turns):.0%}"
                clip = x[max(0, int((a - 0.1) * SR)):int((b + 0.15) * SR)]
                text, lang = self.engine.transcribe(clip, self.settings["lang"])
                if text:
                    self.add(new, {"source": kind, "speaker": who, "start": round(a, 2), "end": round(b, 2),
                                   "lang": lang, "text": text})
            with self.lock:
                p = folder / "transcript.json"
                if not old["refined"]:
                    shutil.copy(p, folder / "transcript.live.json")
                self.session = new
            self.save()
        except InterruptedError:
            pass
        except Exception as e:
            traceback.print_exc()
            self.capture.error = f"Refining failed, your transcript is unchanged: {e}"
        self.phase, self.message = "ready", ""
        self.bump()

    def speech_regions(self, x):
        vad, out = self.engine.new_vad(), []

        def drain():
            while not vad.empty():
                s = vad.front
                out.append((s.start / SR, (s.start + len(s.samples)) / SR))
                vad.pop()
        for i in range(0, len(x) - 511, 512):
            vad.accept_waveform(x[i:i + 512])
            drain()
        vad.flush()
        drain()
        return out

    @staticmethod
    def merge(parts, gap=1.0):
        out = []
        for a, b, who in parts:
            if out and out[-1][2] == who and a - out[-1][1] < gap:
                out[-1] = (out[-1][0], max(b, out[-1][1]), who)
            else:
                out.append((a, b, who))
        return out

    @staticmethod
    def split_long(parts, x, limit=20.0):
        """Whisper handles up to 30 s at once: cut long turns at their quietest moment."""
        for a, b, who in parts:
            while b - a > limit:
                lo = int((a + limit - 8) * SR)
                w = x[lo:int((a + limit) * SR)]
                w = w[:len(w) // 1600 * 1600].reshape(-1, 1600)
                cut = (lo + (int(np.argmin((w ** 2).mean(axis=1))) + 0.5) * 1600) / SR
                yield a, cut, who
                a = cut
            yield a, b, who

    @staticmethod
    def name_clusters(parts, live, prefix):
        """Keep the names you already gave: match each voice to the live speaker it overlaps most."""
        score = collections.Counter()
        for a, b, c in parts:
            for s in live:
                score[c, s["speaker"]] += max(0, min(b, s["end"]) - max(a, s["start"]))
        names, used = {}, set()
        for (c, who), v in score.most_common():
            if v > 0 and c not in names and who not in used:
                names[c] = who
                used.add(who)
        n = 1
        for _, _, c in parts:
            if c not in names:
                while f"{prefix} {n}" in used:
                    n += 1
                names[c] = f"{prefix} {n}"
                used.add(names[c])
        return [(a, b, names[c]) for a, b, c in parts]

    # ---- history and export
    def history(self):
        out = []
        for p in sorted(SESSIONS.glob("*/transcript.json"), reverse=True)[:200]:
            out.append({"id": p.parent.name})
        return out

    def folder(self, sid):
        if not re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", sid or "") or not (SESSIONS / sid).is_dir():
            raise RuntimeError("Recording not found.")
        return SESSIONS / sid

    def open(self, sid):
        with self.lock:
            if self.phase != "ready":
                raise RuntimeError("Finish the current recording first.")
            f = self.folder(sid)
            self.session = json.loads((f / "transcript.json").read_text("utf-8"))
            if not self.session["duration"] and (f / "system.wav").exists():   # app was closed mid-recording
                self.session["duration"] = (f / "system.wav").stat().st_size / 2 / SR
            self.bump()

    def delete(self, sid, audio_only):
        with self.lock:
            f = self.folder(sid)
            if self.phase != "ready":
                raise RuntimeError("Finish the current recording first.")
            if audio_only:
                for w in f.glob("*.wav"):
                    w.unlink()
            else:
                shutil.rmtree(f)
                if self.session and self.session["id"] == sid:
                    self.session = None
            self.bump()

    def rename(self, seg_id, name, everywhere):
        name = re.sub(r"\s+", " ", name).strip()[:60]
        if not name or not self.session:
            return
        with self.lock:
            seg = next(s for s in self.session["segments"] if s["id"] == seg_id)
            if everywhere:
                self.session["names"][seg["speaker"]] = name
            else:   # reuse the voice that already has this name, if there is one
                known = {self.name_of(self.session, s): s["speaker"] for s in self.session["segments"]}
                seg["speaker"] = known.get(name, name)
        self.save()

    @staticmethod
    def name_of(session, seg):
        return session["names"].get(seg["speaker"], seg["speaker"])

    def export(self, kind):
        with self.lock:
            s = json.loads(json.dumps(self.session))
        rows = [(g["start"], g["end"], self.name_of(s, g), g["text"], g["lang"]) for g in s["segments"]]
        if kind == "json":
            return json.dumps({"started": s["started"], "duration": s["duration"], "segments": [
                dict(zip(("start", "end", "speaker", "text", "language"), r)) for r in rows]},
                ensure_ascii=False, indent=2)
        if kind == "srt":
            return "\n".join(f"{i}\n{hms(a, ',')} --> {hms(b, ',')}\n{w}: {t}\n"
                             for i, (a, b, w, t, _) in enumerate(rows, 1))
        t0 = datetime.fromisoformat(s["started"])
        people = ", ".join(dict.fromkeys(r[2] for r in rows))
        head = (f"Meeting transcript\nStarted: {t0:%Y-%m-%d %H:%M:%S}\nDuration: {hms(s['duration'])}\n"
                f"Speakers: {people}\n\n")
        return head + "\n".join(f"[{hms(a)}] {w}: {t}" for a, _, w, t, _ in rows) + "\n"

    def state(self, v):
        now = time.monotonic()
        rec = self.phase == "recording"
        sys_src = self.sources.get("system")
        out = {"phase": self.phase, "message": self.message, "error": self.capture.error, "v": self.version,
               "elapsed": now - self.t0 if rec else 0, "backlog": round(self.backlog, 1),
               "levels": {k: s.level for k, s in self.sources.items()} if rec else {},
               "muted": bool(rec and "mic" in self.sources and self.sources["mic"].muted),
               "quiet": bool(rec and sys_src and now - sys_src.last_sound > 30),
               "partial": [{"source": k, "text": t} for k, t in dict(self.partial_text).items()] if rec else [],
               "settings": self.settings, "devices": self.capture.devices}
        if v != self.version:
            with self.lock:
                s = self.session
                out["session"] = s and dict(s, segments=[dict(g, name=self.name_of(s, g)) for g in s["segments"]],
                                            has_audio=(SESSIONS / s["id"] / "system.wav").exists())
                out["history"] = self.history()
                return json.dumps(out)
        return json.dumps(out)

    def action(self, name, d):
        if name == "start": self.start()
        elif name == "stop": self.stop()
        elif name == "mute":
            if "mic" in self.sources:
                self.sources["mic"].muted = bool(d.get("on"))
        elif name == "reconnect":
            if self.phase == "recording":
                self.capture.call("open", self.sources, {k: self.settings[k + "_dev"] for k in self.sources})
        elif name == "scan": self.capture.call("scan")
        elif name == "settings": self.update_settings(d)
        elif name == "refine": self.refine(max(0, min(20, int(d.get("speakers") or 0))))
        elif name == "cancel": self.cancel = True
        elif name == "open": self.open(d.get("id"))
        elif name == "delete": self.delete(d.get("id"), bool(d.get("audio_only")))
        elif name == "rename": self.rename(int(d["id"]), str(d["name"]), bool(d.get("everywhere")))
        else: raise RuntimeError("Unknown action")


# ------------------------------------------------------------------ local web page
def make_handler(app, token, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, ctype="application/json", code=200, extra=()):
            body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            # The browser itself blocks this page from contacting any other server.
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                             "script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; "
                             "base-uri 'none'; form-action 'none'")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            """Only this PC's browser holding the private key; blocks other sites and other users."""
            if self.headers.get("Host") != f"127.0.0.1:{port}":
                return False
            m = re.search(r"mt_key=([\w-]+)", self.headers.get("Cookie") or "")
            return bool(m and hmac.compare_digest(m[1], token))

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/" and hmac.compare_digest(q.get("key", "").encode(), token.encode()):
                return self.reply("", "text/html", 302, [("Location", "/"), (
                    "Set-Cookie", f"mt_key={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=31536000")])
            if not self.allowed():
                return self.reply("Open the address shown in the Meeting Transcriber window.", "text/plain", 403)
            if u.path == "/":
                return self.reply(PAGE, "text/html")
            if u.path == "/api/state":
                return self.reply(app.state(int(q.get("v", -1))))
            if u.path == "/api/export" and app.session and q.get("as") in ("txt", "srt", "json"):
                return self.reply(app.export(q["as"]), "text/plain", 200, [(
                    "Content-Disposition", f'attachment; filename="meeting_{app.session["id"]}.{q["as"]}"')])
            self.reply("Not found", "text/plain", 404)

        def do_POST(self):
            if not self.allowed() or self.headers.get("X-Local") != "1":
                return self.reply("{}", code=403)
            try:
                n = min(int(self.headers.get("Content-Length") or 0), 100000)
                app.action(self.path.removeprefix("/api/"), json.loads(self.rfile.read(n) or b"{}"))
                self.reply('{"ok":true}')
            except Exception as e:
                self.reply(json.dumps({"error": str(e) or type(e).__name__}), code=400)
    return Handler


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Meeting Transcriber</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f5;--card:#fff;--ink:#1c2321;--dim:#5d6864;--line:#dde2de;--go:#0b6b57;--goink:#fff;--rec:#b3261e;--warn:#7a4b00;--warnbg:#fdf1d8}
@media(prefers-color-scheme:dark){:root{--bg:#141816;--card:#1c211f;--ink:#e6ebe8;--dim:#9aa6a1;--line:#2f3734;--go:#6fd3b8;--goink:#0c1f1a;--rec:#ff8a80;--warn:#ffd68a;--warnbg:#3a2e14}}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Segoe UI",system-ui,sans-serif;height:100vh;display:grid;grid-template:auto 1fr/264px 1fr}
button,select,input{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:7px;padding:6px 12px;min-height:36px}
button{cursor:pointer}button:hover:not(:disabled){border-color:var(--dim)}button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:2px solid var(--go);outline-offset:2px}
header{grid-column:1/3;display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;padding:12px 20px;background:var(--card);border-bottom:1px solid var(--line)}
#main{background:var(--go);color:var(--goink);border-color:transparent;font-weight:600;min-width:150px}
#main.rec{background:none;color:var(--rec);border-color:var(--rec)}
#clock{font-variant-numeric:tabular-nums;font-size:20px;font-weight:600}
#status{color:var(--dim);flex:1;min-width:160px}
.meter{display:flex;align-items:center;gap:7px;font-size:13px;color:var(--dim)}.meter div{width:76px;height:6px;border-radius:3px;background:var(--line);overflow:hidden}.meter i{display:block;height:100%;width:0;background:var(--go)}
aside{border-right:1px solid var(--line);padding:16px 20px;overflow:auto;font-size:14px}
aside label{display:block;margin-bottom:12px;color:var(--dim)}aside select{display:block;width:100%;margin-top:3px;color:var(--ink)}
h2{font-size:14px;margin:22px 0 6px}
#hist button{display:block;width:100%;text-align:left;border-color:transparent;background:none;padding:5px 8px;font-variant-numeric:tabular-nums}#hist button[aria-current=true]{background:var(--card);border-color:var(--line);font-weight:600}
main{overflow:auto;display:flex;flex-direction:column}
#note{background:var(--warnbg);color:var(--warn);padding:9px 24px;display:flex;gap:14px;align-items:center;justify-content:space-between}
#tools{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:12px 24px;border-bottom:1px solid var(--line);font-size:14px;position:sticky;top:0;background:var(--bg)}#tools input{width:72px}#tools .sp{flex:1}
#log{padding:12px 24px 80px;max-width:900px;width:100%}
.row{display:grid;grid-template-columns:76px 1fr;gap:2px 12px;padding:4px 0}.row.new{padding-top:14px}
.row time{color:var(--dim);font-size:13px;line-height:25px;font-variant-numeric:tabular-nums}
.who{grid-column:2;justify-self:start;border:0;background:none;padding:0;min-height:24px;font-weight:600;font-size:14px}.who:hover{text-decoration:underline}
.row p{margin:0;grid-column:2;overflow-wrap:anywhere}.row.new time{grid-row:2}
.live p{color:var(--dim)}
#empty{padding:56px 24px;max-width:560px;color:var(--dim)}#empty b{color:var(--ink);font-size:19px;display:block;margin-bottom:6px}
dialog{border:1px solid var(--line);border-radius:12px;background:var(--card);color:var(--ink);padding:20px;width:min(400px,92vw)}dialog::backdrop{background:#0007}
dialog input{width:100%;margin:6px 0 14px}dialog div{display:flex;flex-wrap:wrap;gap:8px}
@media(max-width:760px){body{display:block;height:auto}aside{border:0;border-bottom:1px solid var(--line)}#log,#tools,#note{padding-left:16px;padding-right:16px}.row{grid-template-columns:62px 1fr}}
</style>
<header><button id="main" disabled>Start recording</button><span id="clock" hidden>00:00:00</span>
<span id="status" role="status"></span>
<span class="meter" id="ms" hidden>Meeting<div><i></i></div></span><span class="meter" id="mm" hidden>Mic<div><i></i></div></span>
<button id="mute" hidden>Mute my mic</button></header>
<aside>
<label>Language<select id="lang"><option value="id,en">Indonesian + English</option><option value="id">Indonesian only</option><option value="en">English only</option><option value="auto">Detect any language</option></select></label>
<label>Accuracy<select id="model"><option value="turbo">Best (turbo, 540 MB)</option><option value="small">Lighter (small, 610 MB)</option><option value="base">Fastest (base, 200 MB)</option></select></label>
<label>My microphone<select id="mic_mode"><option value="me">Just me</option><option value="room">Several people in my room</option><option value="off">Do not record</option></select></label>
<label>Meeting sound from<select id="system_dev"></select></label>
<label>Microphone device<select id="mic_dev"></select></label>
<button id="scan">Refresh devices</button>
<h2>Recordings</h2><div id="hist"></div></aside>
<main><div id="note" role="alert" hidden><span></span><button id="recon">Reconnect audio</button></div>
<div id="tools" hidden><label>Other people on the call <input id="count" type="number" min="1" max="20" placeholder="auto"></label><button id="refine">Refine speakers</button><button id="cancel" hidden>Cancel</button><span class="sp"></span>
<button data-x="txt">Save TXT</button><button data-x="srt">SRT</button><button data-x="json">JSON</button><button id="delaudio">Delete audio</button><button id="del">Delete</button></div>
<div id="empty"></div><div id="log"></div></main>
<dialog id="dlg"><form method="dialog"><label>Speaker name<input id="nm" maxlength="60" autocomplete="off"></label><div><button value="all">Rename everywhere</button><button value="one">Only this line</button><button value="">Cancel</button></div></form></dialog>
<script>
const $=s=>document.querySelector(s),light=['#0b6b57','#8a3b12','#3b4fa8','#8c2a6b','#5b6400','#a1262b','#1f6a8c','#6a4a9c'],dark=['#6fd3b8','#ffb38a','#a9b8ff','#f5a3d6','#d3dc6a','#ff9c9c','#8fd0ee','#cbb2f5'];
let v=-1,ses=null,st={},down=0;const fmt=t=>{t=Math.floor(t);return[t/3600,t/60%60,t%60].map(n=>String(Math.floor(n)).padStart(2,'0')).join(':')};
async function api(n,d={}){const r=await fetch('/api/'+n,{method:'POST',headers:{'X-Local':'1'},body:JSON.stringify(d)}),j=await r.json();if(!r.ok)alert(j.error||'That did not work.');poll(true);return r.ok}
function el(t,c,x){const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e}
function row(s,first,color){const r=el('div','row'+(first?' new':''));if(first){const b=el(s.id?'button':'span','who',s.name);b.style.color=color;if(s.id){b.title='Rename';b.onclick=()=>rename(s)}r.append(b)}
r.append(el('time','',s.start==null?'':fmt(s.start)),el('p','',s.text));return r}
function draw(){const L=$('#log'),M=$('main'),end=M.scrollHeight-M.scrollTop-M.clientHeight<140,pal=matchMedia('(prefers-color-scheme:dark)').matches?dark:light,names=[];
const f=document.createDocumentFragment();let last=null;
for(const s of ses?ses.segments:[]){if(!names.includes(s.name))names.push(s.name);f.append(row(s,s.name!==last,pal[names.indexOf(s.name)%pal.length]));last=s.name}
for(const p of st.partial||[])if(p.text){const r=row({name:p.source==='mic'?'Mic':'Meeting',text:p.text+' …'},true,'var(--dim)');r.classList.add('live');f.append(r)}
L.replaceChildren(f);if(end&&st.phase==='recording')M.scrollTop=M.scrollHeight}
function rename(s){$('#nm').value=s.name;const d=$('#dlg');d.returnValue='';d.onclose=()=>{if(d.returnValue)api('rename',{id:s.id,name:$('#nm').value,everywhere:d.returnValue==='all'})};d.showModal();$('#nm').select()}
function opts(sel,list,val){const k=JSON.stringify([list,val]);if(sel.dataset.k===k)return;sel.dataset.k=k;const all=val&&!list.includes(val)?[...list,val]:list;sel.replaceChildren(new Option('Windows default',''),...all.map(n=>new Option(n.replace(' [Loopback]',''),n)));sel.value=val}
let lastPart='',busy=false;
async function poll(now){if(busy&&!now)return;busy=true;try{const r=await fetch('/api/state?v='+v);if(!r.ok)throw 0;st=await r.json();down=0;const p=st.phase,rec=p==='recording',ready=p==='ready';
if('session'in st){ses=st.session;v=st.v;$('#hist').replaceChildren(...st.history.map(h=>{const b=el('button','',h.id.slice(0,10)+'  '+h.id.slice(11,16).replace('-',':'));b.setAttribute('aria-current',!!ses&&h.id===ses.id);b.onclick=()=>api('open',{id:h.id});return b}));if(!st.history.length)$('#hist').textContent='None yet.'}
const pt=JSON.stringify(st.partial);if('session'in st||pt!==lastPart){lastPart=pt;draw()}
$('#main').textContent=rec?'Stop':p==='error'?'Try again':'Start recording';$('#main').className=rec?'rec':'';$('#main').disabled=!(rec||ready||p==='error');
$('#clock').hidden=!rec;$('#clock').textContent=fmt(st.elapsed);
$('#status').textContent=rec?(st.backlog>25?'Text is '+Math.round(st.backlog)+' s behind. Nothing is lost.':'Recording. Everything stays on this PC.'):st.message||'Ready';
for(const[id,k]of[['#ms','system'],['#mm','mic']]){const m=$(id);m.hidden=!(rec&&k in st.levels);m.querySelector('i').style.width=Math.min(100,Math.sqrt(st.levels[k]||0)*100)+'%'}
$('#mute').hidden=!(rec&&'mic'in st.levels);$('#mute').textContent=st.muted?'Unmute my mic':'Mute my mic';$('#mute').setAttribute('aria-pressed',st.muted);
const n=st.error||(st.quiet?'No meeting sound for 30 seconds. If people are talking, the call may be playing on another device.':'');$('#note').hidden=!n;$('#note span').textContent=n;$('#recon').hidden=!rec;
for(const k of['lang','model','mic_mode','system_dev','mic_dev'])$('#'+k).disabled=!(ready||p==='error');$('#scan').disabled=!ready;
for(const k of['lang','model','mic_mode'])if(document.activeElement!==$('#'+k))$('#'+k).value=st.settings[k];
opts($('#system_dev'),st.devices.system,st.settings.system_dev);opts($('#mic_dev'),st.devices.mic,st.settings.mic_dev);
$('#tools').hidden=!ses||rec||p==='finishing';$('#cancel').hidden=p!=='refining';for(const b of document.querySelectorAll('#tools button:not(#cancel)'))b.disabled=!ready;
if(ses&&!ses.has_audio)$('#refine').disabled=$('#delaudio').disabled=true;
const e=$('#empty');e.hidden=!!(ses&&ses.segments.length)||(st.partial||[]).some(x=>x.text);if(!e.hidden)e.replaceChildren(el('b','',rec?'Listening':ses?'No speech was found':'Ready for your next meeting'),rec?'Text appears a few seconds after someone speaks.':ses?'Check that the meeting sound comes from the device selected on the left.':'Join the call in Meet, Zoom or Teams, then press Start recording. Click a speaker name to rename it.')
}catch(e){if(++down>3){$('#status').textContent='The app was closed. Start it again, then reload this page.';$('#main').disabled=true}}busy=false}
$('#main').onclick=()=>st.phase==='recording'?api('stop'):st.phase==='error'?api('settings',{}):api('start');
$('#mute').onclick=()=>api('mute',{on:!st.muted});$('#recon').onclick=()=>api('reconnect');$('#scan').onclick=()=>api('scan');
for(const k of['lang','model','mic_mode','system_dev','mic_dev'])$('#'+k).onchange=e=>api('settings',{[k]:e.target.value});
$('#refine').onclick=()=>api('refine',{speakers:$('#count').value});$('#cancel').onclick=()=>api('cancel');
$('#del').onclick=()=>confirm('Delete this transcript and its audio? This cannot be undone.')&&api('delete',{id:ses.id});
$('#delaudio').onclick=()=>confirm('Delete the audio and keep the transcript? You will not be able to refine it later.')&&api('delete',{id:ses.id,audio_only:true});
for(const b of document.querySelectorAll('[data-x]'))b.onclick=()=>{location.href='/api/export?as='+b.dataset.x};
poll();setInterval(poll,500);
</script></html>"""


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"   # on Windows, reuse would let two copies share a port


def main():
    ap = argparse.ArgumentParser(description="Private, offline meeting transcription")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--simulate", nargs="+", metavar="WAV", help="test with 16-bit WAV files: meeting.wav [mic.wav]")
    a = ap.parse_args()
    SESSIONS.mkdir(parents=True, exist_ok=True)
    key = DATA / "key.txt"
    if not key.exists():
        key.write_text(secrets.token_urlsafe(24))
        os.chmod(key, 0o600)
    token = key.read_text().strip()
    url = f"http://127.0.0.1:{a.port}/?key={token}"
    try:
        # 127.0.0.1 only: other computers on the network cannot connect.
        server = Server(("127.0.0.1", a.port), BaseHTTPRequestHandler)
    except OSError:
        print("Already running, or the port is in use. Opening it in the browser.\n"
              "If nothing loads, try: --port 8770")
        webbrowser.open(url)
        return
    cap = FakeCapture(dict(zip(("system", "mic"), a.simulate))) if a.simulate else Capture()
    try:
        cap.call("scan")
    except RuntimeError as e:
        cap.error = str(e)
    app = App(cap)
    server.RequestHandlerClass = make_handler(app, token, a.port)
    print(f"\nMeeting Transcriber is running. Keep this window open.\n\n  {url}\n\nPress Ctrl+C to quit.\n", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        app.stop()
        while app.phase == "finishing":
            time.sleep(0.2)


if __name__ == "__main__":
    main()
