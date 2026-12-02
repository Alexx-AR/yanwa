"""Part 3 - listening: microphone audio -> speech segments -> text -> "is this for Yanwa?"

    phone mic (Opus in the WebRTC stream) -> 16 kHz mono -> Silero VAD -> one utterance
        -> Whisper large-v3-turbo (language limited to en / ar / fr / es)
        -> wake word "Yanwa" at the start?  -> the rest is the question
           tap on the phone?                 -> the next utterance is the question

Privacy: audio is never saved. Speech that does not start with "Yanwa" (people talking nearby)
is transcribed only to look for the name, then thrown away - it is not stored or displayed.
"""
from __future__ import annotations

import importlib.util
import math
import os
import queue
import re
import threading
import time
import unicodedata
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np

from .arabizi import has_arabic

from . import config

SR = 16000
CHUNK = 512                      # Silero VAD works on 32 ms chunks at 16 kHz
START_PROB, STOP_PROB = 0.5, 0.35
END_SILENCE_S = 0.7              # this much quiet ends an utterance
PREROLL_S = 0.3                  # keep a little audio from before speech started
MIN_SPEECH_S, MAX_SPEECH_S = 0.35, 15.0
ARM_SECONDS = 8.0                # after "Yanwa" or a tap: how long we wait for the question
LANGS = ("en", "ar", "fr", "es")

# How Whisper may spell the name in each script. Matching is done on a simplified form
# (lower case, no accents/diacritics, no spaces or punctuation).
WAKE_LATIN = ("yanwa", "yenwa", "yanua", "yanuwa", "janwa", "yannwa", "yanoa", "yonwa", "yawna", "ianwa", "yanva",
              "yanwah", "yenua", "yanuah", "ianua")
# Arabic: exact spellings only - one letter away are common words ("يا نور", "يا نوم").
WAKE_ARABIC = ("يانوا", "يانوى", "يانوه", "ينوا", "يانوة", "ياانوا")


# ------------------------------------------------------------------ voice activity detection
class SileroVAD:
    """Silero VAD through onnxruntime: a 2 MB neural network that says, every 32 ms, how likely it
    is that someone is speaking. Runs on the CPU in ~0.1 ms per chunk. We load the ONNX file that
    ships inside the silero-vad package without importing the package (which would need PyTorch)."""

    def __init__(self) -> None:
        import onnxruntime as ort
        spec = importlib.util.find_spec("silero_vad")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("silero-vad is not installed (pip install silero-vad)")
        path = Path(list(spec.submodule_search_locations)[0]) / "data" / "silero_vad.onnx"
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), np.float32)
        self._context = np.zeros((1, 64), np.float32)

    def prob(self, chunk: np.ndarray) -> float:
        x = np.concatenate([self._context, chunk.reshape(1, -1).astype(np.float32)], axis=1)
        out, self._state = self.session.run(None, {"input": x, "state": self._state, "sr": np.array(SR, np.int64)})
        self._context = x[:, -64:]
        return float(out[0][0])


class Segmenter:
    """Turns a continuous audio stream into utterances (start of speech -> 0.7 s of quiet)."""

    def __init__(self, vad: SileroVAD, on_utterance: Callable[[np.ndarray], None]) -> None:
        self.vad = vad
        self.on_utterance = on_utterance
        self._buf = np.zeros(0, np.float32)
        self._pre: deque[np.ndarray] = deque(maxlen=int(PREROLL_S * SR / CHUNK))
        self._speech: list[np.ndarray] = []
        self._quiet = 0
        self.speaking = False
        self.level = 0.0  # last speech probability, shown on the dashboard

    def reset(self) -> None:
        self._buf = np.zeros(0, np.float32)
        self._pre.clear()
        self._speech = []
        self._quiet = 0
        self.speaking = False
        self.vad.reset()

    def feed(self, pcm: np.ndarray) -> None:
        self._buf = np.concatenate([self._buf, pcm])
        while len(self._buf) >= CHUNK:
            chunk, self._buf = self._buf[:CHUNK], self._buf[CHUNK:]
            p = self.vad.prob(chunk)
            self.level = p
            if not self.speaking:
                self._pre.append(chunk)
                if p >= START_PROB:
                    self.speaking = True
                    self._speech = list(self._pre)
                    self._quiet = 0
                continue
            self._speech.append(chunk)
            self._quiet = self._quiet + 1 if p < STOP_PROB else 0
            long_enough = len(self._speech) * CHUNK >= MAX_SPEECH_S * SR
            if self._quiet * CHUNK >= END_SILENCE_S * SR or long_enough:
                keep = len(self._speech) - max(0, self._quiet - 6)  # trim most of the trailing quiet
                audio = np.concatenate(self._speech[:keep])
                self._speech, self._quiet, self.speaking = [], 0, False
                self._pre.clear()
                self.vad.reset()
                if len(audio) >= MIN_SPEECH_S * SR:
                    self.on_utterance(audio)


# ------------------------------------------------------------------ speech to text
class SpeechRecognizer:
    """Whisper large-v3-turbo (OpenAI, MIT licence) on the GPU, running in a CHILD PROCESS
    (see stt_worker.py for why). Language limited to en/ar/fr/es; close calls are transcribed both
    ways; "Yanwa" is given as a spelling hint. Results come back with a confidence (avg log-prob)."""

    def __init__(self) -> None:
        self.fake = os.getenv("WOL_FAKE_MODELS") == "1"
        self.model_id = os.getenv("WOL_STT_MODEL", "openai/whisper-large-v3-turbo")
        self.status = "waiting"
        self._proc = None
        self._in = self._out = None
        self._uid = 0
        self._pending: dict[int, dict] = {}
        self.sv_status = "waiting"
        self.on_result: Callable[[dict], None] = lambda r: None

    def load(self) -> None:
        import multiprocessing as mp
        from . import stt_worker

        ctx = mp.get_context("spawn")  # Windows' only option anyway; also safe with CUDA
        self._in, self._out = ctx.Queue(maxsize=8), ctx.Queue()
        self._proc = ctx.Process(target=stt_worker.run, daemon=True, name="whisper", args=(
            self._in, self._out, self.model_id, str(config.MODELS_DIR / "hf"), self.fake, os.getenv("WOL_FAKE_STT", "")))
        self._proc.start()
        self.status = "starting"
        threading.Thread(target=self._read_results, daemon=True, name="stt-results").start()

    def stop(self) -> None:
        try:
            if self._in is not None:
                self._in.put_nowait(None)
        except Exception:
            pass

    def ready(self) -> bool:
        return self.status.startswith("ready")

    def submit(self, pcm: np.ndarray, meta: dict) -> bool:
        if not self.ready() or self._in is None:
            return False
        self._uid += 1
        self._pending[self._uid] = meta
        try:
            self._in.put_nowait((self._uid, pcm.astype(np.float32)))
            return True
        except Exception:
            self._pending.pop(self._uid, None)
            return False

    def _read_results(self) -> None:
        while True:
            try:
                msg = self._out.get()
            except Exception:
                return
            if msg[0] == "status":
                self.status = msg[1]
                print(f"[voice] speech-to-text ({self.model_id}): {self.status}", flush=True)
            elif msg[0] == "status_sv":
                self.sv_status = msg[1]
                print(f"[voice] voice lock model: {self.sv_status}", flush=True)
            elif msg[0] == "result":
                _, uid, text, lang, lp, ms, probs, vp = msg
                meta = self._pending.pop(uid, {})
                self.on_result({**meta, "text": text, "lang": lang, "logprob": lp, "ms": ms, "probs": probs,
                                "voiceprint": vp})
            elif msg[0] == "error":
                self._pending.pop(msg[1], None)
                print(f"[voice] transcription failed: {msg[2]}", flush=True)


# ------------------------------------------------------------------ wake word
# 3.6.2: how Azure ar-LB wrote "Yanwa" in the real test: "Yeah no", "Hey i know", "You know what",
# "Then what's" ... A leading group of 1-3 words is dropped when it sounds like the name.
_NAME_LIKE = re.compile(
    r"^\W*(?:(?:hey|hi|ok|okay)\W+)?(?:yeah\W*no|ya\W*no+u?w?a?|yan\W*wa|yanw?a|ya\W*nawa|hey\W*i\W*know|i\W*know|"
    r"you\W*know(?:\W*what)?|yo\W*no|yah\W*no|jan\W*wa|then\W*what(?:'s)?|and\W*what|"
    r"يا\W*نو[اىه]?|يانو[اىه]?|ي\W*نوا|ياني?وا|يا\W*نوى)\b[\s,،.!?؟]*", re.I)


def _drop_spoken_name(text: str) -> str:
    """Remove a leading "Yanwa" that Azure wrote as other words ("يا نوا", "Yeah no", "Hey i know")."""
    out = _NAME_LIKE.sub("", text, count=1).strip()
    if out != text.strip():
        return out
    words = text.split()
    if words and re.match(r"^(يا|ي|ya)", words[0], re.I):
        words = words[2:] if len(words) > 1 and words[0] in ("يا", "ya") else words[1:]
    return " ".join(words)


def _simplify(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))        # remove accents and Arabic harakat
    s = s.replace("ـ", "")                                            # Arabic tatweel
    return re.sub(r"[\W_]+", "", s)


def _close(a: str, b: str) -> bool:
    """Equal, or one letter different (substitution / extra / missing)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


_AR_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ـ": None})


def _arabic_name(cand: str) -> bool:
    """3.3: Whisper and Azure spell the name many ways in Arabic letters (يانوا، ينوا، يانو، يا نوا،
    ياناوا). Accept: ي, optional ا, ن, optional ا, و, optional final vowel. Excludes real words
    like "يا نور" (ends in ر) or "يا نوم"."""
    c = re.sub(r"[\u064B-\u0652]", "", cand).translate(_AR_NORM)
    return bool(re.fullmatch(r"يا?نا?و[اوهي]?", c))


FOUND_PHRASES = ("found it", "got it", "i have it", "i found", "i see it", "lqito", "la2eto", "la2ito",
                 "لقيتو", "لقيتها", "لاقيتو", "لقيته", "لقيتا", "لقيت", "شفتو", "وصلت", "trouvé", "je l'ai", "je le vois",
                 "lo encontré", "la encontré", "lo tengo", "ya lo veo", "encontré")


def is_found(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in FOUND_PHRASES)


# 3.4: "stop guiding me" was treated as a NEW guidance request (it contains "guide me"). A short
# sentence that starts with a stop word, or asks to stop guiding/talking, is now always a stop.
_STOP_START = re.compile(
    r"^(?:(?:yanwa|ok|okay|please|no|hey)[\s,.!]+)*(?:stop|enough|cancel|quiet|be quiet|shut up|that'?s enough|"
    r"arr[eê]te|basta|c[aá]llate|silence|tais[- ]toi|ya basta|"
    r"khalas+|5alas+|w2af|o2af|wa2ef|eskot|iskot|"
    r"اسكت|اسكتي|خلص|خلاص|وق[ّ]?ف|وقفي|ب[ي]?كف[ّ]?ي|يكفي|حاج|حاجي|ستوب|سكوت|"
    r"stopp|halt|ruhe|hör auf|стоп|хватит|тихо|замолчи|остановись)(?:[\s,.!؟?]|$)", re.I)
_STOP_ANY = re.compile(
    r"stop (?:guiding|the guid|talking|it|now|please)|don'?t guide|no more guid|i don'?t (?:want|need) (?:the )?guid|"
    r"arr[eê]te (?:de me guider|le guidage|de parler)|deja de (?:guiarme|hablar)|"
    r"وق[ّ]?ف (?:الإرشاد|الارشاد|تدليني|تحكي)|ما بدّ?ي (?:إرشاد|ارشاد|تدليني)|بط[ّ]?ل (?:تدليني|تحكي)|"
    r"h[öo]r auf zu (?:f[üu]hren|reden)|перестань (?:вести|говорить)|не веди", re.I)


def is_stop(text: str) -> bool:
    t = text.strip().lower()
    return len(t.split()) <= 7 and bool(_STOP_START.search(t) or _STOP_ANY.search(t))


def echo_of(heard: str, spoken: list[str]) -> bool:
    """3.3: listening while Yanwa talks means the microphone also hears Yanwa (without headphones).
    We know exactly what Yanwa is saying, so if most of the heard words are in what it's saying,
    it's an echo, not the person."""
    def words(x: str) -> set[str]:
        x = re.sub(r"[\u064B-\u0652]", "", x.lower()).translate(_AR_NORM)
        return {w for w in re.findall(r"[\w']+", x) if len(w) > 1}
    h = words(heard)
    # 3.7.3: the name is never in what Yanwa says: "Yanwa, stop" was 50 % "in the cue" -> wrongly an echo
    h = {w for w in h if not split_wake_word(w)[0]}
    if not h:
        return not words(heard)
    said = set().union(*(words(x) for x in spoken)) if spoken else set()
    return len(h & said) / len(h) >= 0.5


def echo_residue(heard: str, spoken: list[str]) -> str:
    """3.8: the heard words that are NOT in what Yanwa said recently, in order ("Turn slowly to your right
    stop stop" -> "stop stop"). Stop words that Yanwa itself said ("I'll say stop") are only kept if the
    person said them more often than Yanwa did."""
    def norm(w: str) -> str:
        return re.sub(r"[\u064B-\u0652]", "", w.lower()).translate(_AR_NORM)
    said: dict[str, int] = {}
    for x in spoken:
        for w in re.findall(r"[\w']+", x):
            said[norm(w)] = said.get(norm(w), 0) + 1
    out = []
    for w in re.findall(r"[\w']+", heard):
        k = norm(w)
        if said.get(k, 0) > 0:
            said[k] -= 1
            continue
        out.append(w)
    return " ".join(out)


def split_wake_word(text: str) -> tuple[bool, str]:
    """'Yanwa, what's in front of me?' -> (True, "what's in front of me?").
    The name must be among the first two words (people often say "Hey Yanwa" / "Ya Yanwa")."""
    words = text.strip().split()
    for i in range(min(3, len(words))):
        for n in (1, 2):  # the name may be split in two: "Yan wa", "يا نوا"
            if i + n > len(words):
                continue
            cand = _simplify("".join(words[i:i + n]))
            if not cand:
                continue
            if any(_close(cand, w) for w in WAKE_LATIN) or cand in WAKE_ARABIC or _arabic_name(cand):
                rest = " ".join(words[i + n:]).lstrip(" ,.!?،؟:;-–—")
                return True, rest
    return False, text


# ------------------------------------------------------------------ the listener
STOP_WORDS = {"stop", "yanwa stop", "stop yanwa", "enough", "be quiet", "cancel", "arrête", "arrete", "stop it",
              "para", "basta", "cállate", "callate", "silence", "tais-toi", "اسكت", "اسكتي", "خلص", "وقف", "بس",
              "ستوب", "يكفي", "سكوت", "stopp", "halt", "стоп", "хватит"}
UNCLEAR_LOGPROB = -1.1          # Whisper's average confidence per token below this = didn't really understand
# 3.7.1: OFF by default. In the coffee shop, everything said near the phone while Yanwa was talking/thinking
# was taken as a question (other people too) - answers piled up and cost credits. Now Yanwa only takes a
# question that starts with "Yanwa", or comes right after a tap / after "Yanwa" alone / after "stop".
CONVERSATION_SECONDS = float(os.getenv("WOL_CONVERSATION_SECONDS", "0"))
AZURE_MIN_CONF = 0.35           # Azure's own confidence below this = didn't really understand


class VoiceListener(threading.Thread):
    """Receives microphone audio, finds utterances, and decides which ones are for Yanwa.

    It keeps LISTENING while Yanwa is thinking (questions queue up and are answered in order, like a
    conversation). It only ignores the microphone while Yanwa's own voice is playing, so it never
    answers itself. After each answer there is a short follow-up window where the name isn't needed."""

    def __init__(self, recognizer: SpeechRecognizer) -> None:
        super().__init__(daemon=True, name="voice")
        from concurrent.futures import ThreadPoolExecutor
        from .azure_stt import AzureSTT
        self.azure = AzureSTT()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="azure-stt")
        self.preferred = os.getenv("WOL_PREFERRED_LANG", "ar").strip().lower()
        self.last: dict = {}
        self.rec = recognizer
        self.rec.on_result = self._on_transcript
        self.vad_status = "waiting"
        self.segmenter: Segmenter | None = None
        self.state = "idle"
        self.armed_until = 0.0
        self.armed_by = ""
        self.followup_until = 0.0
        self.ignore_until = 0.0
        self.speaking = False        # Yanwa's voice is playing (phone reports start/end)
        self.spoken: deque[tuple[float, str]] = deque(maxlen=12)  # what Yanwa said recently (echo check)
        self.is_guiding: Callable[[], bool] = lambda: False   # guidance running: "found it" ends it
        self.on_found: Callable[[str], None] = lambda lang: None
        self.thinking = 0            # questions being answered or waiting
        self._audio: queue.Queue = queue.Queue(maxsize=400)
        self._stop = threading.Event()
        self.heard = 0
        self.ignored = 0
        self.last_stt_ms = 0.0
        self.on_question: Callable[..., None] = lambda text, lang, source, stt_ms, alt=None: None
        self.on_unclear: Callable[[str], None] = lambda lang: None
        self.on_stop: Callable[[str], None] = lambda lang: None
        self.on_interrupt: Callable[[], None] = lambda: None   # "Yanwa" said while it talks
        from .voicelock import VoiceLock
        self.lock = VoiceLock()
        self.on_enrolled: Callable[[bool], None] = lambda ok: None
        self.on_enroll_sample: Callable[[str, list | None], None] | None = None   # 3.8.2 repeat-after-me
        self.on_state: Callable[[str], None] = lambda state: None

    # ---- inputs ------------------------------------------------------------
    def feed(self, pcm: np.ndarray, ts: float) -> None:
        try:
            self._audio.put_nowait(pcm)
        except queue.Full:
            pass

    def arm(self, source: str = "tap") -> None:
        """A tap on the phone (or "Yanwa" alone): the next thing said is the question.
        3.2: no reset of the speech detector here - this runs on another thread, and resetting cut
        off a question that had already started (the "chime, then nothing" bug)."""
        self.armed_until = time.time() + ARM_SECONDS
        self.armed_by = source
        self._update()

    def in_conversation(self) -> bool:
        return self.thinking > 0 or time.time() <= self.followup_until

    def set_speaking(self, on: bool) -> None:
        """3.3: the microphone stays ON while Yanwa talks (so "stop" works and a question asked
        meanwhile isn't lost); its own voice is recognised and ignored by echo_of()."""
        self.speaking = on
        if on:
            self.armed_until = 0.0
        else:
            # 3.8.2: with the conversation window OFF (0 s) there must be NO window at all. Before, it still
            # opened for 0.5 s after every answer and was stretched +1.5 s for as long as ANYONE kept talking:
            # people talking in the room became "questions" one after another ("Perfect.", "Amen.", "Okay.").
            self.followup_until = time.time() + CONVERSATION_SECONDS if CONVERSATION_SECONDS > 0 else 0.0
        self._update()

    def saying(self, text: str) -> None:
        """The assistant tells us each sentence it sends to the phone."""
        self.spoken.append((time.time(), text))

    def set_thinking(self, n: int) -> None:
        self.thinking = max(0, n)
        self._update()

    def stop(self) -> None:
        self._stop.set()
        self.rec.stop()

    def summary(self) -> dict:
        return {"state": self.state, "stt": self.rec.status, "vad": self.vad_status, "heard": self.heard,
                "voice_lock": self.lock.summary(getattr(self.rec, "sv_status", "?")),
                "azure_stt": ("on (ar-LB)" if self.azure.enabled else "off") + (
                    f" - error: {self.azure.last_error}" if self.azure.last_error else ""),
                "last": self.last,
                "ignored": self.ignored, "stt_ms": round(self.last_stt_ms, 1),
                "speaking_now": bool(self.segmenter and self.segmenter.speaking),
                "level": round(self.segmenter.level, 2) if self.segmenter else 0.0}

    # ---- state -----------------------------------------------------------------
    def _compute(self) -> str:
        now = time.time()
        if self.speaking:
            return "speaking"
        if now <= self.armed_until:
            return "listening"
        if self.thinking:
            return "thinking"   # ...and still listening: anything said now is the next question
        if now <= self.followup_until:
            return "followup"
        return "idle"

    def _update(self) -> None:
        st = self._compute()
        if st != self.state:
            self.state = st
            self.on_state(st)

    def run(self) -> None:
        try:
            self.segmenter = Segmenter(SileroVAD(), self._on_utterance)
            self.vad_status = "ready"
        except Exception as e:
            self.vad_status = "error: " + str(e).splitlines()[0][:200]
            print(f"[voice] voice detection unavailable: {e}", flush=True)
        self.rec.load()
        while not self._stop.is_set():
            try:
                pcm = self._audio.get(timeout=0.25)
            except queue.Empty:
                self._tick()
                continue
            self._tick()
            if self.segmenter is None:
                continue
            self.segmenter.feed(pcm)

    def _tick(self) -> None:
        if self.lock.enrolling_until and not self.lock.enrolling():   # enrolment time is up
            self.on_enrolled(self.lock.finish())
        # keep the "listening" window open while the person is still talking
        if self.segmenter is not None and self.segmenter.speaking and self.armed_until:
            self.armed_until = max(self.armed_until, time.time() + 1.5)
        if self.segmenter is not None and self.segmenter.speaking and self.followup_until:
            self.followup_until = max(self.followup_until, time.time() + 1.5)
        self._update()

    external_until = 0.0     # 3.7: the caretaker is talking through the phone's speaker: not for Yanwa
    on_consent = None        # 3.7: callback(text, lang, is_owner) -> True if it was a face-consent sentence

    def _on_utterance(self, audio: np.ndarray) -> None:
        now = time.time()
        if now <= self.external_until + 0.8:
            print("[voice] caretaker talking -> ignored", flush=True)
            return
        meta = {"armed": now <= self.armed_until + 0.5, "armed_by": self.armed_by,
                "followup": CONVERSATION_SECONDS > 0 and (
                    (self.thinking > 0 or self.speaking or self.is_guiding()) or now <= self.followup_until + 0.5),
                "during_speech": self.speaking or (now - max((t for t, _ in self.spoken), default=0) < 1.0),
                "audio": audio, "t_end": now}
        # Already talking to Yanwa and Lebanese is the main language: ask Azure at the same time as
        # Whisper, so the Lebanese transcript is ready when Whisper has decided the language.
        from .offline import offline
        if self.azure.enabled and not offline.on and self.preferred == "ar" and (meta["armed"] or meta["followup"]):
            meta["azure"] = self._pool.submit(self._azure, audio)
        if not self.rec.submit(audio, meta):
            print("[voice] speech-to-text not ready yet: utterance dropped", flush=True)

    def _azure(self, audio: np.ndarray) -> dict | None:
        try:
            return self.azure.recognize(audio, "ar-LB")
        except Exception as e:
            print(f"[voice] Azure listening failed ({e}); using Whisper's text", flush=True)
            return None

    def _on_transcript(self, r: dict) -> None:
        self.heard += 1
        vp = r.get("voiceprint")
        # 3.5 voice lock: learning the owner's voice -> every sentence heard is a sample, nothing else
        if self.lock.enrolling():
            # 3.8.2: Yanwa SAYS a sentence and the person repeats it (a blind person can't read the phone).
            # Only an answer that is not Yanwa's own voice and looks like the sentence counts as a sample;
            # before, ANY voice in the room during 30 s was learned as "the owner" (TV, family, Yanwa itself).
            recent = [t for ts, t in self.spoken if time.time() - ts < 15]
            if echo_of(r.get("text", ""), recent):
                print("[voice lock] heard my own sentence -> not a sample", flush=True)
                return
            if self.on_enroll_sample is not None:
                self.on_enroll_sample(r.get("text", ""), vp)
                return
            n = self.lock.add(vp)
            self.last = {"decision": f"learning your voice ({n})", "lang": r["lang"], "engine": "voice lock",
                         "ms": 0, "at": time.time()}
            print(f"[voice lock] sample {n}", flush=True)
            if n >= 6:
                self.on_enrolled(self.lock.finish())
            return
        owner = self.lock.is_owner(vp)
        if self.on_consent is not None:
            # 3.7: a friend saying "I agree that Yanwa remembers my face, my name is ..." (not the owner's voice,
            # no wake word) - only while the consent window is open
            try:
                if self.on_consent(r["text"], r["lang"], owner):
                    return
            except Exception as e:
                print(f"[faces] consent check failed: {e}", flush=True)
        if owner is False and r.get("armed") and r.get("armed_by") == "tap":
            owner = True   # a tap on the phone screen is proof it's the owner: always listen after a tap
        if owner is False and split_wake_word(r["text"])[0] and self.lock.last_score >= self.lock.threshold - 0.08:
            owner = True   # said the name AND sounds close to the owner: give the benefit of the doubt
        if owner is False:
            self.last = {"decision": f"someone else (voice {self.lock.last_score:.2f} < {self.lock.threshold:.2f})",
                         "lang": r["lang"], "engine": "voice lock", "ms": 0, "at": time.time()}
            print(f"[voice] another person's voice ({self.lock.last_score:.2f}) -> ignored", flush=True)
            return
        text, lang, lp, engine = r["text"], r["lang"], r.get("logprob", 0.0), "whisper"
        probs = r.get("probs") or {}
        woke, _ = split_wake_word(text)
        addressed = woke or r.get("armed") or r.get("followup")
        # Lebanese: Whisper is weak on the dialect, Azure ar-LB is made for it.
        # 3.6: when Lebanese is the main language, Azure is ALWAYS asked for speech meant for Yanwa
        # ("Yanwa, chou fi?" was heard by Whisper as "Hey, the show" - confidently English).
        alt = None
        ar_plausible = lang == "ar" or probs.get("ar", 0.0) >= 0.10 or self.preferred == "ar"
        from .offline import offline
        if addressed and ar_plausible and self.azure.enabled and not offline.on:
            fut = r.get("azure") or self._pool.submit(self._azure, r["audio"])
            try:
                az = fut.result(timeout=6)
            except Exception:
                az = None
            # 3.3: keep Whisper when it is clearly another language and sure of its words
            # ("where's my wallet" was answered in Arabic because Azure always "heard" something)
            clearly_other = lang != "ar" and probs.get(lang, 0.0) >= 0.5 and lp >= -0.8
            az_arabic = bool(az and az["text"] and re.search(r"[\u0621-\u064A]", az["text"]))
            if az and az["text"] and not clearly_other and (az_arabic or lang == "ar"):
                # 3.6.2: Azure ar-LB writing only Latin words ("Give girl a look", "Deleted i love to") means it
                # heard non-Arabic speech or background talk: Whisper's judgement is kept then
                if lang == "ar" or az["confidence"] >= 0.45:
                    az_text = az["text"]
                    if woke and not split_wake_word(az_text)[0]:
                        # Whisper heard "Yanwa", Azure spelled it differently: keep the name for the decision
                        az_text = "Yanwa " + _drop_spoken_name(az_text)
                    text, lang, engine = az_text, "ar", "azure ar-LB"
                    lp = 0.0 if az["confidence"] >= AZURE_MIN_CONF else UNCLEAR_LOGPROB - 1
            elif az and az["text"] and has_arabic(az["text"]) and az["confidence"] >= 0.5:
                # Whisper is sure it's English/French... but Azure heard sensible Lebanese too. Unless the
                # English is long and very confident, let the AI decide which one was really said.
                n_words = len(split_wake_word(text)[1].split())
                if not (n_words >= 6 and lp >= -0.45):
                    alt = _drop_spoken_name(az["text"]).strip() or None
        self.last_stt_ms = (time.time() - r.get("t_end", time.time())) * 1000
        if r.get("during_speech"):
            recent = [t for ts, t in self.spoken if time.time() - ts < 30]
            # 3.7.3: guidance cues contain the word "stop" ("I'll say stop when I see it"), so the person's
            # own "stop" / "stop stop" / "Yanwa stop" was thrown away as an echo. A SHORT stop command is
            # always the person (Yanwa's sentences starting with "Stop." are long), unless the voice lock
            # says it's not the owner's voice.
            short_stop = is_stop(text) and len(re.findall(r"\w+", text)) <= 3 and owner is not False
            # 3.8: while guiding, Yanwa's cue and the person's "stop" often end up in ONE recording (the beeps
            # and cues keep the speech detector open). Take out the words Yanwa just said: if what is left
            # is a stop (or starts with the name), it was the person.
            left = echo_residue(text, recent)
            toks = text.split()
            for i, tok in enumerate(toks):      # "...on the spot. Yanwa stop": the name, then a stop
                if split_wake_word(tok)[0]:
                    if is_stop(" ".join(toks[i + 1:])):
                        left = "stop"
                    break
            if not short_stop and left and (is_stop(left) or split_wake_word(left)[0]) and owner is not False:
                print(f"[voice] Yanwa's voice + the person in one recording -> kept: {left}", flush=True)
                text = left
                short_stop = True
            if not short_stop and echo_of(text, recent):
                self.last = {"decision": "echo of Yanwa (ignored)", "lang": lang, "engine": engine,
                             "ms": round(self.last_stt_ms), "at": time.time()}
                print(f"[voice] heard Yanwa's own voice -> ignored", flush=True)
                return
        # 3.5: calling the name while Yanwa talks = "be quiet and listen to me" (like a person).
        # 3.7.1: only the name ALONE cuts Yanwa off; "Yanwa, <question>" waits its turn (answered after the
        # current answer) - a new question no longer jumps ahead of an unfinished one. "Stop" always cuts.
        woke_now, rest_now = split_wake_word(text)
        if (self.speaking or r.get("during_speech")) and woke_now and len(_simplify(rest_now)) < 2:
            print("[voice] name called while talking -> interrupted", flush=True)
            self.on_interrupt()
            self.speaking = False
        if self.is_guiding() and is_found(text):
            self.last = {"decision": "found it", "lang": lang, "engine": engine, "ms": round(self.last_stt_ms),
                         "at": time.time()}
            print(f"[voice] heard ({lang}) -> found it: {text}", flush=True)
            self.on_found(lang)
            return
        decision = self.handle_text(text, lang, self.last_stt_ms, logprob=lp, armed=r.get("armed", False),
                                    followup=r.get("followup", False), armed_by=r.get("armed_by", ""), alt=alt)
        self.last = {"decision": decision, "lang": lang, "engine": engine, "ms": round(self.last_stt_ms),
                     "at": time.time()}
        # privacy: the words are printed only when they were meant for Yanwa
        shown = f": {text}" + (f"  | Lebanese recognizer: {alt}" if alt else "") \
            if decision in ("question", "unclear", "stop") else ""
        print(f"[voice] heard ({lang}, {engine}, {round(self.last_stt_ms)} ms) -> {decision}{shown}", flush=True)

    def handle_text(self, text: str, lang: str, stt_ms: float = 0.0, source: str | None = None,
                    logprob: float = 0.0, armed: bool = False, followup: bool = False, armed_by: str = "",
                    alt: str | None = None) -> str:
        """Decides whether an utterance is for Yanwa. Also used by the typed-question box."""
        text = text.strip()
        if source == "typed":
            if text:
                self.on_question(text, lang, "typed", stt_ms)
            return "question"
        simple = _simplify(text)
        # 3.7.1: Whisper's "repetition" hallucination on noise ("ya, ya, ya, ya..." x80, "hai hai hai...")
        words = re.findall(r"\w+", text.lower())
        if len(words) >= 8 and len(set(words)) / len(words) < 0.35:
            return "noise"
        woke, rest = split_wake_word(text)
        short = rest if woke else text
        if (is_stop(short) or _simplify(short) in {_simplify(w) for w in STOP_WORDS}) and \
                (woke or armed or followup or self.speaking or self.is_guiding()):
            self.armed_until = self.followup_until = 0.0
            self._update()
            self.on_stop(lang)
            return "stop"
        from .sos import is_help
        # 3.11: "help!" / "ساعدوني" counts even without the name - someone who fell may not say "Yanwa" first
        addressed = woke or armed or followup or is_help(rest if woke else text)
        if not addressed:
            self.ignored += 1                     # someone talking, not to Yanwa: forget it
            return "not for Yanwa"
        if not simple:
            if armed:
                self.arm(armed_by or "tap")       # only noise after the chime: keep listening, say nothing
            return "noise"
        if woke and len(_simplify(rest)) < 2:
            self.arm("wake word")                 # just "Yanwa" -> chime, then listen (even if Whisper was
            return "name only: listening"         # unsure: one rare word always gets a low score)
        # 3.6: "Yanwa, take me back to the laptop" was marked unclear: the rare word "Yanwa" drags the
        # average confidence down. Name + a real sentence (3+ words) is accepted unless really garbled.
        long_with_name = woke and len(rest.split()) >= 2 and logprob > -1.8
        if logprob < UNCLEAR_LOGPROB and not long_with_name and not alt and not is_help(short):
            if armed or woke:
                self.on_unclear(lang)             # "Sorry, can you say that again?" and keep listening
                self.arm("retry")
                return "unclear"
            return "unclear (ignored)"            # unclear sound during a conversation: just ignore it
        if woke and len(_simplify(rest)) < 2:
            self.arm("wake word")                 # just "Yanwa" -> chime, then listen for the question
            return "name only: listening"
        self.armed_until = 0.0
        source = "wake word" if woke else ("conversation" if followup and not armed else (armed_by or "tap"))
        if alt:
            self.on_question(rest if woke else text, lang, source, stt_ms, alt)
        else:
            self.on_question(rest if woke else text, lang, source, stt_ms)
        self._update()
        return "question"
