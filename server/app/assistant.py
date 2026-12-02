"""Part 3 - Yanwa: connects listening, answering and speaking, and keeps the phone informed.

    VoiceListener --question--> Brain (evidence + model + honesty) --> Speaker (Azure voice)
         ^                                                                  |
         |  "playback finished" from the phone                              v
         +------------------------------------------------ phone plays the answer (stereo-panned)

States sent to the phone and dashboard: idle -> listening -> thinking -> speaking -> followup -> idle
(3.1: it keeps listening while thinking; questions queue up and are answered in order.)
"""
from __future__ import annotations

import asyncio
import os
import re
import queue
import threading
import time
from collections import deque
from typing import Any

from . import config
from .offline import offline as _offline
from .brain import Answer, Brain, guess_language
from .compass import compass, relative
from .guide import Guide
from .intents import (DOORS, GUIDE_START, LIGHT, SIDE, ago_words, door_done, guide_next, guide_request, guide_target,
                      local_intent, say_date,
                      say_time, spoken_name, turn_words)
from .livemap import LiveMap
from .trail import trail
from .db import Database
from .describer import DescriberWorker
from .stream_reader import StreamReader
from .tts import PHONE_LANG, Speaker
from .arabizi import has_arabic, to_latn
from .contacts import CALLING, NO_CONTACT, call_request, contacts
from .safety import SafetyMonitor
from .usage import usage
from .voice import VoiceListener, is_stop


class PhoneHub:
    """The phone's WebSocket connections, so threads can push messages to it."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.sockets: set[Any] = set()

    def connected(self) -> bool:
        return bool(self.sockets)

    def send(self, msg: dict) -> None:
        if self.loop is None:
            return
        for ws in list(self.sockets):
            asyncio.run_coroutine_threadsafe(self._send(ws, msg), self.loop)

    async def _send(self, ws, msg: dict) -> None:
        try:
            await ws.send_json(msg)
        except Exception:
            self.sockets.discard(ws)


SORRY_REPEAT = {"en": "Sorry, I didn't catch that. Can you say it again?",
                "ar": "عفواً، ما فهمت عليك. فيك تعيدها؟",
                "fr": "Pardon, je n'ai pas compris. Tu peux répéter ?",
                "es": "Perdona, no te entendí. ¿Puedes repetirlo?"}
LEARN_VOICE = {   # 3.8.2: repeat after me (a blind person can't read the phone)
    "en": "I'll learn your voice so I can ignore other people. I'll say four short sentences: repeat each one after me, "
          "in your normal voice.",
    "ar": "رح إتعلّم صوتك تَما طنّش غيرك. رح قول أربع جمل قصار، عيد كل وحدة ورايي، بصوتك العادي.",
    "fr": "Je vais apprendre ta voix pour ignorer les autres. Je vais dire quatre phrases courtes : répète chacune après moi.",
    "es": "Voy a aprender tu voz para ignorar a los demás. Diré cuatro frases cortas: repite cada una después de mí.",
    "de": "Ich lerne deine Stimme, um andere zu ignorieren. Ich sage vier kurze Sätze: wiederhole jeden nach mir.",
    "ru": "Я выучу твой голос, чтобы не слушать других. Я скажу четыре коротких фразы: повторяй каждую за мной.",
}
REPEAT_AFTER = {"en": "Repeat after me: {s}", "ar": "عيد ورايي: {s}", "fr": "Répète après moi : {s}",
                "es": "Repite después de mí: {s}", "de": "Sprich mir nach: {s}", "ru": "Повторяй за мной: {s}"}
SAY_LINES = {   # spoken sentences to repeat (Arabic in Arabic letters so the voice says them right)
    "en": ["What is in front of me?", "Take me back to my desk.", "Where did I leave my keys?", "Turn on the light, please."],
    "ar": ["شو في قدّامي؟", "رجّعني عَ مكتبي.", "وين تركت المفاتيح؟", "ضوّي الضو، إذا بتريد."],
    "fr": ["Qu'est-ce qu'il y a devant moi ?", "Ramène-moi à mon bureau.", "Où ai-je laissé mes clés ?", "Allume la lampe, s'il te plaît."],
    "es": ["¿Qué hay delante de mí?", "Llévame a mi escritorio.", "¿Dónde dejé mis llaves?", "Enciende la linterna, por favor."],
    "de": ["Was ist vor mir?", "Bring mich zu meinem Schreibtisch.", "Wo sind meine Schlüssel?", "Mach bitte das Licht an."],
    "ru": ["Что передо мной?", "Отведи меня к столу.", "Где мои ключи?", "Включи свет, пожалуйста."],
}
ENROLL_LINES = {
    "en": ["Yanwa, what is in front of me?", "Read me the sign on the door.", "Take me back to my desk.",
           "Where did I leave my keys?", "What time is it now?", "Turn on the light, please."],
    "ar": ["Yanwa, chou fi 2eddeme?", "2ra-le chou maktoub 3al bab.", "Rajje3ne 3a maktabe.",
           "Wen tarakt el mfeti7?", "2addeh el se3a halla2?", "Dawwe el daw please."],
    "fr": ["Yanwa, qu'est-ce qu'il y a devant moi ?", "Lis-moi le panneau sur la porte.", "Ramène-moi à mon bureau.",
           "Où ai-je laissé mes clés ?", "Quelle heure est-il ?", "Allume la lampe, s'il te plaît."],
    "es": ["Yanwa, ¿qué hay delante de mí?", "Léeme el cartel de la puerta.", "Llévame a mi escritorio.",
           "¿Dónde dejé mis llaves?", "¿Qué hora es?", "Enciende la linterna, por favor."],
}
ENROLLED_OK = {"en": "Done. I know your voice now, and I'll ignore other people.",
               "ar": "خلص، صرت بعرف صوتك، ورح طنّش غيرك.",
               "fr": "C'est fait. Je connais ta voix, j'ignorerai les autres.",
               "es": "Listo. Ya conozco tu voz y no haré caso a los demás."}
ENROLLED_FAIL = {"en": "I couldn't hear enough. Let's try again somewhere a bit quieter: say learn my voice.",
                 "ar": "ما سمعت كفاية. منعيدها بمحل أهدى شوي: قول تعلّم صوتي.",
                 "fr": "Je n'ai pas assez entendu. Réessayons dans un endroit plus calme : dis apprends ma voix.",
                 "es": "No oí lo suficiente. Probemos en un sitio más tranquilo: di aprende mi voz."}
FORGOT_VOICE = {"en": "OK, I deleted your voiceprint. I'll listen to everyone again.",
                "ar": "ماشي، محيت بصمة صوتك. رجعت إسمع الكل.",
                "fr": "D'accord, j'ai effacé ton empreinte vocale. J'écoute à nouveau tout le monde.",
                "es": "Vale, he borrado tu huella de voz. Vuelvo a escuchar a todos."}
STOPPED = {"en": "OK, I stopped guiding.", "ar": "ماشي، وقّفت.", "fr": "D'accord, j'arrête.", "es": "Vale, paro."}
OK = {"en": "OK.", "ar": "ماشي.", "fr": "D'accord.", "es": "Vale."}
CONTINUE_RE = re.compile(r"^(?:yanwa,?\s*)?(?:continue|go on|keep (?:going|reading)|next|more|carry on|"
                         r"كمّل|كمل|كفّي|كفي|kammel|kamel|kaffe|kaffi|continue|la suite|vas-y|sigue|"
                         r"contin[uú]a|weiter|дальше|продолжай)\b", re.I)
MEMORY_TURNS = 4          # the last few questions and answers are given to the model (for "and the other one?")
MEMORY_MINUTES = 3        # ...if they're recent: an old conversation shouldn't colour a new one


class Assistant:
    """A conversation: questions are queued and answered IN ORDER, while Yanwa keeps listening.

    question -> queue -> [local answer (time, date, light) | Brain] -> voice (Azure) -> phone plays it
    The phone keeps its own playback queue too, so answer 2 starts right after answer 1 ends."""

    def __init__(self, db: Database, reader: StreamReader, listener: VoiceListener, brain: Brain,
                 speaker: Speaker, describer: DescriberWorker, phone: PhoneHub) -> None:
        self.db, self.reader, self.listener, self.brain = db, reader, listener, brain
        self.speaker, self.describer, self.phone = speaker, describer, phone
        self.livemap = LiveMap(reader, brain.hub)
        brain.livemap = self.livemap
        self.guide = Guide(reader, speaker, self._send, livemap=self.livemap)
        self._generation = 0
        # 3.7: obstacle warnings whenever you walk, not only while guiding
        self.last_lang = os.getenv("WOL_PREFERRED_LANG", "ar").strip().lower()
        self.safety = SafetyMonitor(speaker, self._send, self.guide.active, lambda: self.last_lang,
                                    busy=lambda: (self._waiting > 0 or self.listener.speaking
                                                  or time.time() < self.listener.armed_until
                                                  or bool(getattr(self.listener.segmenter, "speaking", False))))
        threading.Thread(target=self.safety.prepare, args=(self.last_lang,), daemon=True).start()
        self.livemap.on_depth = self.safety.check
        # 3.9: proactive football banter (enricher listener added in main.py)
        from .banter import Banter
        self.banter = Banter(brain.hub, db, self._say_short,
                             quiet=lambda: not (self._waiting > 0 or self.listener.speaking or self.guide.active()
                                                or time.time() < self.listener.armed_until
                                                or bool(getattr(self.listener.segmenter, "speaking", False))
                                                or (self.current or {}).get("state") in ("thinking", "speaking")),
                             lang=lambda: self.last_lang)
        # 3.11: emergency (voice "help" or a fall detected by the phone)
        from .sos import SOS
        def _arm(seconds: float) -> None:
            self.listener.arm("sos")
            self.listener.armed_until = time.time() + seconds      # no wake word needed to answer "I'm fine"
        self.sos = SOS(self._say_short, self.phone.send, _arm, lambda: self.last_lang, contacts)
        # 3.11: "tell me when you see ..." (watches the live camera by itself)
        from .watch import Watch
        self.watch = Watch(reader, brain.hub, self._say_short, lambda: self.last_lang)
        # 3.10: live AI mode (describes what's new by itself, in quiet moments)
        from .liveai import LiveMode
        self.live_mode = LiveMode(reader, self.enqueue, quiet=self.banter.quiet, lang=lambda: self.last_lang)
        listener.on_consent = self._consent
        self._torch_done = threading.Event()
        self._torch_result: dict = {}
        self.history: list[dict] = []       # recent answers, also when the database is offline
        self.turns: deque[dict] = deque(maxlen=MEMORY_TURNS)
        self._jobs: queue.Queue = queue.Queue()
        self._waiting = 0
        self.current: dict | None = None
        self.torch_supported: bool | None = None
        self._speak_token = 0.0
        listener.on_question = lambda text, lang, source, stt_ms, alt=None: self.enqueue(text, lang, source, stt_ms,
                                                                                         alt=alt)
        listener.on_state = lambda state: self.phone.send({"type": "voice_state", "state": state})
        listener.on_unclear = self._unclear
        listener.on_stop = self.stop_talking
        listener.on_found = self._found
        listener.on_interrupt = self.interrupt
        listener.on_enrolled = self._enrolled
        self._enroll_pending = None
        listener.is_guiding = self.guide.active
        self.guide.can_talk = lambda: self._waiting == 0 and not self.listener.speaking
        config.ANSWERS_DIR.mkdir(parents=True, exist_ok=True)

    def start(self) -> None:
        threading.Thread(target=self._worker, daemon=True, name="yanwa").start()
        self.guide.start()
        self.livemap.start()
        # test the voice and the model once, in the background, so problems show on the dashboard early
        threading.Thread(target=lambda: (self.speaker.check(), self.speaker.check_openai(), self.brain.check()), daemon=True,
                         name="warm-up").start()

    def summary(self) -> dict:
        try:
            self.check_stuck()
        except Exception:
            pass
        return {**self.listener.summary(), "tts": self.speaker.status, "tts_error": self.speaker.last_error,
                "brain": self.brain.summary(), "current": self.current, "queued": self._waiting,
                "guide": self.guide.summary(), "phone_connected": self.phone.connected(),
                "compass": compass.summary(), "torch": self.torch_supported, "steps": trail.summary(),
                "livemap": self.livemap.summary(), "lebanese_voice": self.speaker.summary()["lebanese_voice"],
                "usage": usage.summary(), "safety": self.safety.summary(), "banter": self.banter.summary(),
                "offline": _offline.on, "live_mode": self.live_mode.on,
                "sos": self.sos.summary(), "watch": self.watch.summary(),
                "door": (lambda d: d if d and time.time() - d["ts"] < 3 else None)(getattr(self.livemap, "last_door", None))}

    def _send(self, msg: dict) -> None:
        """Everything Yanwa says goes through here, so the listener can recognise its own voice."""
        if msg.get("type") in ("say", "answer"):
            self.listener.saying(msg.get("speech") or msg.get("text") or msg.get("answer") or "")
        self.phone.send(msg)

    def _found(self, lang: str) -> None:
        self.guide.stop_guiding("found")

    # ---------------------------------------------------------------- queue
    def enqueue(self, question: str, lang: str | None, source: str, stt_ms: float = 0.0,
                wait: bool = False, alt: str | None = None) -> dict | None:
        from .sos import FINE_RE, is_help
        if is_help(question) or (alt and is_help(alt)):        # 3.11: "Yanwa, help!" -> alert at once
            self.last_lang = lang or guess_language(question)
            self.sos.alert("asked for help")
            return {"answer": "(emergency alert)", "model": "sos", "source": source} if wait else None
        if self.sos.state and (FINE_RE.search(question) or (alt and FINE_RE.search(alt)) or
                               (is_stop(question) and self.sos.state["phase"] == "checking")):
            self.sos.cancel()
            return {"answer": "(alert cancelled)", "model": "sos", "source": source} if wait else None
        if is_stop(question):          # typed "stop guiding me" counts too
            L = lang or guess_language(question)
            self.stop_talking(L)
            return {"answer": STOPPED.get(L, STOPPED["en"]), "model": "stop", "source": source} if wait else None
        if self.guide.active() and (door_done(question) or (alt and door_done(alt))) and self.guide.door_done(lang):
            print(f"[yanwa] (guide) '{question}' -> through the door, next leg", flush=True)
            return {"answer": "(through the door)", "model": "guide", "source": source} if wait else None
        if self.guide.active() and (guide_next(question) or (alt and guide_next(alt))):
            # 3.6.2: "I turned left, what's next?" -> the guide repeats its instruction, instantly
            print(f"[yanwa] (guide) '{question}' -> repeating the current instruction", flush=True)
            self.guide.repeat_now()
            return {"answer": "(guide instruction repeated)", "model": "guide", "source": source} if wait else None
        job = {"q": question, "lang": lang, "source": source, "stt_ms": stt_ms, "alt": alt,
               "done": threading.Event() if wait else None, "out": None}
        self._waiting += 1
        self.listener.set_thinking(self._waiting)
        self.describer.paused.set()          # give the GPU to the answer
        # "queued" > 0 -> the phone plays a short "got it" tick: Yanwa is still busy (thinking or talking)
        self.phone.send({"type": "question", "text": "👁 Live mode" if source == "live mode" else question,
                         "lang": lang or guess_language(question),
                         "source": source, "queued": self._waiting - 1 + (1 if self.listener.speaking else 0)})
        self._jobs.put(job)
        if wait:
            job["done"].wait(120)
            return job["out"] or {"error": "timed out", "answer": None}
        return None

    def ask(self, question: str, lang: str | None, source: str, stt_ms: float = 0.0) -> dict:
        """Typed questions from the dashboard wait for their answer (same queue as spoken ones)."""
        return self.enqueue(question, lang, source, stt_ms, wait=True)

    def _worker(self) -> None:
        while True:
            job = self._jobs.get()
            try:
                job["out"] = self._answer(job["q"], job["lang"], job["source"], job["stt_ms"], job.get("alt"))
            except Exception as e:  # never leave Yanwa stuck
                print(f"[yanwa] failed to answer: {e}", flush=True)
                job["out"] = {"error": f"failed to answer: {str(e).splitlines()[0][:200]}", "answer": None}
            finally:
                self._waiting = max(0, self._waiting - 1)
                self.listener.set_thinking(self._waiting)
                if self._waiting == 0 and not self.listener.speaking:
                    self.describer.paused.clear()
                self.current = None
                if job["done"]:
                    job["done"].set()

    # ---------------------------------------------------------------- one answer
    def _answer(self, question: str, lang: str | None, source: str, stt_ms: float, alt: str | None = None) -> dict:
        lang = lang or guess_language(question)
        self.last_lang = lang
        gen = self._generation
        # 3.6: two transcripts (Whisper + Azure Lebanese). A fixed command found only in the Lebanese one
        # ("شو الساعة" heard as "Show a sir") -> it was Lebanese.
        if alt and ((local_intent(alt) and not local_intent(question)) or
                    (guide_request(alt) and not guide_request(question))):
            question, lang, alt = alt, "ar", None
        t0 = time.perf_counter()
        self.current = {"question": question, "lang": lang, "source": source, "state": "thinking"}
        print(f"[yanwa] ({source}, {lang}) {question}", flush=True)

        who = call_request(question) or (call_request(alt) if alt else None)
        if who:
            return self._finish_local(self._call(who, question, lang), question, lang, source, stt_ms)
        face_answer = self._faces_intent(question, lang)
        if face_answer:
            res = Answer(question=question, lang=lang, answer=face_answer, confidence=1.0, model="laptop: faces (consented)")
            return self._finish_local(res, question, lang, source, stt_ms)
        intent = local_intent(question)
        res = None
        if intent is None and CONTINUE_RE.search(question.strip()) and len(question.split()) <= 4:
            res = self._continue_reading(question, lang)
            if res is not None:
                intent = "continue_reading"
        target = None
        early: dict = {}
        if res is None and intent is None:
            res = self._watch_intent(question, lang)       # 3.11 "tell me when you see bus 15"
            if res is not None:
                intent = "watch"
        if res is None and intent is None:
            res = self._places_intent(question, lang)     # 3.10 save / forget / go to a saved place
            if res is not None:
                intent = "place"
        if res is not None:
            pass
        elif intent:
            res = self._local(intent, question, lang)
        elif guide_request(question):
            target = guide_target(question, list(self.livemap.last))
            if target and self.livemap.find(target):
                res = self._local_guide(target, question, lang)   # live map knows it: instant, exact
                intent = "guide"
        if res is None:
            recent = [t for t in self.turns if time.time() - t["at"] < MEMORY_MINUTES * 60]
            early = self._early_voice(lang) if source != "live mode" else {"cb": None, "thread": None}
            res = self.brain.answer(question, lang, self.reader.latest_frame(), recent, alt=alt,
                                    on_first=early["cb"] if self.phone.connected() else None)
            if early["thread"] is not None:
                early["thread"].join(timeout=8)
            if res.lang != lang:                  # the AI chose the Lebanese transcript
                question, lang = res.question, res.lang
            if res.guide_target and self.livemap.find(res.guide_target.strip().lower()):
                # 3.6.2: the AI understood a guide request our patterns missed ("قولي كيف ارجع على اللابتوب").
                # Its own words gave "turn 65 degrees, walk 6 metres" (wrong and unsafe): use the guide instead.
                word = res.guide_target.strip().lower()
                res = self._local_guide(word, question, lang)
                if res.question_display is None and lang == "ar":
                    res.question_display = to_latn(question) if has_arabic(question) else question
                intent, target = "guide", word
        if stt_ms:
            res.timings["speech_to_text_ms"] = round(stt_ms, 1)
        if lang == "ar" and not res.speech and has_arabic(res.answer):
            res.speech, res.answer = res.answer, to_latn(res.answer)   # fixed phrases: show Arabizi
        # 3.10 "read the whole page": long text is read in parts; "continue" reads the next part
        if res.timings.get("mode") == "read_all":
            self._split_reading(res, lang)

        audio, voice_error = None, None
        spoken = res.speech or res.answer
        rest, early_said = spoken, None
        if intent is None and early.get("said"):
            # 3.7: the first sentence is already playing: voice only the rest (if the final text still starts
            # with it - a safety rewrite or "I'm not sure" prefix means the whole answer is voiced again)
            first = early["said"]
            norm = lambda x: re.sub(r"\s+", " ", x).strip()
            if norm(spoken).startswith(norm(first)):
                rest = norm(spoken)[len(norm(first)):].strip()
                early_said = first
                res.timings["first_sentence_ms"] = early.get("ms")
        if self.speaker.available() and rest:
            t1 = time.perf_counter()
            try:
                audio = self.speaker.synthesize(rest, lang)
            except Exception as e:
                voice_error = str(e)
                print(f"[yanwa] Azure voice failed, phone voice will be used: {e}", flush=True)
            res.timings["voice_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        res.timings["total_ms"] = round((time.perf_counter() - t0) * 1000 + stt_ms, 1)

        row = {"source": source, "question": question, "lang": lang, "answer": res.answer,
               "confidence": round(res.confidence, 3), "not_sure": res.not_sure,
               "safety_filtered": res.safety_filtered, "model": res.model, "focus_x": res.focus_x,
               "evidence": res.evidence, "timings": res.timings,
               "error": " | ".join(x for x in [res.error, f"voice: {voice_error}" if voice_error else None] if x) or None,
               "has_audio": audio is not None, "has_live": res.live_jpeg is not None}
        qa_id = self.db.insert_qa(row) if self.db.available else None
        key = str(qa_id) if qa_id else f"t{int(time.time() * 1000)}"
        if audio:
            (config.ANSWERS_DIR / f"{key}.mp3").write_bytes(audio)
        if res.live_jpeg:
            (config.ANSWERS_DIR / f"{key}_live.jpg").write_bytes(res.live_jpeg)
        out = {**row, "id": qa_id, "key": key, "asked_at": time.time(),
               "audio_url": f"/api/answers/{key}.mp3" if audio else None,
               "live_url": f"/api/answers/{key}/live.jpg" if res.live_jpeg else None,
               "phone_lang": PHONE_LANG.get(lang, "en-US"),
               "guide": res.guide_target,
               "speech": res.speech,                    # what the voice says (Lebanese in Arabic letters)
               "early": early_said is not None,         # 3.7: first sentence already spoken
               "rest_speech": rest if early_said else None,
               "question_display": res.question_display,
               # directional voice: -1 = fully left ear, +1 = fully right ear (headphones)
               "pan": round((res.focus_x - 0.5) * 1.6, 2) if res.focus_x is not None else 0.0}
        self.history = ([out] + self.history)[:50]
        if not res.misheard and not intent:
            self.turns.append({"question": question, "answer": res.answer, "at": time.time()})
        print(f"[yanwa] -> {res.answer}  (conf {res.confidence:.2f}, {res.model}, "
              f"{res.timings.get('total_ms')} ms)", flush=True)

        if gen != self._generation:
            print("[yanwa] (stopped while thinking: answer not spoken)", flush=True)
        elif source == "live mode" and (res.not_sure or not (res.answer or "").strip() or not self.live_mode.on):
            print("[live mode] not sure / switched off -> not spoken", flush=True)
        elif self.phone.connected():
            self.current = {**self.current, "state": "speaking", "answer": res.answer}
            self._send({"type": "answer", **out})
            self._expect_playback(res.answer)
        if intent != "guide" and (res.guide_target or (guide_request(question) and target)):
            word = target or res.guide_target
            self.guide.start_guiding(word, res.guide_label or spoken_name(question, word), lang, res.guide_bearing)
        return out

    def _watch_intent(self, question: str, lang: str) -> Answer | None:
        from .faces import facebook
        from .watch import STOP_RE as WATCH_STOP, parse as watch_parse
        res = Answer(question=question, lang=lang, confidence=1.0, model="laptop: watch mode")
        res.timings["model_ms"] = 0.0
        if WATCH_STOP.search(question):
            res.answer = self.watch.stop(lang)
            return res
        t = watch_parse(question, list(facebook.people), lambda x: guide_target(x, []))
        if t is None:
            return None
        res.answer = self.watch.start(t, lang)
        return res

    def _places_intent(self, question: str, lang: str) -> Answer | None:
        from .places import places, SAVED, SAVED_NO_GPS, NO_WAY, FORGOT
        L = lang if lang in SAVED else "en"
        res = Answer(question=question, lang=lang, confidence=1.0, model="laptop: saved places")
        res.timings["model_ms"] = 0.0
        name = places.name_from(question)
        if name:
            p = places.save(name)
            res.answer = SAVED[L].format(n=name) + ("" if p["gps"] else SAVED_NO_GPS[L])
            return res
        gone = places.forget(question)
        if gone:
            res.answer = FORGOT[L].format(n=gone)
            return res
        if guide_request(question):
            p = places.match(question)
            if p is not None:
                stage = self.guide.start_place(p, lang)
                if stage == "none":
                    res.answer = NO_WAY[L].format(n=p["name"])
                else:
                    res.answer = {"en": f"OK, let's go back to {p['name']}. Say stop whenever you want.",
                                  "ar": f"ماشي، يلّا نرجع عَ {p['name']}. قول stop أيمتى ما بدّك.",
                                  "fr": f"D'accord, on retourne à {p['name']}. Dis stop quand tu veux.",
                                  "es": f"Vale, volvamos a {p['name']}. Di para cuando quieras.",
                                  "de": f"Okay, zurück zu {p['name']}. Sag Stopp, wann du willst.",
                                  "ru": f"Хорошо, возвращаемся к {p['name']}. Скажи стоп, когда захочешь."}.get(L)
                    res.confidence = 0.9
                return res
        return None

    READ_PART_WORDS = 70
    MORE = {"en": "Say continue for more.", "ar": "قول كمّل لكفّي.", "fr": "Dis continue pour la suite.",
            "es": "Di sigue para continuar.", "de": "Sag weiter für mehr.", "ru": "Скажи дальше, чтобы продолжить."}
    END = {"en": "That's the end of the page.", "ar": "هيدا آخر الصفحة.", "fr": "C'est la fin de la page.",
           "es": "Es el final de la página.", "de": "Das ist das Ende der Seite.", "ru": "Это конец страницы."}

    def _split_reading(self, res: Answer, lang: str) -> None:
        """3.10: a whole page is read ~70 words at a time (a long voice clip takes long to make and can't be
        skimmed); the rest waits for 'continue'."""
        text = (res.speech if lang == "ar" and res.speech else res.answer) or ""
        parts, cur = [], []
        for sent in re.split(r"(?<=[.!?؟:\n])\s+", text):
            cur.append(sent)
            if len(" ".join(cur).split()) >= self.READ_PART_WORDS:
                parts.append(" ".join(cur))
                cur = []
        if cur:
            parts.append(" ".join(cur))
        if len(parts) <= 1:
            self._reading = None
            return
        L = lang if lang in self.MORE else "en"
        self._reading = {"parts": parts[1:], "lang": lang, "at": time.time()}
        first = parts[0] + " " + self.MORE[L]
        if lang == "ar" and res.speech:
            res.speech, res.answer = first, to_latn(parts[0]) + " " + to_latn(self.MORE[L])
        else:
            res.answer = first
        print(f"[yanwa] reading: part 1 of {len(parts)}", flush=True)

    def _continue_reading(self, question: str, lang: str) -> Answer | None:
        r = getattr(self, "_reading", None)
        if not r or time.time() - r["at"] > 600:
            return None
        part = r["parts"].pop(0)
        L = r["lang"] if r["lang"] in self.MORE else "en"
        r["at"] = time.time()
        text = part + " " + (self.MORE[L] if r["parts"] else self.END[L])
        if not r["parts"]:
            self._reading = None
        res = Answer(question=question, lang=r["lang"], confidence=0.9, model="laptop: next part of the page")
        res.timings["model_ms"] = 0.0
        if r["lang"] == "ar" and has_arabic(text):
            res.speech, res.answer = text, to_latn(text)
        else:
            res.answer = text
        return res

    def _forget_recent(self, question: str, lang: str) -> str:
        """3.9 privacy: 'Yanwa, forget the last 5 minutes' -> frames (rows, files, vectors), questions, the live
        map's sightings and the step track of that period are deleted."""
        from .intents import forget_minutes
        n = forget_minutes(question) or 5.0
        removed = 0
        if self.db.available:
            for row in self.db.delete_recent(n):
                removed += 1
                for key in ("image_path", "thumb_path", "original_path"):
                    if row.get(key):
                        (config.FRAMES_DIR / row[key]).unlink(missing_ok=True)
        cutoff = time.time() - n * 60
        for k in [k for k, v in self.livemap.last.items() if v.ts >= cutoff]:
            self.livemap.last.pop(k, None)
        self.turns = deque([t for t in self.turns if t["at"] < cutoff], maxlen=MEMORY_TURNS)
        self.history = [h for h in self.history if (h.get("asked_at") or 0) < cutoff]
        print(f"[privacy] forgot the last {n:g} min: {removed} frames + questions + live map", flush=True)
        m = int(n) if n == int(n) else n
        return {"en": f"Done. I forgot everything from the last {m} minutes.",
                "ar": f"خلص، نسيت كل شي من آخر {m} دقايق.",
                "fr": f"C'est fait. J'ai oublié tout ce qui date des {m} dernières minutes.",
                "es": f"Hecho. He olvidado todo lo de los últimos {m} minutos.",
                "de": f"Erledigt. Ich habe alles aus den letzten {m} Minuten vergessen.",
                "ru": f"Готово. Я забыл всё за последние {m} минут."}.get(lang, f"Done. I forgot the last {m} minutes.")

    def _voice_lock_command(self, intent: str, lang: str) -> str:
        L = lang if lang in LEARN_VOICE else "en"
        if intent == "forget_voice":
            self.listener.lock.forget()
            return FORGOT_VOICE.get(L, FORGOT_VOICE["en"])
        # start listening for the owner's voice only AFTER this explanation has been spoken
        self._enroll_pending = L
        lines = SAY_LINES.get(L, SAY_LINES["en"])
        self.phone.send({"type": "enroll", "active": True, "lines": lines})
        if not self.phone.connected():
            threading.Timer(1.0, self._start_enroll).start()
        return LEARN_VOICE[L]

    def _start_enroll(self) -> None:
        L = getattr(self, "_enroll_pending", None)
        if L:
            self.listener.lock.start()
            self.listener.on_enroll_sample = self._enroll_sample
            self._enroll = {"L": L, "i": 0, "tries": 0, "asked_at": 0.0}
            print("[voice lock] learning the owner's voice: repeat-after-me", flush=True)
            self._enroll_ask()

    def _enroll_ask(self) -> None:
        e = getattr(self, "_enroll", None)
        if not e:
            return
        lines = SAY_LINES.get(e["L"], SAY_LINES["en"])
        sentence = lines[e["i"]]
        e["asked_at"] = time.time()
        self._say_short(REPEAT_AFTER.get(e["L"], REPEAT_AFTER["en"]).format(s=sentence), e["L"])
        k = (e["i"], e["tries"])
        def retry():   # nothing usable in 14 s: say it again once, then go on to the next sentence
            e2 = getattr(self, "_enroll", None)
            if e2 is e and (e["i"], e["tries"]) == k:
                e["tries"] += 1
                if e["tries"] >= 2:
                    e["i"], e["tries"] = e["i"] + 1, 0
                if e["i"] >= len(lines):
                    self.listener.on_enrolled(self.listener.lock.finish())
                else:
                    self._enroll_ask()
        threading.Timer(14.0, retry).start()

    def _enroll_sample(self, text: str, vp) -> None:
        """3.8.2: an answer while learning: it counts if it is long enough to be the sentence."""
        e = getattr(self, "_enroll", None)
        if not e or vp is None:
            return
        lines = SAY_LINES.get(e["L"], SAY_LINES["en"])
        want = len(lines[e["i"]].split())
        got = len(re.findall(r"\w+", text or ""))
        if got < max(2, want // 2) or got > want * 2 + 3:
            print(f"[voice lock] '{text}' doesn't sound like the sentence -> not a sample", flush=True)
            return
        n = self.listener.lock.add(vp)
        print(f"[voice lock] sample {n}: '{text}'", flush=True)
        e["i"], e["tries"] = e["i"] + 1, 0
        if e["i"] >= len(lines):
            self.listener.on_enrolled(self.listener.lock.finish())
        else:
            threading.Timer(0.6, self._enroll_ask).start()

    def _enrolled(self, ok: bool) -> None:
        L = getattr(self, "_enroll_pending", None) or "en"
        self._enroll_pending = None
        self._enroll = None
        self.listener.on_enroll_sample = None
        self.listener.lock.enrolling_until = 0.0
        self.phone.send({"type": "enroll", "active": False})
        self._say_short((ENROLLED_OK if ok else ENROLLED_FAIL).get(L, ENROLLED_OK["en"] if ok else ENROLLED_FAIL["en"]), L)

    # ------------------------------------------------------------------ 3.7: calls + caretaker
    def _call(self, who: str, question: str, lang: str) -> Answer:
        res = Answer(question=question, lang=lang, confidence=1.0, model="laptop (no AI needed)")
        res.timings["model_ms"] = 0.0
        c = contacts.find(who)
        L = lang if lang in CALLING else "en"
        if c is None:
            res.answer = NO_CONTACT[L].format(name=who)
            return res
        res.answer = CALLING[L].format(name=c["name"])
        self._send({"type": "call", "name": c["name"], "number": c["number"]})
        print(f"[yanwa] call {c['name']} ({c['number'][:4]}…): waiting for the tap on the phone", flush=True)
        return res

    def _finish_local(self, res: Answer, question: str, lang: str, source: str, stt_ms: float) -> dict:
        """Voice + send a fixed answer (no AI) the same way as any other answer."""
        audio = None
        if self.speaker.available():
            try:
                audio = self.speaker.synthesize(res.answer, lang)
            except Exception as e:
                print(f"[yanwa] voice failed: {e}", flush=True)
        key = f"t{int(time.time() * 1000)}"
        if audio:
            (config.ANSWERS_DIR / f"{key}.mp3").write_bytes(audio)
        speech = res.answer
        shown = to_latn(res.answer) if lang == "ar" and has_arabic(res.answer) else res.answer
        out = {"source": source, "question": question, "lang": lang, "answer": shown, "speech": speech,
               "confidence": 1.0, "not_sure": False, "model": res.model, "timings": res.timings, "evidence": [],
               "id": None, "key": key, "asked_at": time.time(), "audio_url": f"/api/answers/{key}.mp3" if audio else None,
               "phone_lang": PHONE_LANG.get(lang, "en-US"), "pan": 0.0, "question_display": None}
        self.history = ([out] + self.history)[:50]
        print(f"[yanwa] -> {shown}  (local)", flush=True)
        if self.phone.connected():
            self._send({"type": "answer", **out})
            self._expect_playback(shown)
        return out

    def _faces_intent(self, question: str, lang: str) -> str | None:
        from .faces import ASK_ENROLL_RE, CONSENT_RE, FORGET_RE, NAME_RE, TEXT, WHO_RE, facebook
        L = lang if lang in TEXT["ask"] else "en"
        face_word = re.search(r"face|visage|cara|gesicht|лиц|وج|وش|\bwej|\bwesh", question, re.I)
        if CONSENT_RE.search(question) and NAME_RE.search(question) and face_word:
            # 3.7.1: "Yanwa, I consent for my face to be saved, my name is Alex" -> the speaker consents for
            # their own face, right now, with their face in front of the camera
            def grab(n: int, dt: float):
                for _ in range(n):
                    f = self.reader.latest_frame()
                    if f is not None:
                        yield f[0]
                    time.sleep(dt)
            return facebook.enroll(question, L, None, grab, allow_owner=True)
        if ASK_ENROLL_RE.search(question) or (face_word and re.search(
                r"remember|save|learn|store|retiens|enregistre|recuerda|guarda|merk|запомни|احفظ|تذكّ?ر|ehfaz", question, re.I)):
            self_mode = bool(re.search(r"\bmy face|mon visage|mi cara|mein gesicht|моё лицо|мое лицо|وجّ?ي\b|وشّ?ي\b",
                                       question, re.I)) and not re.search(r"friend|ami|amigo|freund|друг|رفيق|صاحب", question, re.I)
            return facebook.open_consent(L, self_mode=self_mode)
        m = FORGET_RE.search(question)
        if m:
            name = next(g for g in m.groups() if g).strip(" .?!")
            name = re.sub(r"^(?:my|the|ma|mon|mi)\s+", "", name, flags=re.I)
            got = facebook.forget(name)
            self.livemap.last.pop(name.lower(), None)
            return (TEXT["forgot"] if got else TEXT["unknown_name"])[L].format(name=got or name)
        if WHO_RE.search(question):
            return facebook.who(L)
        return None

    def _consent(self, text: str, lang: str, owner) -> bool:
        from .faces import facebook
        if time.time() > facebook.waiting_until:
            return False

        def grab(n: int, dt: float):
            for _ in range(n):
                f = self.reader.latest_frame()
                if f is not None:
                    yield f[0]
                time.sleep(dt)

        reply = facebook.consent_heard(text, owner, grab)
        if reply is None:
            return False
        self._say_short(reply, facebook.wait_lang)
        return True

    def caretaker_say(self, text: str, lang: str | None = None, sender: str = "") -> dict:
        """A message typed on the dashboard -> read out on the phone in the language it was written in.
        Lebanese typed in Arabizi ("kifak, wen enta?") is first written in Arabic letters so the voice
        reads it like Lebanese, not like English."""
        text = text.strip()
        lang = lang if lang and lang != "auto" else guess_language(text)
        speech = text
        if lang == "ar" and not has_arabic(text):
            try:
                speech = self.brain.arabizi_to_arabic(text) or text
            except Exception as e:
                print(f"[caretaker] Arabizi -> Arabic failed: {e}", flush=True)
        who = sender.strip() or os.getenv("WOL_CARETAKER_NAME", "")
        intro = {"en": f"Message from {who or 'your caretaker'}: ", "ar": f"رسالة من {who or 'اللي عم يهتم فيك'}: ",
                 "fr": f"Message de {who or 'ton aidant'} : ", "es": f"Mensaje de {who or 'tu cuidador'}: ",
                 "de": f"Nachricht von {who or 'deiner Betreuungsperson'}: ",
                 "ru": f"Сообщение от {who or 'помощника'}: "}.get(lang, f"Message from {who or 'your caretaker'}: ")
        spoken = intro + speech
        url = None
        if self.speaker.available():
            try:
                audio = self.speaker.synthesize(spoken, lang)
                key = f"c{int(time.time() * 1000)}"
                (config.ANSWERS_DIR / f"{key}.mp3").write_bytes(audio)
                url = f"/api/answers/{key}.mp3"
            except Exception as e:
                print(f"[caretaker] voice failed, phone voice used: {e}", flush=True)
        msg = {"type": "caretaker", "text": text, "speech": spoken, "from": who or "Caretaker", "lang": lang,
               "audio_url": url, "phone_lang": PHONE_LANG.get(lang, "en-US")}
        if self.phone.connected():
            self._send(msg)
            self._expect_playback(spoken)
        self.history = ([{"source": "caretaker", "question": f"({who or 'caretaker'})", "lang": lang, "answer": text,
                          "confidence": 1.0, "model": "caretaker message", "timings": {}, "evidence": [],
                          "asked_at": time.time(), "key": f"c{int(time.time())}", "audio_url": url}]
                        + self.history)[:50]
        print(f"[caretaker] ({lang}) {text}", flush=True)
        return {"ok": True, "lang": lang, "delivered": self.phone.connected()}

    def caretaker_talk(self, on: bool) -> None:
        """Push-to-talk: while the caretaker holds the button, the phone plays their voice and Yanwa ignores
        what its microphone hears (it's the caretaker's voice coming out of the speaker)."""
        self.listener.external_until = time.time() + (3600 if on else 0)
        self._send({"type": "caretaker_talk", "on": on})
        print(f"[caretaker] push-to-talk {'ON' if on else 'off'}", flush=True)

    def _early_voice(self, lang: str) -> dict:
        """3.7: a callback for the answer model: when its first sentence is complete, voice it and send it
        to the phone right away (in a thread, so reading the model's stream is never held up)."""
        state = {"said": None, "thread": None, "ms": None}
        t0 = time.perf_counter()
        gen = self._generation

        def speak(sentence: str) -> None:
            url = None
            try:
                if self.speaker.available():
                    import hashlib
                    audio = self.speaker.synthesize(sentence, lang)
                    key = "p" + hashlib.sha1(f"{time.time()}:{sentence}".encode()).hexdigest()[:15]
                    (config.ANSWERS_DIR / f"{key}.mp3").write_bytes(audio)
                    url = f"/api/answers/{key}.mp3"
            except Exception as e:
                print(f"[yanwa] early voice failed: {e}", flush=True)
            state["ms"] = round((time.perf_counter() - t0) * 1000)
            if gen != self._generation:
                return                       # "stop" was said meanwhile
            self._send({"type": "answer_part", "text": to_latn(sentence) if lang == "ar" else sentence,
                        "speech": sentence, "audio_url": url, "phone_lang": PHONE_LANG.get(lang, "en-US")})
            print(f"[yanwa] first sentence after {state['ms']} ms: {sentence}", flush=True)

        def cb(sentence: str) -> None:
            if lang == "ar":
                from .lebanese import lebanize
                sentence = lebanize(sentence)
            state["said"] = sentence
            th = threading.Thread(target=speak, args=(sentence,), daemon=True)
            state["thread"] = th
            th.start()

        state["cb"] = cb
        return state

    def _local_guide(self, word: str, question: str, lang: str) -> Answer:
        """"Where is / take me to X" when the live map has seen X: answer and guide at once, no AI."""
        name = spoken_name(question, word)
        s = self.livemap.find(word)
        stage = self.guide.start_guiding(word, name, lang)
        L = lang if lang in GUIDE_START["see"] else "en"
        ago = ago_words(time.time() - s.ts, L)
        if stage == "see":
            side = "left" if s.x < 0.4 else "right" if s.x > 0.6 else "ahead"
            text = GUIDE_START["see"][L].format(x=name, side=SIDE[side][L])
        elif stage == "doors":
            n = (self.guide.target or {}).get("doors_total", 1)
            one, many = DOORS[L]
            text = GUIDE_START["doors"][L].format(x=name, ago=ago, n=one if n == 1 else many.format(n=n))
        elif stage == "gps":
            from .route import gps, gps_bearing
            g = gps.now()
            m = int(round(gps_bearing(g, s.gps[:2])[1])) if (g and s.gps) else "?"
            text = GUIDE_START["gps"][L].format(x=name, ago=ago, m=m)
        else:
            text = GUIDE_START["turn"][L].format(x=name, ago=ago)
        res = Answer(question=question, lang=lang, answer=text, confidence=0.9, model="laptop: live map + camera")
        res.timings["model_ms"] = 0.0
        return res

    def _local(self, intent: str, question: str, lang: str) -> Answer:
        res = Answer(question=question, lang=lang, confidence=1.0, model="laptop (no AI needed)")
        if intent in ("learn_voice", "forget_voice"):
            res.answer = self._voice_lock_command(intent, lang)
            return res
        if intent == "colour":
            # 3.9: colour on the laptop with image processing (SAM outline of the object in the centre + k-means
            # in LAB + HSV naming) - no cloud. No picture -> let the vision model answer instead.
            live = self.reader.latest_frame()
            if live is None:
                return None
            from . import colour
            frame = live[0]
            mask = None
            try:
                mask = self.livemap.masker.mask(frame, [0.3, 0.3, 0.7, 0.7], frame.shape[:2])
            except Exception:
                mask = None
            res.answer, res.confidence = colour.describe(frame, lang, mask)
            res.not_sure = res.confidence < 0.45
            res.model = "laptop: image processing (k-means LAB + HSV)" + (" + SAM outline" if mask is not None else "")
            res.timings["model_ms"] = 0.0
            return res
        if intent in ("live_on", "live_off"):
            from .liveai import SAID as LIVE_SAID
            on = intent == "live_on"
            self.live_mode.set(on)
            res.answer = LIVE_SAID[on].get(lang, LIVE_SAID[on]["en"])
            res.timings["model_ms"] = 0.0
            return res
        if intent in ("offline_on", "offline_off"):
            from .offline import offline, SAID
            on = intent == "offline_on"
            offline.set(on)
            res.answer = SAID[on].get(lang, SAID[on]["en"])
            res.timings["model_ms"] = 0.0
            return res
        if intent == "reveal_name":
            # 3.12 the surprise, kept for the last slide
            res.answer = {"ar": "Y... N... W... A... يعني: You'll never walk alone. وما رح تمشي لحالك.",
                          "fr": "Y... N... W... A... You'll never walk alone. Tu ne marcheras jamais seul."}.get(
                lang, "Y... N... W... A... You'll never walk alone.")
            res.timings["model_ms"] = 0.0
            return res
        if intent == "lights_check":
            live = self.reader.latest_frame()
            if live is None:
                return None
            from .homecheck import lights
            res.answer, res.confidence, info = lights(live[0], lang, bool(getattr(self, "_torch_on", False)))
            res.not_sure = res.confidence < 0.45
            res.model = "laptop: measured brightness (HSV)"
            res.timings["model_ms"] = 0.0
            print(f"[home] lights check: {info}", flush=True)
            return res
        if intent == "forget_recent":
            res.answer = self._forget_recent(question, lang)
            res.timings["model_ms"] = 0.0
            return res
        if intent in ("banter_on", "banter_off"):
            from .banter import SAID_OFF, SAID_ON
            self.banter.enabled = intent == "banter_on"
            self.banter.pending = None
            res.answer = (SAID_ON if self.banter.enabled else SAID_OFF).get(lang, SAID_OFF["en"] if intent == "banter_off" else SAID_ON["en"])
            res.timings["model_ms"] = 0.0
            return res
        if intent in ("warnings_on", "warnings_off"):
            res.answer = self.safety.set_enabled(intent == "warnings_on", lang)
            res.timings["model_ms"] = 0.0
            return res
        if intent == "time":
            res.answer = say_time(lang)
        elif intent == "date":
            res.answer = say_date(lang)
        else:
            on = intent == "light_on"
            # ask the phone, then say what really happened (it reports back within a second)
            self._torch_done.clear()
            self.phone.send({"type": "torch", "on": on})
            got = self._torch_done.wait(2.5)
            ok = got and self._torch_result.get("ok")
            res.answer = LIGHT[("on" if on else "off") if ok else "none"].get(lang, LIGHT["none"]["en"])
            if not ok:
                res.error = f"flashlight: {self._torch_result.get('why') or 'no reply from the phone'}" if got \
                    else "flashlight: the phone did not reply"
        res.timings["model_ms"] = 0.0
        return res

    def _unclear(self, lang: str) -> None:
        self._say_short(SORRY_REPEAT.get(lang, SORRY_REPEAT["en"]), lang)

    def _say_short(self, text: str, lang: str, extra: dict | None = None) -> None:
        """A fixed short phrase: made once with the Azure voice, then reused instantly."""
        import hashlib
        url = None
        if self.speaker.available():
            try:
                audio = self.speaker.synthesize(text, lang, cache=True)
                key = hashlib.sha1(f"{lang}:{text}".encode()).hexdigest()[:16]
                path = config.ANSWERS_DIR / f"cue_{key}.mp3"
                if not path.exists():
                    path.write_bytes(audio)
                url = f"/api/cues/{key}.mp3"
            except Exception:
                pass
        self._send({"type": "say", "text": to_latn(text) if lang == "ar" else text, "speech": text, "audio_url": url,
                    "phone_lang": PHONE_LANG.get(lang, "en-US"), "pan": 0.0, **(extra or {})})

    def torch_reply(self, msg: dict) -> None:
        self._torch_result = msg
        self.torch_supported = bool(msg.get("ok")) or self.torch_supported
        if msg.get("ok"):
            self._torch_on = bool(msg.get("on"))          # 3.11: the lights check can't judge with the torch on
        print(f"[phone] flashlight {'on' if msg.get('on') else 'off'}: "
              f"{'OK' if msg.get('ok') else 'FAILED'} (advertised={msg.get('caps')}, reported={msg.get('settings')}, "
              f"error={msg.get('why')})", flush=True)
        self._torch_done.set()

    # ---------------------------------------------------------------- playback / stop
    def _expect_playback(self, text: str) -> None:
        """Safety net: if the phone never reports that it finished speaking, carry on anyway."""
        limit = 8 + len(text) / 11
        token = self._speak_token = time.time()
        threading.Timer(limit, lambda: self._speak_token == token and self.playback_finished()).start()

    def playback_started(self) -> None:
        self._speak_since = time.time()
        self.listener.set_speaking(True)

    def check_stuck(self) -> None:
        """3.7.3: the dashboard kept saying "talking" after the phone left: the phone never sent
        "playback_done". If nothing has been played for 45 s, or no phone is connected, Yanwa is not talking."""
        if self.listener.speaking and (not self.phone.connected()
                                       or time.time() - getattr(self, "_speak_since", time.time()) > 45):
            print("[yanwa] voice state reset (phone gone or no 'done' received)", flush=True)
            self.playback_finished()

    def playback_finished(self) -> None:
        self._speak_token = 0.0
        if getattr(self, "_enroll_pending", None) and not self.listener.lock.enrolling():
            self._start_enroll()
        self.listener.set_speaking(False)
        if self._waiting == 0:
            self.describer.paused.clear()

    def interrupt(self) -> None:
        """The person called "Yanwa" while it was talking: stop the voice now (guidance keeps running
        in the background, queued questions stay), then listen to what they say."""
        self.phone.send({"type": "stop"})
        self.playback_finished()

    def stop_talking(self, lang: str = "en") -> None:
        """"Stop" / "اسكت" / "arrête": silence now, stop guiding, drop questions still waiting.
        A very short "OK" confirms it (a blind user can't see that it stopped)."""
        was_guiding = self.guide.active()
        if self.live_mode.on:
            self.live_mode.set(False)          # 3.10: "stop" also ends live mode (silence means silence)
        dropped = 0
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                break
            dropped += 1
            self._waiting = max(0, self._waiting - 1)
            if job["done"]:
                job["out"] = {"error": "stopped", "answer": None}
                job["done"].set()
        self.guide.stop_guiding()
        self._generation += 1            # 3.7.1: an answer still being written is thrown away, not spoken
        self.phone.send({"type": "stop"})
        self.playback_finished()
        self.listener.set_thinking(self._waiting)
        # 3.7.1: no "OK, I stopped" any more - just silence, a short chime, and Yanwa listens (no name needed)
        self.listener.arm("stop")         # -> "listening" state -> the phone plays the short chime
        print(f"[yanwa] stopped (dropped {dropped} waiting question(s)){' + guidance' if was_guiding else ''}"
              " -> listening", flush=True)


def run_answer_retention(db: Database, minutes_media: int, minutes_text: int, stop: threading.Event) -> None:
    """Privacy: the live frame shown to the model and the answer audio follow the frame retention
    (30 min); the question/answer text is kept longer (default 24 h) for the test results."""
    while not stop.wait(60):
        cutoff = time.time() - minutes_media * 60
        for f in config.ANSWERS_DIR.glob("*"):
            if f.name.startswith("cue_"):
                continue  # fixed phrases ("turn left"), no personal data: kept so they play instantly
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
            except OSError:
                pass
        if db.available:
            db.delete_old_qa(minutes_text)


# 3.7: German + Russian for every fixed sentence (one place: i18n_de_ru.py)
from . import i18n_de_ru  # noqa: E402

i18n_de_ru.apply()
