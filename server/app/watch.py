"""3.11 - Watch mode: "Yanwa, tell me when you see bus 15" / "...when Rami arrives" / "...when you see the exit".

A blind person waiting at a bus stop can't see which bus is coming; in a lobby they can't see their friend
walk in. Yanwa keeps watching the live camera and speaks up by itself, once, with the direction.

What it watches for (decided from the sentence):
  - TEXT with a number or a quoted word ("bus 15", "room 204", "gate B12") -> OCR (EasyOCR) on the live picture
    every ~1.5 s; the number/word must be read exactly.
  - A PERSON who consented to their face being remembered ("Rami") -> the face module.
  - Anything else ("a taxi", "the exit sign", "a free chair", "my dog") -> the open-vocabulary detector
    (YOLO-World: any English word, not only a fixed list) every ~0.7 s.
Confirmed in 2 of the last 3 checks (one false frame never triggers it). Then: "There it is: bus 15, slightly to
your left." One watch at a time, for up to 20 minutes; "stop watching" ends it.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque

TIMEOUT_S = 20 * 60
WATCH_RE = re.compile(
    r"(?:tell|let) me (?:know )?(?:when|if) (?:you see |you spot |there(?:'s| is) )?(?P<en>.+?)"
    r"(?:\s+(?:arrives|comes|appears|shows up|is here|passes|comes in|walks in))?\W*$|"
    r"(?:warn|alert) me (?:when|if) you see (?P<en2>.+?)\W*$|(?:watch|look) out for (?P<en3>.+?)\W*$|"
    r"dis[- ]moi quand (?:tu vois |tu verras )?(?P<fr>.+?)(?:\s+arrive)?\W*$|"
    r"av[ií]same cuando (?:veas |llegue )?(?P<es>.+?)(?:\s+llegue)?\W*$|"
    r"sag mir,? wenn du (?P<de>.+?) siehst\W*$|скажи,? когда увидишь (?P<ru>.+?)\W*$|"
    r"(?:خبّرني|خبرني|قلّي|قلي|نبّهني|نبهني) (?:لمّا|لما|إذا|اذا|أوّل ما|اول ما) (?:تشوف |بتشوف |يوصل |توصل |يجي )?(?P<ar>.+?)\W*$|"
    r"(?:khabberne|khabbirne|2elle|2olle|nabbehne) (?:lamma|iza|awwal ma) (?:tchouf |tshouf |bitchouf |yousal |yeje )?(?P<az>.+?)\W*$",
    re.I)
STOP_RE = re.compile(r"stop watching|never mind the watch|cancel the watch|arr[eê]te de surveiller|deja de vigilar|"
                     r"خلص راقب|bas ra2eb|وقّف المراقبة", re.I)
TEXT_WORDS = re.compile(r"\b(?:bus|room|gate|platform|number|line|door|office|floor|"
                        r"باص|أوتوبيس|غرفة|مكتب|طابق|bus|salle|bureau|quai|autob[uú]s|sala|oficina|andén)\b", re.I)
ARTICLES = re.compile(r"^(?:a|an|the|my|some|un|une|le|la|les|el|los|las|mi|ein|eine|der|die|das)\s+", re.I)

SAY = {
    "start": {"en": "OK, I'll watch and tell you when I see {x}.", "ar": "ماشي، رح ضلّ إتطلّع وخبّرك أوّل ما شوف {x}.",
              "fr": "D'accord, je surveille et je te dis quand je vois {x}.", "es": "Vale, vigilo y te aviso cuando vea {x}.",
              "de": "Okay, ich passe auf und sage dir, wenn ich {x} sehe.", "ru": "Хорошо, слежу и скажу, когда увижу {x}."},
    "found": {"en": "There it is: {x}, {side}.", "ar": "هيدا {x}، {side}!", "fr": "Le voilà : {x}, {side}.",
              "es": "Ahí está: {x}, {side}.", "de": "Da ist es: {x}, {side}.", "ru": "Вот: {x}, {side}."},
    "timeout": {"en": "I stopped watching for {x} after 20 minutes.", "ar": "وقّفت إتطلّع عَ {x} بعد عشرين دقيقة.",
                "fr": "J'ai arrêté de surveiller {x} après 20 minutes.", "es": "Dejé de vigilar {x} después de 20 minutos.",
                "de": "Ich habe nach 20 Minuten aufgehört, nach {x} zu schauen.", "ru": "Перестал следить за {x} через 20 минут."},
    "stopped": {"en": "OK, I stopped watching.", "ar": "ماشي، وقّفت إتطلّع.", "fr": "D'accord, j'arrête de surveiller.",
                "es": "Vale, dejo de vigilar.", "de": "Okay, ich schaue nicht mehr.", "ru": "Хорошо, больше не слежу."},
}
SIDE = {"left": {"en": "on your left", "ar": "عَ شمالك", "fr": "sur ta gauche", "es": "a tu izquierda", "de": "links von dir",
                 "ru": "слева"},
        "ahead": {"en": "straight ahead", "ar": "قدّامك", "fr": "droit devant", "es": "justo delante", "de": "direkt vor dir",
                  "ru": "прямо впереди"},
        "right": {"en": "on your right", "ar": "عَ يمينك", "fr": "sur ta droite", "es": "a tu derecha", "de": "rechts von dir",
                  "ru": "справа"}}


def parse(question: str, people: list[str], object_word) -> dict | None:
    """-> {"kind": "text"|"face"|"object", "label": what to say, ...} or None if this isn't a watch request."""
    m = WATCH_RE.search(question.strip())
    if not m:
        return None
    raw = next((g for g in m.groupdict().values() if g), "")
    quoted = re.findall(r"[\"“'«]([^\"”'»]+)[\"”'»]", raw)
    x = raw.strip(" .,!?؟")
    x = ARTICLES.sub("", x).strip()
    w = re.match(r"(?:the )?(?:word|text|sign (?:saying|that says))\s+[\"“'«]?([^\"”'»]+)", x, re.I)
    if w and not quoted:
        quoted = [w.group(1).strip(" .,!?")]
    if not x or len(x) > 60:
        return None
    for name in people:                                       # a consented face
        if name.lower() in x.lower():
            return {"kind": "face", "label": name, "name": name}
    tokens = re.findall(r"[A-Za-z]?\d+[A-Za-z]?|\d+", x)
    if tokens or quoted:                                      # "bus 15", "room 204", 'the word "exit"'
        want = [t.lower() for t in tokens] + [q.lower() for q in quoted]
        label = f'"{quoted[0]}"' if quoted and not tokens else x
        return {"kind": "text", "label": label, "want": want}
    word = object_word(x) or x.lower()                        # open vocabulary: YOLO-World takes any English word
    return {"kind": "object", "label": x, "words": [word]}


class Watch:
    def __init__(self, reader, hub, say, lang) -> None:
        self.reader, self.hub, self.say, self.lang = reader, hub, say, lang
        self.target: dict | None = None
        self._model = None
        self._classes: list[str] | None = None
        self._hist: deque[bool] = deque(maxlen=3)
        self._lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def start(self, target: dict, lang: str) -> str:
        with self._lock:
            self.target = {**target, "since": time.time(), "lang": lang, "last_x": 0.5}
            self._hist.clear()
        print(f"[watch] watching for {target['kind']} '{target['label']}'", flush=True)
        L = lang if lang in SAY["start"] else "en"
        return SAY["start"][L].format(x=target["label"])

    def stop(self, lang: str) -> str:
        self.target = None
        L = lang if lang in SAY["stopped"] else "en"
        return SAY["stopped"][L]

    def _detect(self, frame, words: list[str]) -> list[tuple[float, float]]:
        """-> [(x_centre, confidence)] with our own YOLO-World (the guide's may be busy with other words)."""
        if getattr(self.hub, "fake", False):
            return []
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO("yolov8s-worldv2.pt")
        if self._classes != words:
            self._model.set_classes(words)
            self._classes = list(words)
        import torch
        res = self._model.predict(frame, conf=0.2, iou=0.5, imgsz=640, verbose=False,
                                  device=0 if torch.cuda.is_available() else "cpu")[0]
        return [((float(b[0]) + float(b[2])) / 2, float(c)) for b, c in zip(res.boxes.xyxyn.tolist(), res.boxes.conf.tolist())]

    def check(self, t: dict, frame) -> float | None:
        """One look. -> x position (0..1) if seen in this picture, else None."""
        if t["kind"] == "face":
            from .faces import facebook
            f = facebook.seen.get(t["name"])
            return f["x"] if f and time.time() - f["ts"] < 2.0 else None
        if t["kind"] == "text":
            boxes = self.hub.read_text(frame) if self.hub.is_ready("ocr") else []
            for b in boxes:
                words = re.findall(r"\w+", b.text.lower())
                text = " ".join(words)
                if all((w in words) or (len(w) > 3 and w in text) for w in t["want"]):
                    return (b.box[0] + b.box[2]) / 2
            return None
        hits = [h for h in self._detect(frame, t["words"]) if h[1] >= 0.25]
        return max(hits, key=lambda h: h[1])[0] if hits else None

    def _loop(self) -> None:
        while True:
            t = self.target
            time.sleep(1.5 if t and t["kind"] == "text" else 0.7)
            if t is None:
                continue
            L = t["lang"] if t["lang"] in SAY["found"] else "en"
            if time.time() - t["since"] > TIMEOUT_S:
                self.target = None
                self.say(SAY["timeout"][L].format(x=t["label"]), L)
                continue
            live = self.reader.latest_frame()
            if live is None:
                continue
            try:
                x = self.check(t, live[0])
            except Exception as e:
                print(f"[watch] check failed: {e}", flush=True)
                x = None
            self._hist.append(x is not None)
            if x is not None:
                t["last_x"] = x
            if sum(self._hist) >= 2 and self.target is t:
                self.target = None
                side = "left" if t["last_x"] < 0.38 else "right" if t["last_x"] > 0.62 else "ahead"
                text = SAY["found"][L].format(x=t["label"], side=SIDE[side][L])
                print(f"[watch] FOUND '{t['label']}' ({side}) after {time.time() - t['since']:.0f} s", flush=True)
                self.say(text, L)

    def summary(self) -> dict | None:
        t = self.target
        return {"kind": t["kind"], "label": t["label"], "for_s": round(time.time() - t["since"])} if t else None


__all__ = ["Watch", "parse", "STOP_RE"]
