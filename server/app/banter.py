"""3.9 - Proactive football banter (the easter egg): Yanwa notices Liverpool or Manchester United colours by
itself and drops ONE light joke - never interrupting, never during guidance or a warning.

How a club is recognised (two independent signals, either one is enough):
  1. TEXT the camera READ (OCR on every kept frame): "Liverpool", "LFC", "YNWA", "You'll never walk alone",
     "Anfield" / "Manchester United", "Man Utd", "MUFC", "Old Trafford", "Red Devils", "Glory glory".
  2. A football shirt / scarf the detector found -> its crop is compared by CLIP (zero-shot, the same
     multilingual CLIP as search) with descriptions of each club's kit and crest, AND with "a plain red t-shirt"
     and "another club's shirt". A club counts only if it wins clearly (probability >= 0.55 and >= 0.2 ahead of
     the plain red shirt) - both clubs play in red, so a red T-shirt alone must not trigger anything.

When it speaks: the next quiet moment (nobody talking, Yanwa not answering, not guiding), within 60 s of the
sighting, prefixed "btw…". At most once every 3 minutes per club. "Yanwa, no more football" turns it off.
The dashboard (Test results tab) has buttons to trigger it on demand for the presentation.
"""
from __future__ import annotations

import os
import random
import re
import threading
import time

import numpy as np

from . import config

TEXT_CLUES = {
    "lfc": re.compile(r"\bliverpool\b|\blfc\b|\bynwa\b|never\s+walk\s+alone|\banfield\b|ليفربول|ليڤربول", re.I),
    "mufc": re.compile(r"manchester\s+united|\bman\.?\s*u(td|nited)\b|\bmufc\b|old\s+trafford|red\s+devils|"
                       r"glory\s+glory|مانشستر\s+يونايتد|مانشستر", re.I),
}
KIT_WORDS = {"football jersey", "scarf", "football", "flag", "banner"}
PROMPTS = {
    "lfc": "a Liverpool FC football shirt, scarf or flag with the Liverbird crest",
    "mufc": "a Manchester United football shirt, scarf or flag with the red devil crest",
    "red": "a plain red t-shirt",
    "other": "a football shirt of another club",
    "none": "a photo of a room or a street",
}
MIN_PROB = 0.55
MIN_MARGIN = 0.20
COOLDOWN_S = float(os.getenv("WOL_BANTER_COOLDOWN", "180"))
STALE_S = 60.0

# Alex supports Liverpool, the professor Manchester United: playful rivalry, never mean, no facts that age.
# {item} = what was seen: a shirt, a scarf, a flag/banner, a ball, or a sign (text read by OCR).
ITEMS = {
    "football jersey": {"en": "shirt", "ar": "قميص", "fr": "maillot", "es": "camiseta", "de": "Trikot", "ru": "футболку"},
    "scarf": {"en": "scarf", "ar": "إيشارب", "fr": "écharpe", "es": "bufanda", "de": "Schal", "ru": "шарф"},
    "flag": {"en": "flag", "ar": "علم", "fr": "drapeau", "es": "bandera", "de": "Fahne", "ru": "флаг"},
    "banner": {"en": "banner", "ar": "يافطة", "fr": "banderole", "es": "pancarta", "de": "Banner", "ru": "баннер"},
    "football": {"en": "ball", "ar": "طابة", "fr": "ballon", "es": "balón", "de": "Ball", "ru": "мяч"},
    "text": {"en": "sign", "ar": "يافطة", "fr": "panneau", "es": "cartel", "de": "Schild", "ru": "надпись"},
}
JOKES = {
    "mufc": {
        "en": ["Btw, watch out... I just spotted a Red Devils {item}. We're in enemy territory. Act natural.",
               "Btw, careful: Manchester United {item} ahead. I'd warn you like any obstacle, but I respect it. Mostly.",
               "Btw, a Red Devils {item}. I'll keep my voice down. Some rivalries are best whispered.",
               "Btw, Manchester United {item} detected. Every great story needs a great rival. Respect.",
               "Btw, a Manchester United {item}! If it belongs to the doctor, I take back everything. Almost everything."],
        "ar": ["بالمناسبة، دير بالك... شفت {item} للـ Red Devils. نحنا بأرض العدو. تصرّف طبيعي.",
               "بالمناسبة، في {item} مانشستر يونايتد قدّامك. بنبّهك متل أي عائق... بس بحترمن. تقريباً.",
               "بالمناسبة، {item} للـ Red Devils. رح وطّي صوتي... في منافسات بتنحكى وشوشة.",
               "بالمناسبة، {item} مانشستر يونايتد. كل قصة حلوة بدها منافس قوي. Respect.",
               "بالمناسبة، {item} مانشستر يونايتد! إذا للدكتور، بسحب كل كلامي... تقريباً كلّو."],
        "fr": ["Au fait, attention... je viens de repérer un {item} des Red Devils. On est en territoire ennemi. Reste naturel.",
               "Au fait, un {item} de Manchester United. Je baisse la voix, certaines rivalités se chuchotent.",
               "Au fait, un {item} de Manchester United ! S'il est au docteur, je retire tout. Presque tout."],
        "es": ["Por cierto, cuidado... acabo de ver una {item} de los Red Devils. Estamos en territorio enemigo. Disimula.",
               "Por cierto, {item} del Manchester United. Bajo la voz, hay rivalidades que se susurran.",
               "Por cierto, ¡{item} del Manchester United! Si es del doctor, retiro todo. Casi todo."],
        "de": ["Übrigens, Achtung... ich sehe ein {item} der Red Devils. Wir sind im Feindesland. Ganz natürlich bleiben.",
               "Übrigens, ein {item} von Manchester United! Wenn es dem Doktor gehört, nehme ich alles zurück. Fast alles."],
        "ru": ["Кстати, осторожно... вижу {item} «Красных дьяволов». Мы на вражеской территории. Веди себя естественно.",
               "Кстати, {item} Манчестер Юнайтед! Если это доктора, беру свои слова назад. Почти все."],
    },
    "lfc": {
        "en": ["Btw, I spotted a Liverpool {item}. Finally, a friendly face. Well... a friendly {item}.",
               "Btw, Liverpool {item} detected! Now that is a good sign.",
               "Btw, a Liverpool {item}. Excellent taste. I may be slightly biased.",
               "Btw, a Liverpool {item}. Home ground. You can relax now."],
        "ar": ["بالمناسبة، شفت {item} ليفربول. أخيراً وجّ صديق... أو {item} صديق.",
               "بالمناسبة، {item} ليفربول! هيدي إشارة حلوة.",
               "بالمناسبة، {item} ليفربول. ذوقك عالي، وأنا مش محايد أبداً.",
               "بالمناسبة، {item} ليفربول. صرنا بأرضنا، فيك ترتاح."],
        "fr": ["Au fait, un {item} de Liverpool. Enfin un visage ami. Enfin... un {item} ami.",
               "Au fait, {item} de Liverpool ! Voilà un bon signe."],
        "es": ["Por cierto, una {item} del Liverpool. Por fin una cara amiga. Bueno... una {item} amiga.",
               "Por cierto, ¡{item} del Liverpool! Eso es buena señal."],
        "de": ["Übrigens, ein {item} von Liverpool! Das ist ein gutes Zeichen."],
        "ru": ["Кстати, вижу {item} Ливерпуля! Хороший знак."],
    },
}
OFF_RE = re.compile(r"no more football|stop (the )?football|football (jokes )?off|plus de foot|"
                    r"بلا فوتبول|خلص فوتبول|bala football|khalas football", re.I)
ON_RE = re.compile(r"football (jokes )?on|turn on football|remets le foot|رجّع الفوتبول|rajje3 el football", re.I)
SAID_OFF = {"en": "OK, no more football jokes.", "ar": "ماشي، بلا نكت فوتبول.", "fr": "D'accord, fini les blagues de foot.",
            "es": "Vale, se acabaron los chistes de fútbol.", "de": "Okay, keine Fußballwitze mehr.",
            "ru": "Хорошо, больше никаких футбольных шуток."}
SAID_ON = {"en": "Football jokes are back on.", "ar": "رجعت نكت الفوتبول.", "fr": "Les blagues de foot sont de retour.",
           "es": "Vuelven los chistes de fútbol.", "de": "Fußballwitze sind wieder an.", "ru": "Футбольные шутки снова включены."}


class Banter:
    def __init__(self, hub, db, say, quiet, lang) -> None:
        """say(text, lang) speaks a fixed sentence; quiet() -> True when nobody is talking and Yanwa is idle."""
        self.hub, self.db, self.say, self.quiet, self.lang = hub, db, say, quiet, lang
        self.enabled = os.getenv("WOL_BANTER", "1") != "0"
        self.pending: dict | None = None
        self.said_at: dict[str, float] = {}
        self.last: dict | None = None
        self._text_vecs: dict[str, np.ndarray] | None = None
        self._recent: list[str] = []
        self._lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------ recognising
    def on_frame(self, frame_id: int, result: dict) -> None:
        """Enricher listener: called after OCR + detection of every kept frame."""
        if not self.enabled:
            return
        try:
            club, why = self._club_from_text(result.get("text") or "")
            if club is None:
                kits = [d for d in result.get("detections", []) if d.get("label") in KIT_WORDS and d.get("conf", 0) >= 0.3]
                if kits:
                    club, why = self._club_from_kit(frame_id, kits)
            if club:
                self.noticed(club, why, frame_id)
        except Exception as e:
            print(f"[banter] check failed: {e}", flush=True)

    @staticmethod
    def _club_from_text(text: str) -> tuple[str | None, str]:
        for club, rx in TEXT_CLUES.items():
            m = rx.search(text)
            if m:
                return club, f"text:read '{m.group(0)}'"
        return None, ""

    def _vecs(self) -> dict[str, np.ndarray] | None:
        if self._text_vecs is None and self.hub.is_ready("embedder"):
            vs = {k: self.hub.embed_text(p) for k, p in PROMPTS.items()}
            if all(v is not None for v in vs.values()):
                self._text_vecs = vs
        return self._text_vecs

    def _club_from_kit(self, frame_id: int, kits: list[dict]) -> tuple[str | None, str]:
        import cv2
        vecs = self._vecs()
        row = self.db.get_frame(frame_id) if self.db.available else None
        if vecs is None or not row:
            return None, ""
        img = cv2.imread(str(config.FRAMES_DIR / row["image_path"]))
        if img is None:
            return None, ""
        h, w = img.shape[:2]
        for d in sorted(kits, key=lambda d: -d.get("conf", 0))[:2]:
            x1, y1, x2, y2 = d["box"]
            crop = img[max(0, int(y1 * h)):int(y2 * h), max(0, int(x1 * w)):int(x2 * w)]
            if crop.size == 0 or min(crop.shape[:2]) < 24:
                continue
            v = self.hub.embed_image(crop)
            if v is None:
                continue
            keys = list(vecs)
            sims = np.array([float(np.dot(v, vecs[k])) for k in keys])
            p = np.exp(100 * (sims - sims.max()))
            p /= p.sum()
            probs = dict(zip(keys, p.round(3)))
            best = max(("lfc", "mufc"), key=lambda k: probs[k])
            self.last = {"ts": time.time(), "frame": frame_id, "probs": {k: float(v) for k, v in probs.items()}}
            if probs[best] >= MIN_PROB and probs[best] - probs["red"] >= MIN_MARGIN:
                return best, f"{d['label']}:looks like {best} (CLIP {probs[best]:.2f}, plain red {probs['red']:.2f})"
        return None, ""

    def noticed(self, club: str, why: str, frame_id: int | None = None) -> None:
        now = time.time()
        if now - self.said_at.get(club, 0) < COOLDOWN_S:
            return
        with self._lock:
            if self.pending is None:
                self.pending = {"club": club, "ts": now, "why": why}
                print(f"[banter] {club.upper()} noticed ({why}{f', frame {frame_id}' if frame_id else ''}) "
                      f"-> joke at the next quiet moment", flush=True)

    # ------------------------------------------------------------ speaking
    def _loop(self) -> None:
        quiet_since = None
        while True:
            time.sleep(0.5)
            p = self.pending
            if p is None:
                quiet_since = None
                continue
            now = time.time()
            if now - p["ts"] > STALE_S:
                with self._lock:
                    self.pending = None
                continue
            if not self.quiet():
                quiet_since = None
                continue
            quiet_since = quiet_since or now
            if now - quiet_since < 3.0:          # nobody has spoken for 3 s: a natural gap
                continue
            with self._lock:
                self.pending = None
            self.speak(p["club"], item=p["why"].split(":", 1)[0])

    def speak(self, club: str, lang: str | None = None, item: str = "football jersey") -> str:
        L = lang or self.lang()
        L = L if L in JOKES[club] else "en"
        options = [o for o in JOKES[club][L] if o not in self._recent] or JOKES[club][L]
        names = ITEMS.get(item) or ITEMS["football jersey"]
        text = random.choice(options)
        self._recent = (self._recent + [text])[-4:]     # don't tell the same joke twice in a row
        text = text.format(item=names.get(L, names["en"]))
        self.said_at[club] = time.time()
        print(f"[banter] says: {text}", flush=True)
        self.say(text, L)
        return text

    def command(self, question: str) -> str | None:
        """'Yanwa, no more football' / 'football jokes on'. -> the reply, or None if not a banter command."""
        if OFF_RE.search(question):
            self.enabled, self.pending = False, None
            return "off"
        if ON_RE.search(question):
            self.enabled = True
            return "on"
        return None

    def summary(self) -> dict:
        return {"enabled": self.enabled, "pending": bool(self.pending), "last_clip": self.last,
                "said": {k: round(time.time() - v) for k, v in self.said_at.items()}}


__all__ = ["Banter", "SAID_OFF", "SAID_ON"]
