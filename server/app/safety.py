"""3.7 - ALWAYS-ON obstacle warnings while you walk (not only while Yanwa is guiding you).

In the coffee-shop test you walked straight toward an obstacle and Yanwa said nothing: warnings only
existed inside guidance. For a blind person without a cane that is the most important job, so this
runs after every depth+segmentation picture (~3 per second), guidance or not.

When does it speak?
  - Something is in your WALKING CORRIDOR (a strip as wide as a person, from segmentation + depth),
    confirmed in 2 of the last 3 pictures, and
  - you are MOVING TOWARD IT: either the step counter felt a step in the last 1.6 s, or the obstacle got
    steadily closer over the last ~1.5 s (>= 25 cm, no sudden jump). The second rule works even when
    soft steps aren't counted, and standing still in front of a table never triggers a warning.
  - "Careful, a chair ahead, about 1 metre." at <= 1.3 m; "Stop! A chair right in front of you." at <= 0.8 m.
  - Once per obstacle; again only after it has gone away. Stairs seen by segmentation ahead within 3 m:
    always announced (once per 20 s). Phone pointing at the floor while walking: "hold the phone up".
  - While guidance is active, the guide does this itself (one voice at a time).
  - "Yanwa, warnings off" / "warnings on" (for a crowded place); default on (WOL_SAFETY=1).
"""
from __future__ import annotations

import hashlib
import os
import time
from collections import deque

from . import config
from .trail import trail

WARN_M = 1.3
STOP_M = 0.8
TEXT = {
    # 3.7.1: no distance in the sentence -> the same few sentences every time -> voiced once, then instant
    # (a new number meant a new voice file each time: ~1.5 s late)
    "careful": {"en": "Careful, {obj} ahead.", "ar": "Attention، {obj} قدّامك.",
                "fr": "Attention, {obj} devant toi.", "es": "Cuidado, {obj} delante.",
                "de": "Vorsicht, {obj} vor dir.", "ru": "Осторожно, впереди {obj}."},
    "stop": {"en": "Stop! {Obj} right in front of you.", "ar": "Stop! {obj} قدّامك بالزبط.",
             "fr": "Stop ! {Obj} juste devant toi.", "es": "¡Para! {Obj} justo delante.",
             "de": "Stopp! {Obj} direkt vor dir.", "ru": "Стоп! Прямо перед тобой {obj}."},
    "stairs": {"en": "Careful, stairs ahead.", "ar": "Attention، في درج قدّامك.",
               "fr": "Attention, escaliers devant.", "es": "Cuidado, escaleras delante.",
               "de": "Vorsicht, Treppe vor dir.", "ru": "Осторожно, впереди лестница."},
    # 3.9 bonus (brief): "warnings without being asked (closed door in front of you)"
    "door_closed": {"en": "Careful, a closed door ahead.", "ar": "Attention، في باب مسكّر قدّامك.",
                    "fr": "Attention, une porte fermée devant toi.", "es": "Cuidado, una puerta cerrada delante.",
                    "de": "Vorsicht, eine geschlossene Tür vor dir.", "ru": "Осторожно, впереди закрытая дверь."},
    "raise": {"en": "Hold the phone up, pointing ahead. I can't see where you're walking.",
              "ar": "إرفع التلفون لَقدّام، ما عم شوف وين ماشي.",
              "fr": "Lève le téléphone, droit devant. Je ne vois pas où tu marches.",
              "es": "Sube el teléfono, apuntando al frente. No veo por dónde caminas.",
              "de": "Halte das Handy hoch, nach vorne. Ich sehe nicht, wohin du gehst.",
              "ru": "Подними телефон и направь вперёд. Я не вижу, куда ты идёшь."},
    "on": {"en": "Obstacle warnings are on.", "ar": "التنبيهات شغّالة.", "fr": "Les alertes d'obstacles sont activées.",
           "es": "Avisos de obstáculos activados.", "de": "Hinderniswarnungen sind an.",
           "ru": "Предупреждения о препятствиях включены."},
    "off": {"en": "Obstacle warnings are off. Say 'warnings on' to turn them back on.",
            "ar": "طفّيت التنبيهات. قول 'warnings on' لترجع تشغّلها.",
            "fr": "Alertes d'obstacles désactivées. Dis « alertes activées » pour les remettre.",
            "es": "Avisos desactivados. Di 'avisos activados' para volver a activarlos.",
            "de": "Hinderniswarnungen sind aus. Sag 'Warnungen an', um sie wieder einzuschalten.",
            "ru": "Предупреждения выключены. Скажи «предупреждения включить», чтобы вернуть их."},
}
SOMETHING = {"en": "something", "ar": "شي", "fr": "quelque chose", "es": "algo", "de": "etwas", "ru": "что-то"}


def metres(d: float, lang: str) -> str:
    if d < 1.0:
        cm = max(10, int(round(d * 10)) * 10)
        return {"ar": f"{cm} سنتي", "fr": f"{cm} centimètres", "es": f"{cm} centímetros", "de": f"{cm} Zentimeter",
                "ru": f"{cm} сантиметров"}.get(lang, f"{cm} centimetres")
    m = round(d * 2) / 2
    return {"ar": f"{m:g} متر", "fr": f"{m:g} mètre" + ("s" if m > 1 else ""), "es": f"{m:g} metro" + ("s" if m > 1 else ""),
            "de": f"{m:g} Meter", "ru": f"{m:g} метра"}.get(lang, f"{m:g} metre" + ("s" if m > 1 else ""))


class SafetyMonitor:
    def __init__(self, speaker, send, guide_active, lang, busy=lambda: False) -> None:
        self.speaker, self.send, self.guide_active, self.lang = speaker, send, guide_active, lang
        self.busy = busy          # 3.7.1: True while you talk to Yanwa or it answers: no "careful" then
        self.enabled = os.getenv("WOL_SAFETY", "1") != "0"
        self.hist: deque[tuple[float, float | None, str | None]] = deque(maxlen=8)
        self.warned: dict | None = None      # {"key", "d", "ts"} last obstacle warned about
        self.said_at = 0.0
        self.stairs_at = 0.0
        self.door_hist: deque[bool] = deque(maxlen=3)   # 3.9 closed-door votes
        self.door_warned_at = 0.0
        self.door_seen_at = 0.0
        self.raise_at = 0.0
        self.last = ""

    def set_enabled(self, on: bool, lang: str) -> str:
        self.enabled = on
        return TEXT["on" if on else "off"].get(lang, TEXT["on" if on else "off"]["en"])

    # ---------------------------------------------------------------- called by the live map
    def check(self, livemap) -> None:
        if not self.enabled or self.guide_active():
            self.hist.clear()
            return
        now = time.time()
        L = self.lang() if self.lang() in TEXT["careful"] else "en"
        walking = trail.walking_cadence()
        # stairs (segmentation): said when you walk toward them (not every time you look at them sitting down)
        st = livemap.stairs
        if st and walking and now - st["ts"] < 1.0 and abs(st["x"] - 0.5) < 0.3 and st["distance"] < 3.0 \
                and now - self.stairs_at > 30:
            self.stairs_at = now
            self._say("stairs", L)
            return
        if self._closed_door(livemap, now, walking, L):
            return
        path = livemap.path_ahead()
        stepping = walking
        if not path["ok"]:
            if path["why"] == "pointing down" and stepping and now - self.raise_at > 20:
                self.raise_at = now
                self._say("raise", L)
            self.hist.clear()
            return
        d, label = path["dist"], path["label"]
        self.hist.append((now, d, label))
        if self.warned and (d is None or d > 2.0) and now - self.warned["ts"] > 3:
            self.warned = None                       # that obstacle is gone: re-arm
        if d is None or d > WARN_M:
            return
        # 3.7.1: MOVING = a walking rhythm from the step counter, or one recent step AND the obstacle getting
        # steadily closer. Sitting still (or people walking past you) never counts - in the coffee shop the
        # old rule warned constantly while sitting and talked over every question.
        if not (stepping or (trail.walking(3.0) and self._approaching(now))):
            return
        level = "stop" if d <= STOP_M else "careful"
        if level == "careful" and self.busy():
            return                         # you're talking to Yanwa / it's answering: don't interrupt
        key = (label, level)
        _, _, steps_now = trail.position()
        if self.warned and steps_now <= self.warned.get("steps", -1) and now - self.warned["ts"] < 15:
            return     # 3.7.1: no new step since the last warning = you haven't moved: say nothing more
        if self.warned and (self.warned["key"] == key or (level == "careful" and self.warned["key"][1] == "stop")):
            return
        if self.warned and self.warned["key"][0] == label and now - self.warned["ts"] < 12 and level == "careful":
            return
        if now - self.said_at < 5 and level == "careful":
            return
        self.warned = {"key": key, "d": d, "ts": now, "steps": steps_now}
        from .guide import OBSTACLE_NAMES
        names = OBSTACLE_NAMES.get(label or "")
        obj = names.get(L, names["en"]) if names else SOMETHING.get(L, "something")
        if L in ("en", "fr", "es", "de"):
            obj_l = obj[:1].lower() + obj[1:] if obj not in ("Glass",) else "glass"
        else:
            obj_l = obj
        self._say(level, L, obj=obj_l, Obj=obj[:1].upper() + obj[1:])

    def _closed_door(self, livemap, now: float, walking: bool, L: str) -> bool:
        """3.9: a door ahead (centred, <= 3.5 m), measured CLOSED in 2 of the last 3 pictures, while you walk
        toward it -> "Careful, a closed door ahead." once; again only after no door was seen for 5 s."""
        ld = getattr(livemap, "last_door", None)
        fresh = ld is not None and now - ld["ts"] < 1.0 and ld.get("distance") is not None and ld["distance"] <= 3.5
        if not fresh:
            if self.door_warned_at and now - self.door_seen_at > 5:
                self.door_warned_at = 0.0          # that door is gone: re-arm
            return False
        self.door_seen_at = now
        self.door_hist.append(ld["state"] == "closed")
        if sum(self.door_hist) < 2 or self.door_warned_at:
            return False
        if not (walking or trail.walking(3.0)) or self.busy():
            return False
        self.door_warned_at = now
        print(f"[safety] closed door ahead ({ld['distance']:.1f} m; inside {ld.get('inside_m')} m vs frame "
              f"{ld.get('frame_m')} m, door pixels {ld.get('door_pixels')})", flush=True)
        self._say("door_closed", L)
        return True

    def _approaching(self, now: float) -> bool:
        """The nearest thing in the corridor got steadily closer over the last ~0.4-2 s (no jump)."""
        pts = [(t, d) for t, d, _ in self.hist if d is not None and now - t <= 2.0]
        if len(pts) < 3:
            return False
        if len(pts) < 4:
            return False
        t0, d0 = pts[0]
        t1, d1 = pts[-1]
        if t1 - t0 < 0.6 or d0 - d1 < 0.35:
            return False
        steps = [a[1] - b[1] for a, b in zip(pts, pts[1:])]   # positive = closer
        return all(s > -0.15 for s in steps) and max(steps) < 1.0

    def _say(self, name: str, lang: str, **fmt) -> None:
        text = TEXT[name].get(lang, TEXT[name]["en"]).format(**fmt)
        url = None
        if self.speaker.available():
            try:
                audio = self.speaker.synthesize(text, lang, cache=True)
                key = hashlib.sha1(f"{lang}:{text}".encode()).hexdigest()[:16]
                if self.speaker.last_engine == "azure-fallback":
                    key = "f" + key[1:]          # 3.7.1: stand-in voice: its own file, the real one is made later
                path = config.ANSWERS_DIR / f"cue_{key}.mp3"
                if not path.exists() or self.speaker.last_engine == "azure-fallback":
                    path.write_bytes(audio)
                url = f"/api/cues/{key}.mp3"
            except Exception as e:
                print(f"[safety] voice failed, phone voice used: {e}", flush=True)
        from .arabizi import to_latn
        from .tts import PHONE_LANG
        self.send({"type": "say", "text": to_latn(text) if lang == "ar" else text, "speech": text, "audio_url": url,
                   "phone_lang": PHONE_LANG.get(lang, "en-US"), "pan": 0.0, "urgent": True})
        self.said_at = time.time()
        self.last = text
        x, y, s = trail.position()
        print(f"[safety] says: {text} | step {s}", flush=True)

    def prepare(self, lang: str) -> None:
        """Voice the common warnings once at start-up (in a background thread), so they play instantly."""
        from .guide import OBSTACLE_NAMES
        time.sleep(30)                    # 3.7.1: after start-up, not during it (it slowed everything down)
        L = lang if lang in TEXT["careful"] else "en"
        for label in ("chair", "table", "desk", "person", "wall", "counter", "door", "glass", "bag", ""):
            names = OBSTACLE_NAMES.get(label)
            obj = names.get(L, names["en"]) if names else SOMETHING.get(L, "something")
            obj_l = obj[:1].lower() + obj[1:] if L in ("en", "fr", "es", "de") and obj != "Glass" else obj
            for level in ("careful", "stop"):
                text = TEXT[level][L].format(obj=obj_l, Obj=obj[:1].upper() + obj[1:])
                try:
                    if self.speaker.available():
                        self.speaker.synthesize(text, L, cache=True)
                        if self.speaker.last_engine == "azure-fallback":
                            print("[safety] Lebanese voice not answering: warnings will be voiced when needed",
                                  flush=True)
                            return
                except Exception:
                    return
        for name in ("door_closed", "stairs", "raise"):          # 3.9: the fixed sentences too
            try:
                if self.speaker.available():
                    self.speaker.synthesize(TEXT[name][L], L, cache=True)
            except Exception:
                break
        print(f"[safety] warnings voiced in advance ({L})", flush=True)

    def summary(self) -> dict:
        return {"warnings": "on" if self.enabled else "off", "last_warning": self.last}
