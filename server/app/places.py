"""3.10 - Saved places: "Yanwa, save this place as parking" ... later "Yanwa, take me back to parking".

A place is stored with:
  - GPS (lat, lon, accuracy) - for outdoors and far away;
  - the step-track position (x, y in metres, this server run only) - for indoors, where GPS is ~10-30 m off.
Going back: GPS legs while it is far (> 12 m or more than the GPS error), then homing on the step track for the
last metres; "You're about where you saved parking." There is no camera target for a place, so the arrival is
"about" - said honestly. Stored in data/places.json (on the laptop only); "forget the place parking" deletes it.
"""
from __future__ import annotations

import json
import re
import threading
import time

from . import config

PATH = config.DATA_DIR / "places.json"
STARTED = time.time()     # step-track positions are only valid during this server run

SAVE_RE = re.compile(
    r"(?:save|remember|mark|store) (?:this|the|my current|where i am|this spot|this place|here)\s*(?:place|spot|location)?"
    r"\s*(?:as|called|named)\s+(?:the |my )?(?P<en>[\w' -]{2,30})|"
    r"(?:save|remember) (?:where i )?(?:parked|my car)(?P<car>)|"
    r"(?:enregistre|retiens|m[ée]morise) (?:cet endroit|ce lieu|ici) (?:comme|sous le nom(?: de)?)\s+(?:la |le |l')?(?P<fr>[\w' -]{2,30})|"
    r"(?:guarda|recuerda) (?:este lugar|aqu[ií]) como\s+(?:el |la |mi )?(?P<es>[\w' -]{2,30})|"
    r"(?:speicher|merk dir) (?:diesen ort|hier) als\s+(?P<de>[\w' -]{2,30})|"
    r"(?:احفظ|إحفظ|تذكّر|تذكر|سجّل) (?:هالمحل|هالمكان|هون|هيدا المحل|المكان) (?:باسم|بإسم|ك|اسمو|إسمو)\s*(?P<ar>[\w\s]{2,30})|"
    r"(?:e7faz|ehfaz|7fooz|sajjel) (?:hal ma7al|hal mahal|hon|hal makan) (?:b[ie]sm|ka|esmo)\s*(?P<az>[\w' -]{2,30})", re.I)
FORGET_RE = re.compile(r"(?:forget|delete) the place\s+(?P<n>[\w' -]{2,30})|(?:انسى|امحي) المحل\s+(?P<a>[\w\s]{2,30})", re.I)
SAVED = {"en": "Saved this place as {n}.", "ar": "حفظت هالمحل باسم {n}.", "fr": "J'ai enregistré cet endroit : {n}.",
         "es": "Guardé este lugar como {n}.", "de": "Ich habe diesen Ort als {n} gespeichert.",
         "ru": "Сохранил это место как {n}."}
SAVED_NO_GPS = {"en": " No GPS here, so I can only guide you back to it by your steps, until the server restarts.",
                "ar": " ما في GPS هون، فبرجّعك عليه بس بعدّ الخطوات، لحدّ ما يرجع يشتغل السيرفر.",
                "fr": " Pas de GPS ici : je ne pourrai t'y ramener qu'avec tes pas, jusqu'au redémarrage du serveur.",
                "es": " Aquí no hay GPS: solo podré guiarte con tus pasos, hasta que se reinicie el servidor.",
                "de": " Hier kein GPS: zurück nur über deine Schritte, bis der Server neu startet.",
                "ru": " Здесь нет GPS: вернуть смогу только по шагам, до перезапуска сервера."}
NO_WAY = {"en": "I saved {n} without GPS before the last restart, so I can't find the way there any more. Sorry.",
          "ar": "حفظت {n} بلا GPS قبل آخر تشغيل، فما بقى فيني لاقي الطريق. Sorry.",
          "fr": "J'ai enregistré {n} sans GPS avant le dernier redémarrage, je ne peux plus retrouver le chemin. Désolé.",
          "es": "Guardé {n} sin GPS antes del último reinicio, ya no puedo encontrar el camino. Lo siento.",
          "de": "{n} wurde ohne GPS vor dem letzten Neustart gespeichert, ich finde den Weg nicht mehr. Tut mir leid.",
          "ru": "{n} сохранено без GPS до перезапуска, дорогу уже не найти. Извини."}
FORGOT = {"en": "Deleted the place {n}.", "ar": "محيت المحل {n}.", "fr": "Lieu {n} supprimé.", "es": "Borré el lugar {n}.",
          "de": "Ort {n} gelöscht.", "ru": "Место {n} удалено."}


class Places:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        try:
            self.items: dict[str, dict] = json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {}
        except Exception:
            self.items = {}

    def _save(self) -> None:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        PATH.write_text(json.dumps(self.items, ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def name_from(question: str) -> str | None:
        m = SAVE_RE.search(question)
        if not m:
            return None
        if m.group("car") is not None:
            return "car"
        n = next((g for k, g in m.groupdict().items() if k != "car" and g), None)
        return re.sub(r"[.!?؟،,]+$", "", n.strip()).lower() if n else None

    def save(self, name: str) -> dict:
        from .compass import compass
        from .route import gps
        from .trail import trail
        x, y, steps = trail.position()
        g = gps.now()
        p = {"name": name, "saved_at": time.time(), "pos": [x, y], "steps": steps, "heading": compass.now(),
             "gps": [g.lat, g.lon, g.acc] if g else None}
        with self._lock:
            self.items[name] = p
            self._save()
        print(f"[places] saved '{name}' (GPS {'yes' if g else 'no'}, track {x:.1f},{y:.1f})", flush=True)
        return p

    def match(self, question: str) -> dict | None:
        q = f" {question.lower()} "
        for name in sorted(self.items, key=len, reverse=True):
            if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", q):
                return self.items[name]
        return None

    def forget(self, question: str) -> str | None:
        m = FORGET_RE.search(question)
        if not m:
            return None
        n = (m.group("n") or m.group("a") or "").strip().lower()
        with self._lock:
            hit = next((k for k in self.items if k == n or k in n), None)
            if hit:
                self.items.pop(hit)
                self._save()
        return hit

    @staticmethod
    def track_valid(p: dict) -> bool:
        return p.get("saved_at", 0) >= STARTED and p.get("pos") is not None


places = Places()

__all__ = ["places", "Places", "SAVED", "SAVED_NO_GPS", "NO_WAY", "FORGOT", "FORGET_RE"]
