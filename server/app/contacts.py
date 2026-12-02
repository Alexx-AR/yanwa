"""3.7 - "Yanwa, call Mom": a small contact list kept on the laptop (data/contacts.json).

Why not the iPhone's own contacts? A website (our phone app runs in Safari) is not allowed to read the
phone's address book, and iOS never lets a website dial by itself: it always shows its own "Call" button,
which needs one tap. So the caretaker enters the people the blind person calls most on the dashboard
(name, other names like "Mama"/"ماما", number), Yanwa finds the name in the sentence, says "Calling Mom,
tap the screen", and the whole phone screen becomes one big call button (tel: link -> iOS asks -> tap).
"""
from __future__ import annotations

import difflib
import json
import re
import threading

from . import config

PATH = config.DATA_DIR / "contacts.json"

CALL_RE = re.compile(
    r"^\W*(?:(?:please|can you|could you|yanwa)\W+)*(?:call|phone|ring|dial|give\W+\w+\W+a\W+call)\W+(?P<en>.+?)\W*$|"
    r"(?:appelle|appeler|t[ée]l[ée]phone\W+[àa])\W+(?P<fr>.+?)\W*$|"
    r"(?:llama|llamar)\W+(?:a\W+)?(?P<es>.+?)\W*$|"
    r"ruf\W+(?P<de>.+?)\W+an\W*$|(?:anrufen)\W+(?P<de2>.+?)\W*$|"
    r"(?:позвони|набери)\W+(?P<ru>.+?)\W*$|"
    r"(?:^|\s)(?:اتّ?صل|إتّ?صل|اتصلي|تلفن|تلفني|دقّ|دق|دقي)\s+(?:ب|بـ|ل|لـ|على|عَ|عل)?\s*(?P<ar>.+?)\W*$|"
    r"(?:^|\s)(?:da2|de2|dee2|2e2|talfen|telfen|etasel|ettasel)\s+(?:la|l|3a)?\s*(?P<lat>.+?)\W*$", re.I)


class Contacts:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.items: list[dict] = []
        try:
            self.items = json.loads(PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass

    def save(self) -> None:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            PATH.write_text(json.dumps(self.items, ensure_ascii=False, indent=1), encoding="utf-8")

    def add(self, name: str, number: str, aliases: str = "") -> dict:
        number = re.sub(r"[^\d+]", "", number)
        if not name.strip() or len(number) < 4:
            raise ValueError("a name and a phone number are needed")
        item = {"name": name.strip(), "number": number,
                "aliases": [a.strip() for a in re.split(r"[,،;]", aliases) if a.strip()]}
        with self._lock:
            self.items = [c for c in self.items if c["name"].lower() != item["name"].lower()] + [item]
        self.save()
        return item

    def remove(self, name: str) -> bool:
        with self._lock:
            n = len(self.items)
            self.items = [c for c in self.items if c["name"].lower() != name.strip().lower()]
            changed = len(self.items) != n
        if changed:
            self.save()
        return changed

    def find(self, said: str) -> dict | None:
        """Best contact for the words after "call" (exact name/alias, inside the sentence, or close spelling)."""
        said_l = re.sub(r"[^\w\s]", " ", said.lower()).strip()
        said_l = re.sub(r"^(?:my|the|ma|mon|mi|meine?|ل|لـ)\s+", "", said_l)
        names: list[tuple[str, dict]] = []
        for c in self.items:
            for n in [c["name"], *c.get("aliases", [])]:
                names.append((n.lower(), c))
        for n, c in names:
            if n == said_l or re.search(rf"(?:^|\s){re.escape(n)}(?:\s|$)", said_l):
                return c
        best = difflib.get_close_matches(said_l, [n for n, _ in names], n=1, cutoff=0.72)
        if best:
            return next(c for n, c in names if n == best[0])
        return None


def call_request(question: str) -> str | None:
    """-> the words naming who to call, or None if it isn't a call request."""
    m = CALL_RE.search(question.strip())
    if not m:
        return None
    for k in ("en", "fr", "es", "de", "de2", "ru", "ar", "lat"):
        if m.group(k):
            return m.group(k)
    return None


CALLING = {"en": "Calling {name}. Tap the screen to call.", "ar": "عم دقّ لـ {name}. دقّ عالشاشة لتتّصل.",
           "fr": "J'appelle {name}. Touche l'écran pour appeler.", "es": "Llamando a {name}. Toca la pantalla para llamar.",
           "de": "Ich rufe {name} an. Tippe auf den Bildschirm, um anzurufen.",
           "ru": "Звоню: {name}. Нажми на экран, чтобы позвонить."}
NO_CONTACT = {"en": "I don't have {name} in your contacts. Your caretaker can add them on the dashboard.",
              "ar": "ما عندي {name} بالـ contacts. فيك تطلب يزيدو عالـ dashboard.",
              "fr": "Je n'ai pas {name} dans tes contacts. Ton aidant peut l'ajouter sur le tableau de bord.",
              "es": "No tengo a {name} en tus contactos. Tu cuidador puede añadirlo en el panel.",
              "de": "{name} ist nicht in deinen Kontakten. Deine Betreuungsperson kann es im Dashboard hinzufügen.",
              "ru": "У меня нет контакта {name}. Помощник может добавить его на панели."}

contacts = Contacts()
