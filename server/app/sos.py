"""3.11 - Emergency: "Yanwa, help!" or a FALL detected by the phone.

  1. "Yanwa, help" / "emergency" / "SOS" / "I fell" / "ساعدوني" / "w2e3t" (a short sentence, so "help me find my
     keys" is a normal question) -> ALERT at once.
  2. A fall: the phone's accelerometer sees ~0.15 s of free fall (|a| < 3 m/s²) then an impact (> 22 m/s²,
     2.2 g) within 1 s. A dropped phone looks the same, so Yanwa first ASKS: "Did you fall? Are you OK? Say
     I'm fine to cancel - otherwise I alert your caretaker in 20 seconds." For those 20 s no wake word is needed.
  3. ALERT: the caretaker dashboard (any tab) turns red with an alarm sound, the time, the GPS position (map
     link), and the live video; the phone offers a one-tap call to the emergency contact (iOS needs the tap).
  4. The caretaker presses "I'm on it" -> Yanwa tells the person: "Your caretaker saw the alert."
  "I'm fine" / "cancel" ends it at any time.
This is a helper, not an emergency service: the slide says so too.
"""
from __future__ import annotations

import re
import threading
import time

CHECK_S = 20.0

HELP_RE = re.compile(
    r"^\W*(?:yanwa\W+)?(?:help(?:\s+me)?|emergency|sos|s\.o\.s|i fell|i(?:'ve| have) fallen|i fell down|call for help|"
    r"au secours|aidez[- ]moi|à l'aide|je suis tomb[ée]e?|urgence|socorro|ayuda|me ca[ií]|emergencia|hilfe|notfall|"
    r"помогите|помощь|я упал|"
    r"ساعدوني|ساعدني|النجدة|الحقوني|وقعت|طوارئ|"
    r"sa3dooni|sa3edne|sa3idne|el najde|w2e3t|wa2a3t|2e3t)\W*$", re.I)
FINE_RE = re.compile(
    r"i'?m (?:fine|ok|okay|alright|all right|good)|i am (?:fine|ok|okay)|(?:it'?s )?ok(?:ay)?$|cancel|false alarm|"
    r"no(?:,| i)? didn'?t fall|just dropped|je vais bien|ça va|annule|estoy bien|cancela|mir geht'?s gut|abbrechen|"
    r"я в порядке|отмена|أنا منيح|انا منيح|منيح|ما في شي|ما وقعت|وقع التلفون|ana mni7|ana mnih|mni7|mnih|"
    r"ma fi shi|ma w2e3t|wa2a3 el telephone", re.I)

TEXT = {
    "ask": {"en": "Did you fall? Are you OK? Say I'm fine to cancel. Otherwise I'll alert your caretaker in 20 seconds.",
            "ar": "وقعت؟ إنت منيح؟ قول أنا منيح لإلغي. وإلّا بخبّر يلّي بيهتمّ فيك بعد عشرين ثانية.",
            "fr": "Tu es tombé ? Ça va ? Dis je vais bien pour annuler. Sinon j'alerte ton aidant dans 20 secondes.",
            "es": "¿Te caíste? ¿Estás bien? Di estoy bien para cancelar. Si no, aviso a tu cuidador en 20 segundos.",
            "de": "Bist du gestürzt? Alles okay? Sag mir geht's gut zum Abbrechen. Sonst alarmiere ich in 20 Sekunden.",
            "ru": "Ты упал? Всё в порядке? Скажи «я в порядке», чтобы отменить. Иначе через 20 секунд я подниму тревогу."},
    "alert": {"en": "I'm alerting your caretaker now, with your location.",
              "ar": "عم خبّر يلّي بيهتمّ فيك هلّق، مع مطرحك.",
              "fr": "J'alerte ton aidant maintenant, avec ta position.",
              "es": "Estoy avisando a tu cuidador ahora, con tu ubicación.",
              "de": "Ich alarmiere jetzt deine Betreuungsperson, mit deinem Standort.",
              "ru": "Поднимаю тревогу и отправляю твоё местоположение."},
    "call": {"en": " Tap the screen to call {name}.", "ar": " دقّ عالشاشة لتتّصل بـ {name}.",
             "fr": " Touche l'écran pour appeler {name}.", "es": " Toca la pantalla para llamar a {name}.",
             "de": " Tippe auf den Bildschirm, um {name} anzurufen.", "ru": " Нажми на экран, чтобы позвонить: {name}."},
    "cancelled": {"en": "OK, glad you're fine. Alert cancelled.", "ar": "الحمدالله إنّك منيح. لغيت التنبيه.",
                  "fr": "D'accord, content que tu ailles bien. Alerte annulée.",
                  "es": "Vale, me alegro de que estés bien. Alerta cancelada.",
                  "de": "Okay, schön, dass es dir gut geht. Alarm abgebrochen.", "ru": "Хорошо, рад, что ты в порядке. Тревога отменена."},
    "acked": {"en": "Your caretaker saw the alert and is on it.", "ar": "يلّي بيهتمّ فيك شاف التنبيه وعم يتصرّف.",
              "fr": "Ton aidant a vu l'alerte et s'en occupe.", "es": "Tu cuidador vio la alerta y se está ocupando.",
              "de": "Deine Betreuungsperson hat den Alarm gesehen und kümmert sich.",
              "ru": "Тревогу увидели, помощь в пути."},
}


def is_help(text: str) -> bool:
    return bool(HELP_RE.search(text.strip())) and len(text.split()) <= 5


class SOS:
    def __init__(self, say, send_phone, arm, lang, contacts) -> None:
        self.say, self.send_phone, self.arm, self.lang, self.contacts = say, send_phone, arm, lang, contacts
        self.state: dict | None = None
        self._lock = threading.Lock()

    def _L(self) -> str:
        L = self.lang()
        return L if L in TEXT["ask"] else "en"

    def fall_detected(self) -> None:
        with self._lock:
            if self.state is not None:
                return
            self.state = {"phase": "checking", "reason": "fall", "at": time.time(), "acked": False}
        print("[sos] fall detected by the phone -> asking if the person is OK (20 s)", flush=True)
        self.say(TEXT["ask"][self._L()], self._L())
        self.arm(CHECK_S + 6)
        st = self.state
        threading.Timer(CHECK_S + 6, lambda: self._timeout(st)).start()   # + the time to say the question

    def _timeout(self, st: dict) -> None:
        if self.state is st and st["phase"] == "checking":
            print("[sos] no answer after a fall -> ALERT", flush=True)
            self.alert("fall (no answer)")

    def alert(self, reason: str = "asked for help") -> None:
        from .route import gps
        g = gps.now()
        with self._lock:
            self.state = {"phase": "alert", "reason": reason, "at": time.time(), "acked": False,
                          "gps": [g.lat, g.lon, g.acc] if g else None}
        L = self._L()
        text = TEXT["alert"][L]
        c = self._emergency_contact()
        if c:
            text += TEXT["call"][L].format(name=c["name"])
            self.send_phone({"type": "call", "name": c["name"], "number": c["number"]})
        print(f"[sos] ALERT ({reason}) - GPS {'yes' if g else 'no'}, contact {c['name'] if c else 'none'}", flush=True)
        self.say(text, L)

    def _emergency_contact(self) -> dict | None:
        items = getattr(self.contacts, "items", []) or []
        for c in items:
            names = " ".join([c.get("name", "")] + list(c.get("aliases", []) or [])).lower()
            if any(w in names for w in ("emergency", "sos", "urgence", "طوارئ")):
                return c
        return items[0] if items else None

    def cancel(self) -> bool:
        with self._lock:
            if self.state is None:
                return False
            self.state = None
        print("[sos] cancelled by the person", flush=True)
        self.send_phone({"type": "call_cancel"})
        self.say(TEXT["cancelled"][self._L()], self._L())
        return True

    def ack(self) -> bool:
        st = self.state
        if not st or st["phase"] != "alert" or st["acked"]:
            return False
        st["acked"] = True
        print("[sos] the caretaker acknowledged the alert", flush=True)
        self.say(TEXT["acked"][self._L()], self._L())
        return True

    def resolve(self) -> None:
        """Caretaker: the situation is handled -> the banner goes away."""
        self.state = None

    def summary(self) -> dict | None:
        st = self.state
        if not st:
            return None
        out = {k: v for k, v in st.items()}
        out["ago_s"] = round(time.time() - st["at"])
        if st.get("gps"):
            out["map"] = f"https://maps.google.com/?q={st['gps'][0]:.6f},{st['gps'][1]:.6f}"
        return out


__all__ = ["SOS", "is_help", "FINE_RE"]
