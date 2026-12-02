"""3.10 - Live AI mode: "Yanwa, live mode" -> it tells you what is NEW around you by itself, like a friend
walking next to you ("A door on your left, with a sign: Room 204."). "Live mode off" or "stop" ends it.

  - WHEN: the scene changed (difference hash of the picture: 9x8 grey thumbnail, one bit per "is the next pixel
    brighter?", Hamming distance >= 12 of 64 bits = a different view), at most every 8 s, and only in a quiet
    moment (nobody talking, Yanwa not answering, not guiding - the guide talks then).
  - WHAT: the vision model gets the live picture with "what is new? one short sentence, only what matters
    (people, doors, signs, steps, obstacles, text); don't repeat: <the last description>".
  - HONEST: an answer it is not sure about is not spoken (live mode should not chatter "I'm not sure").
  - COST: one low-detail picture per change, about $0.0003 - the daily credit limit still applies.
"""
from __future__ import annotations

import re
import threading
import time

import numpy as np

MIN_GAP_S = 8.0
CHANGE_BITS = 12
ASK = {
    "en": "LIVE MODE (said by itself, not a question): in ONE short sentence, what is new or important in front of me "
          "now - people, doors, signs and their text, steps, obstacles. Skip ordinary furniture. Don't repeat: \"{prev}\"",
    "ar": "LIVE MODE: بجملة وحدة قصيرة، شو الجديد أو المهم قدّامي هلّق - ناس، أبواب، لافتات وشو مكتوب عليها، درج، عوائق. "
          "ما تعيد: \"{prev}\"",
    "fr": "MODE LIVE : en UNE phrase courte, qu'y a-t-il de nouveau ou d'important devant moi - personnes, portes, "
          "panneaux et leur texte, marches, obstacles. Ne répète pas : \"{prev}\"",
    "es": "MODO EN VIVO: en UNA frase corta, ¿qué hay de nuevo o importante delante de mí? personas, puertas, carteles y "
          "su texto, escalones, obstáculos. No repitas: \"{prev}\"",
    "de": "LIVE-MODUS: in EINEM kurzen Satz, was ist neu oder wichtig vor mir - Personen, Türen, Schilder und ihr Text, "
          "Stufen, Hindernisse. Wiederhole nicht: \"{prev}\"",
    "ru": "ЖИВОЙ РЕЖИМ: одним коротким предложением, что нового или важного передо мной - люди, двери, вывески и их "
          "текст, ступени, препятствия. Не повторяй: \"{prev}\"",
}
ON_RE = re.compile(r"live (?:ai )?mode(?! off)|describe (?:as i walk|everything|continuously|while i walk)|"
                   r"keep describing|tell me what(?:'s| is) around as i walk|mode live|mode en direct|modo en vivo|"
                   r"live-modus|живой режим|وصفلي (?:كل شي|وانا ماشي)|ضل (?:وصف|إحكيلي)|wasfele kel shi|dal e7kile", re.I)
OFF_RE = re.compile(r"live (?:ai )?mode off|stop describing|no more describing|arr[eê]te (?:de )?d[ée]crire|"
                    r"deja de describir|bas wasef|خلص وصف|وقّف الوصف", re.I)
SAID = {
    True: {"en": "Live mode on. I'll tell you what's new around you. Say live mode off to stop.",
           "ar": "شغّلت الـ live mode. رح خبّرك شو الجديد حواليك. قول live mode off لوقّف.",
           "fr": "Mode live activé. Je te dirai ce qui change autour de toi. Dis mode live arrêt pour arrêter.",
           "es": "Modo en vivo activado. Te diré lo nuevo a tu alrededor. Di modo en vivo apagado para parar.",
           "de": "Live-Modus an. Ich sage dir, was neu ist. Sag Live-Modus aus zum Beenden.",
           "ru": "Живой режим включён. Скажу, что нового вокруг. Скажи «живой режим выключить», чтобы остановить."},
    False: {"en": "Live mode off.", "ar": "طفّيت الـ live mode.", "fr": "Mode live désactivé.",
            "es": "Modo en vivo apagado.", "de": "Live-Modus aus.", "ru": "Живой режим выключен."},
}


def dhash(img_bgr: np.ndarray) -> int:
    import cv2
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


class LiveMode:
    def __init__(self, reader, enqueue, quiet, lang) -> None:
        self.reader, self.enqueue, self.quiet, self.lang = reader, enqueue, quiet, lang
        self.on = False
        self.last_hash: int | None = None
        self.last_at = 0.0
        self.prev = ""
        self.busy = False
        threading.Thread(target=self._loop, daemon=True).start()

    def set(self, on: bool) -> None:
        self.on, self.last_hash, self.prev = on, None, ""
        self.last_at = time.time()          # first description a few seconds after switching on
        print(f"[live mode] {'on' if on else 'off'}", flush=True)

    def _loop(self) -> None:
        while True:
            time.sleep(1.0)
            if not self.on or self.busy or time.time() - self.last_at < MIN_GAP_S or not self.quiet():
                continue
            live = self.reader.latest_frame()
            if live is None:
                continue
            h = dhash(live[0])
            if self.last_hash is not None and bin(h ^ self.last_hash).count("1") < CHANGE_BITS:
                continue
            self.last_hash, self.last_at, self.busy = h, time.time(), True
            L = self.lang() if self.lang() in ASK else "en"
            try:
                out = self.enqueue(ASK[L].format(prev=self.prev[:160] or "-"), L, "live mode", wait=True)
                if out and out.get("answer") and not out.get("not_sure"):
                    self.prev = out["answer"]
            except Exception as e:
                print(f"[live mode] failed: {e}", flush=True)
            finally:
                self.busy = False
                self.last_at = time.time()


__all__ = ["LiveMode", "ON_RE", "OFF_RE", "SAID", "dhash"]
