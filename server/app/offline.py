"""3.10 - Offline mode: "Yanwa, offline mode" (or WOL_OFFLINE=1 in .env).

Everything stays on the laptop - for no internet (campus Wi-Fi down, a basement) or for privacy:
  - answers: Qwen3-VL 8B through Ollama on the RTX 4080 (slower: ~5-15 s), instead of the cloud models;
  - listening: Whisper on the laptop only (no Azure Lebanese recogniser);
  - voice: sentences already made are reused from disk; new ones use the phone's own built-in voice.
Without internet the same thing happens by itself (each cloud call fails and the next in the chain is used);
the switch just skips the waiting.
"""
from __future__ import annotations

import os
import re


class Offline:
    def __init__(self) -> None:
        self.on = os.getenv("WOL_OFFLINE", "0") == "1"

    def set(self, on: bool) -> None:
        self.on = on
        print(f"[offline] offline mode {'ON: everything on the laptop' if on else 'OFF: cloud models back'}", flush=True)


offline = Offline()

# 3.10.1: "change to offline mode" wasn't recognised in the test. Whisper writes it many ways ("off-line mode",
# "offline mood", "of line mode") and the Lebanese recogniser in Arabic letters ("أوف لاين"). Any of those, with or
# without a verb (switch / change / turn / go / put / use / activate / بدّل / حوّل), counts.
_OFF_WORD = r"(?:off[\s-]?line|of\s?line|أوف\s?لاين|اوف\s?لاين|أوفلاين|اوفلاين|hors[\s-]ligne|sin conexi[oó]n|офлайн)"
_ON_WORD = r"(?:on[\s-]?line|أون\s?لاين|اون\s?لاين|أونلاين|اونلاين|en ligne|en l[ií]nea|онлайн)"
_MODE = r"(?:\s*(?:mode|mood|mod|modus|مود|موود|режим))"
ON_RE = re.compile(rf"{_OFF_WORD}{_MODE}(?!\s*(?:off|أوف))|(?:mode|modo|режим)\s+{_OFF_WORD}|"
                   rf"(?:go|switch|change|turn|put|use|work|activate|enable|بدّل|بدل|حوّل|حول|شغّل|شغل)\b.{{0,15}}{_OFF_WORD}|"
                   rf"بلا (?:انترنت|إنترنت)|bala internet|^(?:yanwa,?\s*)?{_OFF_WORD}[.!]?$", re.I)
OFF_RE = re.compile(rf"{_OFF_WORD}{_MODE}\s*(?:off|أوف)|{_ON_WORD}{_MODE}|(?:mode|modo|режим)\s+{_ON_WORD}|"
                    rf"(?:go|switch|change|turn|put|back|activate|enable|بدّل|بدل|حوّل|حول|رجاع|رجّع)\b.{{0,15}}{_ON_WORD}|"
                    rf"رجاع (?:عَ|ع) الانترنت|rja3 3al internet|^(?:yanwa,?\s*)?{_ON_WORD}[.!]?$", re.I)
SAID = {
    True: {"en": "Offline mode: everything stays on the laptop. Answers are slower and I'll use the phone's voice.",
           "ar": "صرت offline: كل شي عَ اللابتوب. الأجوبة أبطأ وبحكي بصوت التلفون.",
           "fr": "Mode hors ligne : tout reste sur l'ordinateur. Réponses plus lentes, avec la voix du téléphone.",
           "es": "Modo sin conexión: todo se queda en el portátil. Respuestas más lentas, con la voz del teléfono.",
           "de": "Offline-Modus: alles bleibt auf dem Laptop. Antworten sind langsamer, mit der Handystimme.",
           "ru": "Офлайн-режим: всё остаётся на ноутбуке. Ответы медленнее, голос телефона."},
    False: {"en": "Back online: cloud models and my normal voice.", "ar": "رجعت online: رجع صوتي العادي.",
            "fr": "De retour en ligne : modèles cloud et ma voix normale.",
            "es": "De nuevo en línea: modelos en la nube y mi voz normal.",
            "de": "Wieder online: Cloud-Modelle und meine normale Stimme.",
            "ru": "Снова онлайн: облачные модели и мой обычный голос."},
}

__all__ = ["offline", "ON_RE", "OFF_RE", "SAID"]
