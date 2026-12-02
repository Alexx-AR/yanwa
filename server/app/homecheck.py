"""3.11 - Home checks that usually need a sighted person.

"Are the lights on?" / "Did I leave the light on?" / "الضو مضوّي؟" - MEASURED on the laptop, not guessed:
  - the brightness of the picture (HSV value channel: mean and 95th percentile);
  - bright, colourless blobs = light sources (a lamp, a ceiling light, a window): pixels with V > 245 and S < 40
    covering >= 0.3 % of the picture.
  The phone camera brightens dark rooms by itself (auto-exposure), so a dark room still gives a grainy picture
  with mean ~30-60: below 55 = "looks dark", above 95 = "looks lit", between = "dim". The flashlight being on makes
  this meaningless - then it says so. Daylight from a window counts as light; it says "looks", never "is".
"""
from __future__ import annotations

import re

import numpy as np

LIGHTS_Q = re.compile(
    r"(?:are|is) (?:the |my |any )?lights? (?:still )?(?:on|off)|did i (?:leave|turn) (?:the )?lights? (?:on|off)|"
    r"is it dark (?:here|in here)?|is the room (?:dark|lit)|lights? (?:still )?on\?|"
    r"la lumi[eè]re est (?:allum[ée]e|[ée]teinte)|est-ce que la lumi[eè]re|la luz est[aá] (?:encendida|prendida|apagada)|"
    r"ist das licht (?:an|aus)|свет (?:включ[её]н|горит)|"
    r"(?:ال)?ضو (?:مضوّي|مضوي|منوّر|شاعل|مولّع|مطفي|مطفّى)|في ضو|(?:el )?da?w (?:mdawwe|mdawi|msha3el|mtafe)|fi daw", re.I)

TEXT = {
    "lit": {"en": "The room looks lit: the lights are probably on.", "ar": "الغرفة مبيّنة منوّرة: الضو عالأغلب مضوّي.",
            "fr": "La pièce a l'air éclairée : la lumière est sûrement allumée.",
            "es": "La habitación parece iluminada: la luz probablemente está encendida.",
            "de": "Der Raum wirkt hell: das Licht ist wahrscheinlich an.", "ru": "Комната выглядит освещённой: свет, скорее всего, включён."},
    "dark": {"en": "It looks dark: the lights are probably off.", "ar": "مبيّنة عتمة: الضو عالأغلب مطفي.",
             "fr": "Il a l'air de faire sombre : la lumière est sûrement éteinte.",
             "es": "Parece oscuro: la luz probablemente está apagada.",
             "de": "Es wirkt dunkel: das Licht ist wahrscheinlich aus.", "ru": "Выглядит темно: свет, скорее всего, выключен."},
    "dim": {"en": "It looks dim: maybe only a small lamp, or light from another room.",
            "ar": "مبيّن الضو خفيف: يمكن بس لمبة زغيرة أو ضو من غرفة تانية.",
            "fr": "C'est plutôt sombre : peut-être juste une petite lampe, ou la lumière d'une autre pièce.",
            "es": "Hay poca luz: quizás solo una lámpara pequeña o luz de otra habitación.",
            "de": "Es ist eher dämmrig: vielleicht nur eine kleine Lampe.", "ru": "Полумрак: возможно, горит только небольшая лампа."},
    "source": {"en": " I can see a bright light {side}.", "ar": " شايف ضو قوي {side}.", "fr": " Je vois une lumière vive {side}.",
               "es": " Veo una luz brillante {side}.", "de": " Ich sehe ein helles Licht {side}.", "ru": " Вижу яркий свет {side}."},
    "torch": {"en": "The phone's flashlight is on, so I can't tell if the room lights are on. Say turn off the light, then ask again.",
              "ar": "ضو التلفون شاعل، فما فيني إعرف إذا ضو الغرفة مضوّي. قول طفّي الضو، وإسألني من جديد.",
              "fr": "La lampe du téléphone est allumée, je ne peux pas juger. Dis éteins la lampe, puis redemande.",
              "es": "La linterna del teléfono está encendida, no puedo saberlo. Di apaga la linterna y pregunta otra vez.",
              "de": "Die Handy-Taschenlampe ist an, so kann ich es nicht sagen. Sag Licht aus und frag nochmal.",
              "ru": "Включён фонарик телефона, не могу понять. Скажи «выключи свет» и спроси ещё раз."},
}
SIDE = {"left": {"en": "on the left", "ar": "عَ الشمال", "fr": "à gauche", "es": "a la izquierda", "de": "links", "ru": "слева"},
        "ahead": {"en": "ahead", "ar": "قدّامك", "fr": "devant", "es": "delante", "de": "vorne", "ru": "впереди"},
        "right": {"en": "on the right", "ar": "عَ اليمين", "fr": "à droite", "es": "a la derecha", "de": "rechts", "ru": "справа"},
        "above": {"en": "above you", "ar": "فوقك", "fr": "au-dessus", "es": "encima", "de": "über dir", "ru": "сверху"}}


def lights(frame_bgr: np.ndarray, lang: str, torch_on: bool = False) -> tuple[str, float, dict]:
    import cv2
    L = lang if lang in TEXT["lit"] else "en"
    if torch_on:
        return TEXT["torch"][L], 0.3, {}
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    v, s_ = hsv[..., 2].astype(np.float32), hsv[..., 1]
    mean, p95 = float(v.mean()), float(np.percentile(v, 95))
    src = (v > 245) & (s_ < 40)
    frac = float(src.mean())
    info = {"mean_v": round(mean, 1), "p95_v": round(p95, 1), "light_source_frac": round(frac, 4)}
    state = "dark" if mean < 55 and frac < 0.003 else "lit" if mean > 95 or (mean > 70 and frac >= 0.003) else "dim"
    text = TEXT[state][L]
    if frac >= 0.003:
        ys, xs = np.nonzero(src)
        cx, cy = xs.mean() / src.shape[1], ys.mean() / src.shape[0]
        side = "above" if cy < 0.2 else "left" if cx < 0.38 else "right" if cx > 0.62 else "ahead"
        text += TEXT["source"][L].format(side=SIDE[side][L])
    conf = 0.8 if state != "dim" else 0.6
    return text, conf, info


__all__ = ["LIGHTS_Q", "lights"]
