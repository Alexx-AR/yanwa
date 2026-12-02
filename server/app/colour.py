"""3.9 - Colour identifier, on the laptop, with image processing only (no cloud, ~50 ms):
"Yanwa, what colour is this?" -> "It looks dark blue, with some white."

  1. WHICH pixels: the thing you point the phone at. MobileSAM is prompted with a box in the centre of the
     picture and returns the exact outline of the object there (so the wall behind a shirt doesn't count).
     Without SAM: the central 30 % of the picture.
  2. WHICH colours: k-means (k = 3) in the CIE-LAB colour space (distances there match how different colours
     LOOK to people, unlike RGB). The biggest cluster is the main colour; a second one >= 25 % is "with some …".
  3. WHICH name: the cluster's HSV values -> hue sector (red, orange, yellow, green, cyan, blue, purple, pink),
     saturation (low = white / grey / black), value (light / dark); orange or red that is dark = brown,
     dark blue = navy.
  4. HONESTY: a dark picture changes colours -> "I'm not sure, it's too dark"; it always says "looks".
"""
from __future__ import annotations

import numpy as np

NAMES = {
    "red": {"en": "red", "ar": "أحمر", "fr": "rouge", "es": "rojo", "de": "rot", "ru": "красный"},
    "orange": {"en": "orange", "ar": "ليموني", "fr": "orange", "es": "naranja", "de": "orange", "ru": "оранжевый"},
    "yellow": {"en": "yellow", "ar": "أصفر", "fr": "jaune", "es": "amarillo", "de": "gelb", "ru": "жёлтый"},
    "green": {"en": "green", "ar": "أخضر", "fr": "vert", "es": "verde", "de": "grün", "ru": "зелёный"},
    "cyan": {"en": "turquoise", "ar": "فيروزي", "fr": "turquoise", "es": "turquesa", "de": "türkis", "ru": "бирюзовый"},
    "blue": {"en": "blue", "ar": "أزرق", "fr": "bleu", "es": "azul", "de": "blau", "ru": "синий"},
    "navy": {"en": "navy blue", "ar": "كحلي", "fr": "bleu marine", "es": "azul marino", "de": "marineblau", "ru": "тёмно-синий"},
    "purple": {"en": "purple", "ar": "بنفسجي", "fr": "violet", "es": "morado", "de": "lila", "ru": "фиолетовый"},
    "pink": {"en": "pink", "ar": "زهر", "fr": "rose", "es": "rosa", "de": "rosa", "ru": "розовый"},
    "brown": {"en": "brown", "ar": "بنّي", "fr": "marron", "es": "marrón", "de": "braun", "ru": "коричневый"},
    "beige": {"en": "beige", "ar": "بيج", "fr": "beige", "es": "beige", "de": "beige", "ru": "бежевый"},
    "white": {"en": "white", "ar": "أبيض", "fr": "blanc", "es": "blanco", "de": "weiß", "ru": "белый"},
    "grey": {"en": "grey", "ar": "رمادي", "fr": "gris", "es": "gris", "de": "grau", "ru": "серый"},
    "black": {"en": "black", "ar": "أسود", "fr": "noir", "es": "negro", "de": "schwarz", "ru": "чёрный"},
}
LIGHT = {"en": "light {c}", "ar": "{c} فاتح", "fr": "{c} clair", "es": "{c} claro", "de": "hell{c}", "ru": "светло-{c}"}
DARK = {"en": "dark {c}", "ar": "{c} غامق", "fr": "{c} foncé", "es": "{c} oscuro", "de": "dunkel{c}", "ru": "тёмно-{c}"}
SAY = {"en": "It looks {a}.", "ar": "مبيّن {a}.", "fr": "Ça a l'air {a}.", "es": "Parece {a}.", "de": "Es sieht {a} aus.",
       "ru": "Похоже, {a}."}
WITH = {"en": "{a}, with some {b}", "ar": "{a}، مع شوية {b}", "fr": "{a}, avec un peu de {b}", "es": "{a}, con algo de {b}",
        "de": "{a}, mit etwas {b}", "ru": "{a}, с примесью: {b}"}
TOO_DARK = {"en": "I'm not sure, it's too dark to tell colours. Try the flashlight: say turn on the light.",
            "ar": "مش متأكد، العتمة كتير لإعرف الألوان. جرّب الضو: قول ضوّي الضو.",
            "fr": "Je ne suis pas sûr, il fait trop sombre pour les couleurs. Essaie la lampe : dis allume la lumière.",
            "es": "No estoy seguro, está demasiado oscuro para los colores. Prueba la linterna: di enciende la luz.",
            "de": "Ich bin nicht sicher, es ist zu dunkel für Farben. Sag: Licht an.",
            "ru": "Не уверен, слишком темно для цветов. Скажи: включи свет."}


def name_hsv(h: float, s: float, v: float) -> tuple[str, str]:
    """OpenCV HSV (h 0-180, s/v 0-255) -> (colour key, shade: '' | 'light' | 'dark')."""
    if v < 45:
        return "black", ""
    if s < 35 or (s < 55 and v > 200):
        if v > 200:
            return "white", ""
        return "grey", "light" if v > 150 else "dark" if v < 85 else ""
    hue = h * 2   # degrees
    if hue < 12 or hue >= 340:
        key = "red"
    elif hue < 40:
        key = "orange"
    elif hue < 68:
        key = "yellow"
    elif hue < 165:
        key = "green"
    elif hue < 195:
        key = "cyan"
    elif hue < 255:
        key = "blue"
    elif hue < 290:
        key = "purple"
    else:
        key = "pink"
    if key in ("orange", "red", "yellow") and v < 150 and s > 60:
        return "brown", ""
    if key in ("orange", "yellow") and s < 90 and v > 150:
        return "beige", ""
    if key == "blue" and v < 110:
        return "navy", ""
    shade = "light" if (v > 200 and s < 120) else "dark" if v < 100 else ""
    return key, shade


def _word(key: str, shade: str, L: str) -> str:
    c = NAMES[key].get(L, NAMES[key]["en"])
    if not shade:
        return c
    tpl = (LIGHT if shade == "light" else DARK).get(L, LIGHT["en"] if shade == "light" else DARK["en"])
    if L == "de":
        return tpl.format(c=c)
    return tpl.format(c=c)


def colours(frame_bgr: np.ndarray, mask: np.ndarray | None = None) -> list[tuple[str, str, float]]:
    """-> [(key, shade, share)] biggest first."""
    import cv2
    h, w = frame_bgr.shape[:2]
    if mask is not None and mask.shape[:2] == (h, w) and mask.sum() > 200:
        px = frame_bgr[mask.astype(bool)]
    else:
        px = frame_bgr[int(h * 0.35):int(h * 0.65), int(w * 0.35):int(w * 0.65)].reshape(-1, 3)
    if len(px) > 6000:
        px = px[np.random.default_rng(0).choice(len(px), 6000, replace=False)]
    lab = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    k = 3 if len(lab) >= 30 else 1
    _, labels, centres = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                    3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    out: dict[tuple[str, str], float] = {}
    for i in range(k):
        share = float((labels == i).mean())
        bgr = cv2.cvtColor(centres[i].reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_LAB2BGR)
        hh, ss, vv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0, 0]
        key = name_hsv(float(hh), float(ss), float(vv))
        out[key] = out.get(key, 0.0) + share
    return sorted(((k_[0], k_[1], s) for k_, s in out.items()), key=lambda x: -x[2])


def describe(frame_bgr: np.ndarray, lang: str, mask: np.ndarray | None = None) -> tuple[str, float]:
    """-> (sentence, confidence)."""
    import cv2
    L = lang if lang in SAY else "en"
    v = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[..., 2]
    if float(np.percentile(v, 90)) < 60:      # nothing in the whole picture is bright: it's the room that's dark
        return TOO_DARK[L], 0.3
    cs = colours(frame_bgr, mask)
    a = _word(cs[0][0], cs[0][1], L)
    if len(cs) > 1 and cs[1][2] >= 0.25 and cs[1][0] != cs[0][0]:
        a = WITH[L].format(a=a, b=_word(cs[1][0], cs[1][1], L))
    conf = 0.75 if cs[0][2] >= 0.5 else 0.6
    return SAY[L].format(a=a), conf


__all__ = ["describe", "colours", "name_hsv"]
