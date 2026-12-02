"""Part 3.1 - questions answered on the laptop, instantly, without the vision model.

The time and date come from the laptop's clock (a camera can't know the time, and the model once
"answered" by describing a clock it imagined). The flashlight is a phone command. These answers
are exact, so they skip the AI completely (~0 ms instead of ~2 s).
"""
from __future__ import annotations

import os
import re
from datetime import datetime

# ---------------------------------------------------------------- what the person asked
TIME = re.compile(
    r"what(?:'s| is)? (?:the )?time|time is it|tell me the time|"
    r"quelle heure|l'heure|qu[eé] hora|"
    r"(?:قد|أد|اد|ق|أ)(?:يش|ديش|يه|ديه) ?(?:ال)?ساعة|كم (?:ال)?ساعة|(?:ال)?ساعة (?:كم|قديش|أديش|اديش|هلق|هلأ)|شو (?:ال)?ساعة|"
    r"\b2?adde?(?:sh|ch)? (?:el |l )?se3a|\bse3a (?:kam|adde)|"
    r"wie sp[äa]t|wie viel uhr|который час|сколько времени", re.I)
DATE = re.compile(
    r"what(?:'s| is)? (?:the )?date|what day is (?:it|today)|which day|"
    r"quel jour|quelle date|on est le combien|qu[eé] d[ií]a|qu[eé] fecha|"
    r"شو (?:ال)?(?:يوم|تاريخ)|أي يوم|اي يوم|(?:قديش|أديش|اديش) بالشهر|\bshu (?:el )?yom|"
    r"welcher tag|welches datum|какой сегодня день|какое сегодня число", re.I)
LIGHT_ON = re.compile(
    r"(?:turn|switch|put) on (?:the |your )?(?:flash ?light|torch|light|flash)|(?:flash ?light|torch|light) on\b|"
    r"allume (?:la |le |ta )?(?:lampe|lumi[eè]re|flash|torche)|enciende (?:la |el )?(?:linterna|luz|flash)|"
    r"ضو[ّ]?ي\b|(?:شعّ?ل|ولّ?ع|افتح|فتاح) (?:ال)?ضو|"
    r"(?:mach|schalt)\w* (?:das |die )?(?:licht|taschenlampe) an|licht an\b|включи (?:фонарик|свет)", re.I)
LIGHT_OFF = re.compile(
    r"(?:turn|switch|put) off (?:the |your )?(?:flash ?light|torch|light|flash)|(?:flash ?light|torch|light) off\b|"
    r"[ée]teins (?:la |le |ta )?(?:lampe|lumi[eè]re|flash|torche)|apaga (?:la |el )?(?:linterna|luz|flash)|"
    r"(?:طفّ?ي|سكّ?ر) (?:ال)?ضو|"
    r"(?:mach|schalt)\w* (?:das |die )?(?:licht|taschenlampe) aus|licht aus\b|выключи (?:фонарик|свет)", re.I)

# ---------------------------------------------------------------- how to say it
AR_HOURS = ["تناعش", "وحدة", "تنتين", "تلاتة", "أربعة", "خمسة", "ستة", "سبعة", "تمانية", "تسعة", "عشرة", "حدعش", "تناعش"]
AR_MINUTES = {0: "", 5: "وخمسة", 10: "وعشرة", 15: "وربع", 20: "وتلت", 25: "ونص إلا خمسة", 30: "ونص",
              35: "ونص وخمسة", 40: "إلا تلت", 45: "إلا ربع", 50: "إلا عشرة", 55: "إلا خمسة"}
DAYS = {"en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "ar": ["التنين", "التلاتا", "الأربعا", "الخميس", "الجمعة", "السبت", "الأحد"],
        "fr": ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"],
        "es": ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]}
MONTHS = {"en": ["January", "February", "March", "April", "May", "June", "July", "August", "September",
                 "October", "November", "December"],
          "ar": ["كانون التاني", "شباط", "آذار", "نيسان", "أيار", "حزيران", "تموز", "آب", "أيلول",
                 "تشرين الأول", "تشرين التاني", "كانون الأول"],
          "fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
                 "octobre", "novembre", "décembre"],
          "es": ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
                 "octubre", "noviembre", "diciembre"]}
LIGHT = {
    "on": {"en": "Light on.", "ar": "ضوّيتلك الضو.", "fr": "J'allume la lampe.", "es": "Enciendo la linterna."},
    "off": {"en": "Light off.", "ar": "طفّيت الضو.", "fr": "J'éteins la lampe.", "es": "Apago la linterna."},
    "none": {"en": "This phone doesn't let me control its light from the browser.",
             "ar": "هيدا التلفون ما بيخلّيني ضوّي الضو من المتصفح.",
             "fr": "Ce téléphone ne me laisse pas contrôler sa lampe depuis le navigateur.",
             "es": "Este teléfono no me deja controlar su linterna desde el navegador."},
}


def _now() -> datetime:
    tz = os.getenv("WOL_TIMEZONE", "").strip()
    if tz:
        try:
            from zoneinfo import ZoneInfo
            return datetime.now(ZoneInfo(tz))
        except Exception:
            pass
    return datetime.now().astimezone()  # the laptop's own time zone


def say_time(lang: str, now: datetime | None = None) -> str:
    n = now or _now()
    h, m = n.hour, n.minute
    if lang == "ar":
        if m % 5 == 0:
            hour = AR_HOURS[(h + (1 if m >= 40 else 0)) % 12 or 12]
            return f"الساعة هلّق {hour} {AR_MINUTES[m]}".strip() + "."
        return f"الساعة هلّق {AR_HOURS[h % 12 or 12]} و{m} {'دقايق' if m <= 10 else 'دقيقة'}."
    if lang == "de":
        return f"Es ist {h}:{m:02d} Uhr." if m else f"Es ist {h} Uhr."
    if lang == "ru":
        return f"Сейчас {h}:{m:02d}."
    if lang == "fr":
        return f"Il est {h} h {m:02d}." if m else f"Il est {h} heures."
    if lang == "es":
        h12 = h % 12 or 12
        part = "de la mañana" if h < 12 else ("de la tarde" if h < 20 else "de la noche")
        return f"{'Es la' if h12 == 1 else 'Son las'} {h12} y {m} {part}." if m else f"{'Es la' if h12 == 1 else 'Son las'} {h12} {part}."
    return n.strftime("It's %-I:%M %p.") if os.name != "nt" else n.strftime("It's %I:%M %p.").replace("It's 0", "It's ")


def say_date(lang: str, now: datetime | None = None) -> str:
    n = now or _now()
    day, month = DAYS[lang if lang in DAYS else "en"][n.weekday()], MONTHS[lang if lang in MONTHS else "en"][n.month - 1]
    return {"en": f"Today is {day}, {month} {n.day}.",
            "ar": f"اليوم {day} {n.day} {month}.",
            "fr": f"Nous sommes le {day} {n.day} {month}.",
            "es": f"Hoy es {day}, {n.day} de {month}.",
            "de": f"Heute ist {day}, der {n.day}. {month}.",
            "ru": f"Сегодня {day}, {n.day} {month}."}.get(lang, f"Today is {day}, {month} {n.day}.")


LEARN_VOICE_RE = re.compile(r"learn my voice|remember my voice|voice lock|apprends? ma voix|aprende mi voz|"
                            r"lerne meine stimme|запомни мой голос|"
                            r"تعل[ّ]?م صوتي|احفظ صوتي|اتعل[ّ]?م صوتي|t3allam sawte|t3alam sote", re.I)
FORGET_VOICE_RE = re.compile(r"forget my voice|delete my voice|oublie ma voix|olvida mi voz|انسى صوتي|امحي صوتي|"
                             r"vergiss meine stimme|забудь мой голос|"
                             r"insa sawte|insa sote", re.I)


# 3.7: always-on obstacle warnings, on/off by voice
WARN_OFF = re.compile(r"(?:warnings?|alerts?)\W+off|(?:turn|switch)\W+off\W+(?:the\W+)?(?:obstacle\W+)?(?:warnings?|alerts?)|"
                      r"stop\W+(?:the\W+)?warnings|alertes?\W+d[ée]sactiv|d[ée]sactive\W+les\W+alertes|"
                      r"avisos\W+desactivad|desactiva\W+los\W+avisos|طفّ?ي\W+(?:ال)?تنبيهات|بلا\W+تنبيهات|"
                      r"warnungen\W+aus|предупреждения\W+выключ|выключи\W+предупреждения", re.I)
WARN_ON = re.compile(r"(?:warnings?|alerts?)\W+on\b|(?:turn|switch)\W+on\W+(?:the\W+)?(?:obstacle\W+)?(?:warnings?|alerts?)|"
                     r"alertes?\W+activ|active\W+les\W+alertes|avisos\W+activad|activa\W+los\W+avisos|"
                     r"شغّ?ل\W+(?:ال)?تنبيهات|warnungen\W+an\b|предупреждения\W+включ|включи\W+предупреждения", re.I)


# 3.9 privacy: forget the last N minutes (frames, their files, vectors, questions, the live map)
FORGET_RECENT = re.compile(
    r"(?:forget|delete|erase)\s+(?:the\s+|what you saw in the\s+|everything from the\s+)?last\s+"
    r"(\d+|one|two|three|five|ten|fifteen|twenty|thirty)?\s*(minute|minutes|hour)|"
    r"oublie\s+les\s+(\d+|cinq|dix)\s+derni[eè]res\s+minutes|"
    r"olvida\s+los\s+[uú]ltimos\s+(\d+|cinco|diez)\s+minutos|"
    r"(?:إنسى|انسى|امحي|إمحي)\s+(?:آخر|اخر)\s+(\d+|خمس|عشر)\s*(?:دقايق|دقائق|دقيقة)|"
    r"(?:ensa|insa|emhi|im7i)\s+(?:akher|a5er|ekher)\s+(\d+|5ams|khams|3ashr)\s*(?:d2ay2|da2aye2|minutes?)", re.I)
_NUM = {"one": 1, "two": 2, "three": 3, "five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30,
        "cinq": 5, "dix": 10, "cinco": 5, "diez": 10, "خمس": 5, "عشر": 10, "5ams": 5, "khams": 5, "3ashr": 10}


def forget_minutes(question: str) -> float | None:
    m = FORGET_RECENT.search(question)
    if not m:
        return None
    vals = [g for g in m.groups() if g]
    n = next((float(v) if v.isdigit() else float(_NUM.get(v.lower(), 0)) for v in vals
              if v.isdigit() or v.lower() in _NUM), None)
    if n is None:
        n = 1.0 if re.search(r"\b(minute|hour)\b", m.group(0), re.I) else 5.0
    if "hour" in m.group(0).lower():
        n *= 60
    return max(1.0, min(n or 5.0, 240.0))


REVEAL_RE = re.compile(r"reveal (?:your|the) (?:name|secret)|tell (?:them|us|everyone) (?:your|the) secret|"
                       r"اكشف (?:إسمك|اسمك|السر)|ekshef esmak|r[ée]v[eè]le ton (?:nom|secret)|revela tu (?:nombre|secreto)", re.I)


# 3.9 colour: answered on the laptop with image processing (no cloud): "what colour is this?"
COLOUR_Q = re.compile(r"what colou?r|which colou?r|quelle couleur|de quel couleur|qu[eé] color|welche farbe|"
                      r"какого цвета|شو لون|أي لون|ايش لون|chou lon|shu lon|sho lon|chou loun", re.I)


def local_intent(question: str) -> str | None:
    """-> "time" | "date" | "light_on" | "light_off" | "learn_voice" | "forget_voice" | None"""
    q = question.strip()
    if REVEAL_RE.search(q):                                               # 3.12 the end-of-presentation reveal
        return "reveal_name"
    from .homecheck import LIGHTS_Q                                       # 3.11 "are the lights on?" (before the
    if LIGHTS_Q.search(q):                                                # flashlight commands: "light on" is in it)
        return "lights_check"
    from .liveai import ON_RE as LIVE_ON, OFF_RE as LIVE_OFF                # 3.10 live AI mode
    if LIVE_OFF.search(q):
        return "live_off"
    if LIVE_ON.search(q) and len(q.split()) <= 9:
        return "live_on"
    from .offline import ON_RE as OFFLINE_ON, OFF_RE as OFFLINE_OFF       # 3.10 offline mode
    if len(q.split()) <= 6 and OFFLINE_OFF.search(q):
        return "offline_off"
    if len(q.split()) <= 6 and OFFLINE_ON.search(q):
        return "offline_on"
    if forget_minutes(q) is not None:
        return "forget_recent"
    if COLOUR_Q.search(q) and not re.search(r"\b(was|were|earlier|before|ago|kenet|kén|كان|كانت)\b", q, re.I):
        return "colour"
    from .banter import OFF_RE as BANTER_OFF, ON_RE as BANTER_ON     # 3.9 football jokes off / on
    if BANTER_OFF.search(q):
        return "banter_off"
    if BANTER_ON.search(q):
        return "banter_on"
    if WARN_OFF.search(q):
        return "warnings_off"
    if WARN_ON.search(q):
        return "warnings_on"
    if FORGET_VOICE_RE.search(q):
        return "forget_voice"
    if LEARN_VOICE_RE.search(q):
        return "learn_voice"
    if LIGHT_OFF.search(q):
        return "light_off"
    if LIGHT_ON.search(q):
        return "light_on"
    if TIME.search(q):
        return "time"
    if DATE.search(q):
        return "date"
    return None


# ---------------------------------------------------------------- 3.2: "where is / take me to ..."
GUIDE = re.compile(
    r"\b(where\b|guide me|take me|lead me|bring me|help me (?:find|get|go)|go back to|get (?:back )?to|"
    r"find (?:the|my)|how (?:do|can) i (?:get|go)|"
    r"o[uù] (?:est|sont|se trouve)|guide-moi|emm[eè]ne-moi|ram[eè]ne-moi|aide-moi [àa] trouver|"
    r"d[oó]nde (?:est[aá]|hay|dej[eé])|ll[eé]vame|gu[ií]ame|ay[uú]dame a (?:encontrar|ir)|"
    r"wo (?:ist|sind|habe ich)|bring mich|f[üu]hr(?:e)? mich|zur[üu]ck zu|"
    r"где|отведи меня|проведи меня|веди меня|верни меня|как (?:дойти|вернуться|пройти))|"
    r"وين|فين|ودّ?يني|خدني|خِدني|رجّ?عني|دلّ?ني|دليني|كيف بوصل|ساعدني لاقي|لاقيلي|"
    # 3.6.2: "قولي كيف ارجع على اللابتوب", "إرجاع اللابتوب", "وصّلني", "كيف روح"
    r"[اإأ]?رجع|إرجاع|ارجاع|وصّ?لني|كيف (?:روح|بروح|إمشي|امشي|اوصل|أوصل|بلاقي)|"
    r"\b(?:wen|wein|weyn|wadine|waddini|5edne|khedne|rja3ne|dalline|erja3|rje3|wasselne|waslne|kif (?:rou7|ro7|ruh)|"
    r"kiff?y? ro[uy]?7?)\b", re.I)

# 3.6.2: while guiding, "what's next?" repeats the current instruction instead of asking the AI
GUIDE_NEXT = re.compile(
    r"^\W*(?:ok(?:ay)?\W+|yes\W+|done\W+|i did\W+|i turned\W+\w*\W*)*"
    r"(?:what(?:'s| is)? next|what now|then what|and now|now what|what do i do(?: now)?|where now|"
    r"et maintenant|je fais quoi|et apr[eè]s|y ahora|qu[eé] hago|"
    r"شو (?:بعمل|أعمل|اعمل|بعد)(?: هلّ?ق)?|وبعدين|هلّ?ق شو|و هلّ?ق|"
    r"chou ba3mel|shou ba3mel|w ba3den|wba3den|halla2 chou|"
    r"und jetzt|was jetzt|was nun|wie weiter|и что дальше|что дальше|а теперь)\W*$", re.I)


# 3.8: the person tells Yanwa they are through the door (a blind person feels the door frame - more reliable
# than the camera seeing it from 30 cm)
DOOR_DONE = re.compile(
    r"(?:i'?m|i am|we'?re) (?:through|past|out|in)(?: the door)?\b|(?:went|walked|got|i'?m) through the door|"
    r"passed the door|(?:i'?m|i am) at the door|"
    r"j'ai pass[ée] la porte|je suis (?:pass[ée]|pass[ée]e|à la porte|sorti|rentr[ée])|"
    r"pas[ée] la puerta|estoy en la puerta|"
    r"مر[ّ]?قت|م[ر]?قت (?:من )?(?:الباب|عالباب)|طلعت من الباب|فتت|صرت (?:برّ?ا|جوّ?ا|عالباب|عند الباب)|أنا عالباب|"
    r"mara2t|mare2t|mra2t|fetet|tle3t|sert (?:barra|jouwa|3al ?beb)|ana 3al ?beb|"
    r"bin durch|durch die t[üu]r|я прош[её]л|прош[её]л дверь", re.I)


def door_done(question: str) -> bool:
    return bool(DOOR_DONE.search(question.strip())) and len(question.split()) <= 9


def guide_next(question: str) -> bool:
    return bool(GUIDE_NEXT.search(question.strip()))

# words for common objects in the 4 languages -> the detector's English word
OBJECT_WORDS = {
    "laptop": ["laptop", "computer", "لابتوب", "لابتوبي", "اللابتوب", "كمبيوتر", "الكمبيوتر", "ordinateur", "portable", "ordenador", "portátil", "computadora"],
    "potted plant": ["plant", "plants", "زرعة", "الزرعة", "نبتة", "النبتة", "زريعة", "plante", "planta"],
    "door": ["door", "باب", "الباب", "porte", "puerta"],
    "television": ["tv", "television", "telly", "تلفزيون", "التلفزيون", "تلفاز", "télé", "télévision", "tele", "televisión", "tv"],
    "chair": ["chair", "كرسي", "الكرسي", "chaise", "silla"],
    "desk": ["desk", "مكتب", "المكتب", "مكتبي", "bureau", "escritorio"],
    "table": ["table", "طاولة", "الطاولة", "mesa"],
    "wallet": ["wallet", "purse", "محفظة", "المحفظة", "محفظتي", "جزدان", "الجزدان", "جزداني", "portefeuille", "cartera", "billetera"],
    "glasses": ["glasses", "نضارات", "النضارات", "نظارة", "النظارة", "lunettes", "gafas"],
    "headphones": ["headphones", "earphones", "سماعات", "السماعات", "écouteurs", "casque", "auriculares"],
    "keys": ["keys", "key", "مفاتيح", "المفاتيح", "مفتاح", "clés", "clefs", "llaves"],
    "cell phone": ["phone", "mobile", "تلفون", "التلفون", "موبايل", "téléphone", "teléfono", "móvil"],
    "bottle": ["bottle", "قنينة", "القنينة", "bouteille", "botella"],
    "couch": ["sofa", "couch", "كنباية", "الكنباية", "كنبة", "canapé", "sofá"],
    "window": ["window", "شباك", "الشباك", "fenêtre", "ventana"],
    "bag": ["bag", "backpack", "شنطة", "الشنطة", "sac", "bolso", "mochila"],
    "cup": ["cup", "mug", "كباية", "فنجان", "tasse", "taza"],
    "stairs": ["stairs", "staircase", "درج", "الدرج", "escalier", "escaleras"],
    "bed": ["bed", "تخت", "التخت", "lit", "cama"],
    "refrigerator": ["fridge", "refrigerator", "براد", "البراد", "frigo", "nevera"],
    "sink": ["sink", "مغسلة", "المغسلة", "évier", "lavabo", "fregadero"],
}


def guide_request(question: str) -> bool:
    return bool(GUIDE.search(question))


def spoken_name(question: str, word: str) -> str:
    """How the person called it ("اللابتوب", "la télé"), to say it back the same way."""
    q = question.lower()
    for n in sorted(OBJECT_WORDS.get(word, []), key=len, reverse=True):
        if n.lower() in q:
            return n
    return word


def guide_target(question: str, known_labels: list[str]) -> str | None:
    """The object asked about, as a detector word: from the word list, then from labels the live map knows."""
    q = f" {question.lower()} "
    for word, names in OBJECT_WORDS.items():
        if any(re.search(rf"(?<![\wء-ي]){re.escape(n.lower())}(?![\wء-ي])", q) for n in names):
            return word
    for label in sorted(known_labels, key=len, reverse=True):
        if re.search(rf"\b{re.escape(label.lower())}s?\b", q):
            return label
    return None


GUIDE_START = {
    "see": {"en": "The {x} is in front of you, {side}. Follow my directions.",
            "ar": "{x} قدّامك، {side}. لحّق اللي بقلّك ياه.",
            "fr": "{x} est devant toi, {side}. Suis mes indications.",
            "es": "{x} está delante de ti, {side}. Sigue mis indicaciones."},
    # 3.6: going back = the doors you walked through, newest first, each found with the camera
    "doors": {"en": "I saw the {x} {ago}. You went through {n} since, so I'll take you back door by door. "
                    "Say stop whenever you want.",
              "ar": "شفت {x} {ago}. مرقت من {n} من وقتها، فرح رجّعك باب باب. قول stop إيمتى ما بدّك.",
              "fr": "J'ai vu {x} {ago}. Tu as passé {n} depuis, je te ramène porte par porte. Dis stop quand tu veux.",
              "es": "Vi {x} {ago}. Pasaste {n} desde entonces, te llevo de puerta en puerta. Di para cuando quieras."},
    "gps": {"en": "I saw the {x} {ago}, about {m} metres from here. I'll use GPS to get close, then the camera.",
            "ar": "شفت {x} {ago}، شي {m} متر من هون. رح قرّبك بالـ GPS، وبعدين بالكاميرا.",
            "fr": "J'ai vu {x} {ago}, à environ {m} mètres. Je t'approche avec le GPS, puis la caméra.",
            "es": "Vi {x} {ago}, a unos {m} metros. Te acerco con el GPS y luego con la cámara."},
    "turn": {"en": "I saw the {x} {ago}. I'll find it with the camera, step by step. Say stop whenever you want.",
             "ar": "شفت {x} {ago}. رح لاقيه بالكاميرا خطوة خطوة. قول stop إيمتى ما بدّك.",
             "fr": "J'ai vu {x} {ago}. Je vais le retrouver avec la caméra, pas à pas. Dis stop quand tu veux.",
             "es": "Vi {x} {ago}. Lo buscaré con la cámara, paso a paso. Di para cuando quieras."},
}
DOORS = {"en": ("one door", "{n} doors"), "ar": ("باب واحد", "{n} بواب"), "fr": ("une porte", "{n} portes"),
         "es": ("una puerta", "{n} puertas")}
SIDE = {"left": {"en": "slightly to your left", "ar": "شوي عَ شمالك", "fr": "un peu à ta gauche", "es": "un poco a tu izquierda"},
        "right": {"en": "slightly to your right", "ar": "شوي عَ يمينك", "fr": "un peu à ta droite", "es": "un poco a tu derecha"},
        "ahead": {"en": "straight ahead", "ar": "دغري", "fr": "tout droit", "es": "justo delante"}}
TURN_WORDS = {
    "ahead": {"en": "straight ahead", "ar": "قدّامك", "fr": "tout droit", "es": "delante de ti"},
    "slight_left": {"en": "a little to your left", "ar": "شوي عَ شمالك", "fr": "un peu à ta gauche", "es": "un poco a tu izquierda"},
    "slight_right": {"en": "a little to your right", "ar": "شوي عَ يمينك", "fr": "un peu à ta droite", "es": "un poco a tu derecha"},
    "left": {"en": "to your left", "ar": "عَ شمالك", "fr": "à ta gauche", "es": "a tu izquierda"},
    "right": {"en": "to your right", "ar": "عَ يمينك", "fr": "à ta droite", "es": "a tu derecha"},
    "behind": {"en": "behind you", "ar": "وراك", "fr": "derrière toi", "es": "detrás de ti"},
}


def ago_words(seconds: float, lang: str) -> str:
    s = int(seconds)
    if lang == "ar":
        return f"من {s} ثانية" if s < 60 else f"من {s // 60} دقايق" if s >= 180 else f"من {s // 60} دقيقة"
    if lang == "fr":
        return f"il y a {s} secondes" if s < 60 else f"il y a {s // 60} min"
    if lang == "es":
        return f"hace {s} segundos" if s < 60 else f"hace {s // 60} min"
    if lang == "de":
        return f"vor {s} Sekunden" if s < 60 else f"vor {s // 60} Minuten"
    if lang == "ru":
        return f"{s} секунд назад" if s < 60 else f"{s // 60} мин назад"
    return f"{s} seconds ago" if s < 60 else f"{s // 60} min ago"


def turn_words(turn: float, lang: str) -> str:
    a = abs(turn)
    key = ("ahead" if a < 20 else ("slight_left" if turn < 0 else "slight_right") if a < 55 else
           ("left" if turn < 0 else "right") if a < 140 else "behind")
    return TURN_WORDS[key].get(lang, TURN_WORDS[key]["en"])
