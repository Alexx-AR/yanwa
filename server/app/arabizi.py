"""3.5 - Lebanese written the way people text it ("Arabizi"/WhatsApp Lebanese):
'hi kifak cava, ana rayi7 3ala el coffee shop, chou baddak na3mil ba3den?'

Two forms of every Lebanese sentence:
  * SPEECH  - Arabic letters, read by the Lebanese voice (ar-LB-LaylaNeural can't read Latin letters);
  * DISPLAY - Arabizi, shown on the phone and dashboard (what the user asked for).
The answer model writes both. Yanwa's own fixed phrases (time, guidance, "OK, I stopped"…) are written
once in Arabic letters; this module turns them into Arabizi word by word with a dictionary
(numbers stand for sounds Latin letters don't have: 2 = ء/ق, 3 = ع, 5 = خ, 7 = ح).
"""
from __future__ import annotations

import re

_DIAC = re.compile(r"[ً-ْـ]")

WORDS = {
    # small words
    "و": "w", "في": "fi", "ما": "ma", "مش": "mish", "شو": "chou", "عَ": "3a", "ع": "3a", "على": "3ala", "من": "men",
    "مع": "ma3", "لَ": "la", "بس": "bas", "كمان": "kamen", "إنو": "enno", "إنّو": "enno", "يلّي": "yalli", "هيدا": "hayda",
    "هيدي": "hayde", "هوّي": "huwwe", "هيّي": "hiyye", "إنت": "enta", "أنا": "ana", "نحنا": "na7na", "كيف": "kif",
    "وين": "wen", "وينو": "weno", "ليش": "lech", "قدّيش": "2addeh", "قديش": "2addeh", "إيمتى": "emta", "هلّق": "halla2",
    "هلق": "halla2", "بعدين": "ba3den", "وبعدين": "w ba3den", "رح": "ra7", "لازم": "lezim", "فيك": "fik", "فيني": "fiye",
    "ما فيني": "ma fiye", "بدّك": "baddak", "بدّي": "baddi", "كتير": "ktir", "شوي": "chway", "شي": "chi", "ولا": "wala",
    "إيه": "eh", "لا": "la2", "أكيد": "akid", "ماشي": "meche", "تمام": "tamem", "منيح": "mni7", "يمكن": "yimkin",
    "بظن": "bzon", "باين": "bayin", "كان": "ken", "بعد": "ba3d", "عم": "3am", "كل": "kel", "يا": "ya",
    # Yanwa's phrases
    "متأكد": "met2akkad", "مش متأكد": "mish met2akkad", "الساعة": "el se3a", "اليوم": "el yom", "دقيقة": "d2i2a",
    "دقايق": "d2aye2", "دقيقتين": "d2i2tein", "ثانية": "senye", "ساعة": "se3a", "متر": "metr", "سنتي": "cm",
    "قدّامك": "2eddemak", "قدّامي": "2eddeme", "قدّام": "2eddem", "لَقدّام": "la2eddem", "وراك": "warak", "ورا": "wara",
    "لَوَرا": "la wara", "شمالك": "shmelak", "يمينك": "yaminak", "يمين": "yamin", "شمال": "shmel", "وشمال": "w shmel",
    "دغري": "doghre", "حدّك": "7addak", "حدّ": "7add", "بالزبط": "bel zab6", "قريب": "2rib", "بعيد": "b3id",
    "لِفّ": "liff", "إمشي": "emshe", "فإمشي": "fa emshe", "وقاف": "w2af", "وقّفت": "wa22aft", "خطوة": "5atwe",
    "خطوات": "5atwet", "خطوتين": "5atwtein", "زغيرة": "zghire", "زغير": "zghir", "مهل": "mahel", "عَ مهل": "3a mahel",
    "مطرحك": "ma6ra7ak", "حواليك": "7awelek", "حواليه": "7awelayh", "بالطريق": "bel tari2", "الطريق": "el tari2",
    "مسكّرة": "msakkra", "تَتلفّ": "tetliff", "لَتلفّ": "la tliff", "تَشوف": "tchouf", "تَطلّع": "tetalla3",
    "تَلاقي": "tle2e", "تَلاقيه": "tle2ih", "لاقي": "le2e", "شايف": "chayef", "شفت": "chift", "شفتو": "chifto",
    "شفتها": "chifta", "شفتن": "chiftun", "ضيّعتو": "dayya3to", "حرّك": "7arrik", "التلفون": "el telefon",
    "وجّه": "wajjih", "إرفع": "erfa3", "وخلّيه": "w 5allih", "موجّه": "mwajjah", "بُعد": "bo3od", "عَ بُعد": "3a bo3od",
    "منيح.": "mni7.", "بدلّك": "bdellak", "دلّك": "dellak", "رجّعك": "rajj3ak", "لحّق": "la77e2", "كلامي": "kleme",
    "الصوت": "el sot", "قول": "2oul", "خلص": "5alas", "بدّك.": "baddak.", "الإرشاد": "el irshad", "وقّف": "wa22ef",
    "الاتجاهات": "el ittijehet", "اسمح": "esma7", "بالـ": "bel", "عالتلفون": "3al telefon", "قيس": "2is",
    "المسافات": "el masefet", "بقدر": "b2der", "وتحسّس": "w t7assas", "صرت": "sirt", "توصلّو": "toslo",
    "بإيدك": "b iddak", "ضوّيتلك": "dawwaytellak", "الضو": "el daw", "طفّيت": "tfeit", "هيدا التلفون": "hayda el telefon",
    "بيخلّيني": "bi5allini", "ضوّي": "dawwe", "المتصفح": "el browser", "عفواً": "3afwan", "فهمت": "fhemt", "عليك": "3alek",
    "تعيدها": "t3eeda", "فيك تعيدها": "fik t3eeda", "عذراً": "3afwan", "جاوب": "jeweb", "ما فيني جاوب": "ma fiye jeweb",
    "أكّدلك": "akkedlak", "الوضع": "el wade3", "آمن": "amen", "انتبه": "ntebih", "شكراً": "chukran", "إلك": "elak",
    "مكتوب": "maktoub", "مكتوبة": "maktoube", "بيقول": "bi2oul", "بتقول": "bet2oul", "لافتة": "lefte", "يافطة": "yafta",
    "تحكي": "te7ke", "معي": "ma3e", "لبناني": "lebnene", "إسألني": "s2alne", "أصابع": "asabe3", "إصبع": "esba3",
    "رافع": "rafe3", "أربع": "arba3", "تلات": "tlet", "تلاتة": "tlete", "تلت": "telt", "وتلت": "w telt", "ربع": "rob3",
    "وربع": "w rob3", "نص": "noss", "ونص": "w noss", "إلا": "illa", "وحدة": "wa7de", "تنتين": "tentein", "أربعة": "arb3a",
    "خمسة": "5amse", "وخمسة": "w 5amse", "ستة": "sette", "سبعة": "sab3a", "تمانية": "tmene", "تسعة": "tes3a",
    "عشرة": "3ashra", "وعشرة": "w 3ashra", "حدعش": "7da3ch", "تناعش": "tna3ch",
    # days, months (Lebanese)
    "التنين": "el tanein", "التلاتا": "el talata", "الأربعا": "el arb3a", "الخميس": "el 5amis", "الجمعة": "el jem3a",
    "السبت": "el sabt", "الأحد": "el a7ad", "كانون": "kenoun", "التاني": "el tene", "الأول": "el awwal", "شباط": "chbat",
    "آذار": "azar", "نيسان": "nisen", "أيار": "ayyar", "حزيران": "7zeiran", "تموز": "tammouz", "آب": "ab",
    "أيلول": "aylul", "تشرين": "tichrin",
    # objects
    "اللابتوب": "el laptop", "لابتوب": "laptop", "الكمبيوتر": "el computer", "الزرعة": "el zar3a", "زرعة": "zar3a",
    "النبتة": "el nabte", "الباب": "el bab", "باب": "bab", "التلفزيون": "el television", "الكرسي": "el kerse",
    "كرسي": "kerse", "الطاولة": "el tawle", "طاولة": "tawle", "المفاتيح": "el mfeti7", "مفاتيح": "mfeti7",
    "تلفونك": "telefonak", "تلفوني": "telefone", "القنينة": "el 2anine", "الكنباية": "el kanabeye", "كنباية": "kanabeye",
    "الشباك": "el chebbek", "الشنطة": "el chanta", "شنطة": "chanta", "كباية": "kebbeye", "الدرج": "el daraj",
    "درج": "daraj", "التخت": "el ta5et", "تخت": "ta5et", "البراد": "el brad", "المغسلة": "el maghsle", "المكتب": "el maktab",
    "مكتب": "maktab", "مكتبي": "maktabe", "المحفظة": "el ma7fazza", "محفظتي": "ma7fazzte", "الجزدان": "el jezdein",
    "جزداني": "jezdeine", "النضارات": "el naddarat", "السماعات": "el sama3at", "رفّ": "raff", "خزانة": "5zene",
    "سلّة": "salle", "عمود": "3amoud", "كرتونة": "kartouné", "حدا": "7ada", "شي": "chi", "عليها": "3alaya",
    "وكبّاية": "w kebbeye", "والكرسي": "wel kerse", "وعليها": "w 3alaya", "وعَ": "w 3a",
}
_NORM = {_DIAC.sub("", k): v for k, v in WORDS.items()}
_PHRASES = sorted((k for k in _NORM if " " in k), key=len, reverse=True)


_LETTERS = {"ا": "a", "أ": "2a", "إ": "e", "آ": "a", "ب": "b", "ت": "t", "ث": "t", "ج": "j", "ح": "7", "خ": "5",
            "د": "d", "ذ": "z", "ر": "r", "ز": "z", "س": "s", "ش": "ch", "ص": "s", "ض": "d", "ط": "t", "ظ": "z",
            "ع": "3", "غ": "gh", "ف": "f", "ق": "2", "ك": "k", "ل": "l", "م": "m", "ن": "n", "ه": "h", "ة": "e",
            "و": "ou", "ي": "i", "ى": "a", "ء": "2", "ئ": "2", "ؤ": "2", "پ": "p", "چ": "ch", "ڤ": "v",
            "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4", "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9"}
_VOWELS = set("aeiou")


def translit(word: str) -> str:
    """3.5.2: letter-by-letter fallback for a word the dictionary doesn't know, so the screen never
    shows Arabic letters. Arabic doesn't write short vowels, so we add an "a" between consonants
    that would otherwise pile up; it is approximate but readable ("مطبخ" -> "matbakh")."""
    w = _DIAC.sub("", word)
    prefix = ""
    if w.startswith("ال") and len(w) > 3:
        prefix, w = "el ", w[2:]
    out = ""
    for i, ch in enumerate(w):
        lat = _LETTERS.get(ch, ch)
        if ch == "و" and (i == 0 or (out and out[-1] in _VOWELS)):
            lat = "w"
        if ch == "ي" and (i == 0 or (out and out[-1] in _VOWELS)):
            lat = "y"
        if ch == "ي" and i == len(w) - 1:
            lat = "e"
        if out and lat and lat[0] not in _VOWELS and out[-1] not in _VOWELS and len(out) >= 2 \
                and out[-2] not in _VOWELS:
            out += "a"
        out += lat
    return prefix + out


def has_arabic(text: str) -> bool:
    return bool(re.search(r"[ء-ي]", text or ""))


def to_latn(text: str) -> str:
    """Arabic-script Lebanese -> Arabizi, word by word (unknown words stay as they are)."""
    if not has_arabic(text):
        return text
    t = _DIAC.sub("", text).replace("،", ",").replace("؟", "?").replace("«", '"').replace("»", '"')
    for ph in _PHRASES:
        t = t.replace(ph, _NORM[ph])
    out = []
    for tok in re.split(r"(\s+|[,.!?\"])", t):
        if not tok or not has_arabic(tok):
            out.append(tok)
            continue
        w = _NORM.get(tok)
        if w is None and tok[0] in "وف" and tok[1:] in _NORM:       # "وعشرة" = "w" + "3ashra"
            w = ("w " if tok[0] == "و" else "fa ") + _NORM[tok[1:]]
        if w is None and tok[0] == "و" and not has_arabic(tok[1:]):   # "و17" = "w 17"
            w = "w " + tok[1:]
        if w is None and tok.startswith("ال") and tok[2:] in _NORM:
            w = "el " + _NORM[tok[2:]]
        out.append(w if w is not None else translit(tok))
    s = "".join(out).replace("3a el ", "3al ").replace("3ala el ", "3al ")
    return s[:1].upper() + s[1:] if s else s



# ---------------------------------------------------------------- 3.7.1: Arabizi -> Arabic letters (for the voice)
ARABIZI_TOKEN = re.compile(r"\b(?=[A-Za-z0-9']*[A-Za-z])(?=[A-Za-z0-9']*[235789])[A-Za-z0-9']{2,}\b")
_DIGRAPHS = [("sh", "ش"), ("ch", "ش"), ("kh", "خ"), ("gh", "غ"), ("th", "ث"), ("dh", "ذ"), ("ou", "و"), ("oo", "و"),
             ("ee", "ي"), ("ei", "ي"), ("ai", "اي"), ("aa", "ا")]
_SINGLE = {"2": "ء", "3": "ع", "5": "خ", "7": "ح", "8": "غ", "9": "ق", "b": "ب", "t": "ت", "j": "ج", "d": "د",
           "r": "ر", "z": "ز", "s": "س", "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه",
           "w": "و", "y": "ي", "g": "ج", "p": "ب", "v": "ف", "x": "كس", "c": "ك", "a": "ا", "i": "ي", "u": "و",
           "o": "و", "e": ""}


def _word_rules(w: str) -> str:
    lw = w.lower()
    out, i = [], 0
    while i < len(lw):
        two = lw[i:i + 2]
        hit = next((ar for lat, ar in _DIGRAPHS if two == lat), None)
        if hit:
            out.append(hit)
            i += 2
            continue
        c = lw[i]
        if i == 0 and c in "aeiou":
            out.append("ا" if c in "ae" else "إ" if c == "i" else "أ")
        elif c == "2" and i == 0:
            out.append("أ")
        elif c == "a" and 0 < i < len(lw) - 1:
            out.append("")                 # short a inside a word: not written in Arabic
        elif c == "a" and i == len(lw) - 1:
            out.append("ة" if len(lw) > 3 else "ا")
        else:
            out.append(_SINGLE.get(c, c))
        i += 1
    return "".join(out)


def arabizi_to_arabic_rules(text: str) -> str:
    """Only the Arabizi words that contain digits ("7a2i2an", "2eddemak") are rewritten; French/English
    words and Arabic text stay as they are. Rough, but the voice then says letters, not "seven two"."""
    return ARABIZI_TOKEN.sub(lambda m: _word_rules(m.group(0)), text)
