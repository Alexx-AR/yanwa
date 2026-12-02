"""Part 3 - answering: question -> evidence frames -> vision-language model -> honest, short answer.

1. EVIDENCE   Image 1 = what the camera sees NOW (faces pixelated before it leaves the laptop).
              Images 2-3 = memories found by the same search as the Search tab (text read, objects,
              descriptions, meaning) - so "where did I leave my keys?" finds the frame with keys.
              Each image comes with notes: how long ago, text read, objects, description, and (3.1)
              which way to turn to face it now, computed from the phone's compass - not guessed.
              3.1: no more "most recent frames" as extra memories: they were seconds old and made
              Yanwa answer "3 fingers" when 4 were up. The live view always wins.
2. MODEL      Pixtral Large (Bedrock, EU) -> Nova 2 Lite (Bedrock, EU) -> Qwen3-VL 8B (Ollama, offline).
              The first one that answers wins; the chain is what keeps the demo alive.
3. HONESTY    The model rates how well the images support its answer (0-1). Below 0.45 the
              answer starts with "I'm not sure". If no image can support an answer, the
              confidence is capped. Sentences that claim something is safe are removed and
              replaced by a warning to check carefully - Yanwa never says something is safe.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config, imaging
from .db import Database
from .models import ModelHub
from .compass import bearing_in_frame, compass, describe_turn, relative
from .arabizi import has_arabic, to_latn
from .lebanese import lebanize
from .search import text_search

LANG_NAMES = {
    "en": "English",
    "ar": "Lebanese Arabic: the colloquial dialect a Lebanese friend speaks, written in Arabic script "
          "(e.g. 'شو', 'هيدا', 'قدّامك', 'عَ يمينك', 'هلّق', 'في', 'ما في'), NEVER formal Modern Standard Arabic "
          "(not 'يوجد', 'أمامك', 'الآن', 'هذا')",
    "fr": "French",
    "es": "Spanish",
}
NOT_SURE = {"en": "I'm not sure.", "ar": "مش متأكد.", "ar_latn": "Mish met2akkad.", "fr": "Je ne suis pas sûr.",
            "es": "No estoy seguro."}
CAUTION = {
    "ar_latn": "Ma fiye akkedlak enno el wade3 amen, ntebih mni7.",
    "en": "I can't promise it's safe, so please check carefully.",
    "ar": "ما فيني أكّدلك إنو الوضع آمن، انتبه منيح.",
    "fr": "Je ne peux pas garantir que c'est sans danger, vérifie bien.",
    "es": "No puedo garantizar que sea seguro, ten cuidado.",
}
FAILED = {
    "ar_latn": "3afwan, ma fiye jeweb halla2.",
    "en": "Sorry, I can't answer right now.",
    "ar": "عذراً، ما فيني جاوب هلق.",
    "fr": "Désolé, je ne peux pas répondre pour le moment.",
    "es": "Lo siento, ahora no puedo responder.",
}
# Phrases that claim safety (removed). "No estoy seguro" (I'm not sure) is deliberately NOT matched.
UNSAFE_CLAIMS = {
    "en": r"\b(it'?s|it is|you'?re|you are|that'?s|that is|looks|seems|is|are)\s+(completely |totally |perfectly |probably |quite |very )?safe\b|\bsafe to\b|\bno (danger|hazards?|obstacles?)\b|\ball clear\b|\b(the )?(path|way) is clear\b|\bnothing to worry\b",
    "fr": r"\bsans (danger|risque)\b|\ben (toute )?sécurité\b|\bc'est sûr\b|\bpas de danger\b|\baucun (danger|obstacle)\b|\bla voie est libre\b",
    "es": r"\b(es|está|estás) (completamente |totalmente )?segur[oa]\b|\bsin peligro\b|\bno hay (peligro|obstáculos?)\b|\bcamino (está )?libre\b",
    "ar": r"آمن|بأمان|ما في خطر|مافي خطر|لا يوجد خطر|ما في شي بيخوّف|الطريق فاضي",
    "ar_latn": r"\bamen\b|\bb2aman\b|\bma ?fi (?:5atar|khatar|7atar)\b|\bel tari2 fadi\b",
}
MODEL_IDS = {
    "pixtral-large": "eu.mistral.pixtral-large-2502-v1:0",
    "nova-2-lite": "eu.amazon.nova-2-lite-v1:0",
}
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OFFLINE_MODEL = os.getenv("WOL_OFFLINE_MODEL", "qwen3-vl:8b")
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"},
                   "used_images": {"type": "array", "items": {"type": "integer"}},
                   "focus_x": {"type": ["number", "null"]},
                   "guide_target": {"type": ["string", "null"]}, "guide_label": {"type": ["string", "null"]},
                   "speech": {"type": ["string", "null"]}, "question_display": {"type": ["string", "null"]},
                   "misheard": {"type": "boolean"}},
    "required": ["answer", "confidence"],
}
# Words that mean the model is describing a reflection: mirrors and windows fooled it once (80 % sure).
READING = re.compile(r"written|writing|what does (?:it|the \w+) say|says|read|sign|label|text|"
                     r"مكتوب|مكتوبة|اقرا|إقرا|قرا|شو بيقول|لافتة|يافطة|écrit|lire|lis|panneau|escrito|dice|leer|letrero|cartel",
                     re.I)
# 3.10: two special modes, both with the high-detail picture
MONEY = re.compile(r"money|cash|banknote|what notes? (?:is|are) (?:this|these)|which notes?|how much (?:is|do i have|money)|"
                   r"count (?:the|my|this) (?:money|notes|cash)|dollar|lira|lbp|usd|euro|"
                   r"مصاري|مصريات|فلوس|ليرة|دولار|كم (?:هيدي|هودي) مصاري|قدّي (?:هيدي|هيدا|هودي)|"
                   r"masari|massari|msari|lira|kaddeh hayde|2addeh hayde|"
                   r"argent|billet|combien d'argent|dinero|billete|cuánto dinero|geld|geldschein|деньги|купюр", re.I)
READ_ALL = re.compile(r"read (?:me )?(?:the |this |that |the whole |the full |all (?:of )?the )?(?:page|document|letter|"
                      r"menu|paper|sheet|book|whole thing)\b|read (?:me )?(?:everything|it all|all of it|all)\b|"
                      r"read (?:it|this) (?:all|out)\b|"
                      r"إقرا(?:لي)? (?:كل|الصفحة|الورقة|المنيو)|اقرا(?:لي)? (?:كل|الصفحة|الورقة|المنيو)|"
                      r"e2ra(?:li|le)? (?:kel|el saf7a|el war2a|el menu)|2ra(?:li|le)? (?:kel|el saf7a|el war2a)|"
                      r"lis(?:-moi)? (?:toute la page|tout|la page|le document|le menu)|"
                      r"l[eé]eme (?:toda la página|todo|la página|el documento|el menú)|lies (?:alles|die seite)|"
                      r"прочитай (?:всё|страницу)", re.I)
OUTFIT = re.compile(r"(?:does|do) (?:my|this|these|the) (?:outfit|clothes|shirt|pants|trousers|jacket|tie|socks|shoes|colou?rs?)"
                    r".{0,25}(?:match|go together|go with)|what do you think of my (?:outfit|clothes|look)|how do i look|"
                    r"stain|inside out|is my (?:shirt|top|sweater|t-shirt) (?:on )?(?:backwards|inside out)|matching socks|"
                    r"[çc]a va ensemble|est-ce que (?:mes habits|ma tenue)|une tache|combina|una mancha|passt das zusammen|fleck|"
                    r"пятно|сочетается|لابق|بيلبقو|بيركبو (?:عَ|على) بعض|بقعة|labe2|byilba2o|bi2a3a|ba23a", re.I)
MODE_RULES = {
    "outfit": ("OUTFIT CHECK: the person cannot see their clothes. Say kindly and concretely whether the colours and "
               "patterns go together (use the measured colours below), and mention any visible stain, mark, lint, tear, "
               "inside-out or backwards clothing, or mismatched socks/shoes, and WHERE it is. Give one practical tip at "
               "most. Lighting changes colours: say 'looks'. If the clothes are not well in view, ask them to step back "
               "or hold the phone further away.\n"),
    "money": ("MONEY: the person wants to know which banknotes/coins they hold. For each note in Image 1 give the "
              "currency (Lebanese lira LBP, US dollar USD, euro EUR...) and its value, then the TOTAL per currency. "
              "Look at the printed numbers and the colours. If notes overlap, are folded or partly hidden, say what you "
              "can see and lower your confidence. Lebanese: say 'alf' / 'alfen' / '100 alf lira', 'dollar'.\n"),
    "read_all": ("READ EVERYTHING: the person asked you to read the whole page/document/menu. This overrides rule 10: "
                 "in 'answer' (and 'speech' for Arabic) write ALL the readable text of Image 1 word for word, in reading "
                 "order (top to bottom; right to left for Arabic), not a summary. Headings first. If parts are cut off or "
                 "blurry, read what you can and say which part is missing at the end.\n"),
}


# 3.4: example conversations, shown to the model before an Arabic question. A model copies the STYLE
# of example answers much more reliably than it follows a rule like "write Lebanese".
_EX = "EXAMPLE ONLY (to show the Lebanese style - not the current scene). Question: "
LEBANESE_TURNS = [
    {"role": "user", "text": _EX + "شو في قدّامي؟"},
    {"role": "assistant", "text": '{"confidence": 0.85, "speech": "في طاولة قدّامك، وعليها laptop وكبّاية. والكرسي عَ شمالك شوي.", "answer": "Fi tawle 2eddemak, w 3alaya laptop w kebbeye. W el kerse 3a shmelak chway.", "question_display": "Chou fi 2eddeme?", "used_images": [1], "focus_x": 0.5, "guide_target": null, "guide_label": null, "misheard": false}'},
    {"role": "user", "text": _EX + "فيك تقلّي شو مكتوب عَ الباب؟"},
    {"role": "assistant", "text": '{"confidence": 0.8, "speech": "مكتوب «مكتب ٢٠٤». شفتها عَ الباب من برّا، من شي دقيقتين.", "answer": "Maktoub \\"Maktab 204\\". Chifta 3al bab men barra, men chi d2i2tein.", "question_display": "Fik t2elle chou maktoub 3al bab?", "used_images": [2], "focus_x": null, "guide_target": null, "guide_label": null, "misheard": false}'},
    {"role": "user", "text": _EX + "وين تركت تلفوني؟"},
    {"role": "assistant", "text": '{"confidence": 0.75, "speech": "آخر مرّة شفتو كان عَ الكنباية، من شي تلت دقايق. هلّق بدلّك عليه خطوة خطوة، ok؟", "answer": "A5er marra chifto ken 3al kanabeye, men chi tlet d2aye2. Halla2 bdellak 3layh 5atwe 5atwe.", "question_display": "Wen tarakt telefone?", "used_images": [2], "focus_x": null, "guide_target": "cell phone", "guide_label": "telefonak", "misheard": false}'},
    {"role": "user", "text": _EX + "هاي يانوا كيفك؟"},
    {"role": "assistant", "text": '{"confidence": 0.9, "speech": "Hi! أنا منيحة merci، وإنت؟ شو بدّك نعمل؟", "answer": "Hi! Ana mni7a merci, w enta? Chou baddak na3mil?", "question_display": "Hi Yanwa kifak?", "used_images": [], "focus_x": null, "guide_target": null, "guide_label": null, "misheard": false}'},
]
REFLECTION = r"reflect|mirror|in the glass|window|miroir|reflet|vitre|reflej|espejo|ventana|انعكاس|مراي|مرآة|منعكس|قزاز|زجاج|شبّاك|شباك"
LEBANESE_EXAMPLES = (
    "Examples of the Lebanese style wanted (meaning, not content):\n"
    "- 'قديش إصبع رافع؟' -> 'رافع أربع أصابع.'\n"
    "- 'شو في قدّامي؟' -> 'في طاولة عليها لابتوب، وعَ شمالك كرسي.'\n"
    "- 'وين المفاتيح؟' -> 'شفتن من دقيقتين عَ الطاولة حدّ اللابتوب.'\n"
    "- 'فيك تحكي معي لبناني؟' -> 'أكيد! إسألني شو بدّك.'\n")


def _base_url(url: str) -> str:
    """Keep only https://<host> from whatever was pasted (Foundry's "Target URI" includes a path and
    ?api-version=..., which breaks the OpenAI v1 address)."""
    from urllib.parse import urlsplit
    url = url.strip().strip('"').strip("'")
    if not url:
        return ""
    if "://" not in url:
        url = "https://" + url
    p = urlsplit(url)
    return f"{p.scheme}://{p.netloc}"


def guess_language(text: str) -> str:
    """For typed questions (spoken ones get their language from Whisper)."""
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar"
    if re.search(r"[\u0400-\u04FF]", text):
        return "ru"
    t = f" {text.lower()} "
    w = " " + re.sub(r"[^\w\s']", " ", text.lower()) + " "     # words only (no punctuation)
    if re.search(r"[äöüß]", t) or len(re.findall(r"(?<= )(?:ist|ich|du|wie|wo|was|der|die|das|nicht|und|mein|meine|"
                                                   r"bitte|spät|habe|komme|bin|mir|mich|zehn|minuten)(?= )", w)) >= 2:
        return "de"
    # Lebanese written in Latin letters ("arabizi"): numbers for Arabic sounds (2=ء, 3=ع, 7=ح) inside words
    if re.search(r"[a-z][2375][a-z]|[a-z][2375]\b|\b[2375][a-z]", t) or re.search(
            r" (shu|shou|chou|fik|fiki|kif|kifak|wen|wein|hon|hayda|hayde|hala2|halla2|hl2|3am|ma3e|ma3i|lebnene|"
            r"adde|addesh|2adde|baddi|bade|ya3ne|inno|mish|msh|se3a|2oddemi|yamine|shmele) ", w):
        return "ar"
    if re.search(r"[¿¡ñ]", t):
        return "es"
    if re.search(r"[çàèùâêîôûœ]|qu'| (est-ce|c'est|où|quoi|quel|quelle|quels|devant|moi|mes|les|des|une|je|tu|on est|il est|jour|heure|porte|sortie|comment|combien|peux|vois|suis) ", t):
        return "fr"
    if re.search(r" (qué|dónde|donde|cómo|cuál|hay|está|tengo|delante|puerta|salida|mis|llaves) ", t):
        return "es"
    return "en"


def _ago(seconds: float) -> str:
    s = int(max(0, seconds))
    if s < 60:
        return f"{s} seconds ago"
    return f"{s // 60} min {s % 60:02d} s ago"


def _jpeg(img: np.ndarray, max_side: int = 768) -> bytes:  # 768 px: enough to count fingers, fast to send
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes()


def image_quality(img: np.ndarray) -> dict:
    """Brightness (0-255) and sharpness (Laplacian variance at ~640 px) of the live view."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    s = 640 / max(h, w)
    if s < 1:
        g = cv2.resize(g, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return {"brightness": float(g.mean()), "sharpness": float(cv2.Laplacian(g, cv2.CV_64F).var())}


@dataclass
class Evidence:
    label: str                    # "Image 1"
    kind: str                     # "live" | "memory"
    jpeg: bytes
    note: str
    frame_id: int | None = None
    age_s: float = 0.0
    score: float | None = None
    bearings: dict = field(default_factory=dict)  # object label -> compass direction (memory frames)


@dataclass
class Answer:
    question: str
    lang: str
    answer: str = ""
    confidence: float = 0.0
    not_sure: bool = False
    safety_filtered: bool = False
    model: str = ""
    focus_x: float | None = None
    evidence: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    error: str | None = None
    live_jpeg: bytes | None = None
    guide_target: str | None = None    # English word for the detector, e.g. "laptop"
    guide_label: str | None = None     # how to say it in the person's language
    guide_bearing: float | None = None # compass direction where it was last seen (from a memory)
    misheard: bool = False
    speech: str | None = None          # 3.5: what the voice reads (Lebanese in Arabic letters) if != answer
    question_display: str | None = None  # 3.5: the question in Arabizi for the screen


class Brain:
    def __init__(self, db: Database, hub: ModelHub, faces: imaging.FaceBlurrer) -> None:
        self.db, self.hub, self.faces = db, hub, faces
        self.fake = os.getenv("WOL_FAKE_MODELS") == "1"
        key = os.getenv("BEDROCK_API_KEY", "").strip()
        if key:
            os.environ.setdefault("AWS_BEARER_TOKEN_BEDROCK", key)  # how boto3 (>= 1.39) reads a Bedrock API key
        self.region = os.getenv("AWS_REGION", "eu-north-1")
        names = [os.getenv("BEDROCK_MAIN_MODEL", "pixtral-large"), os.getenv("BEDROCK_FALLBACK_MODEL", "nova-2-lite")]
        self.chain = [("bedrock", MODEL_IDS.get(n, n)) for n in names if n and key] + [("ollama", OFFLINE_MODEL)]
        # 3.5: Azure OpenAI (student credits), first in line when configured - better at Lebanese/Arabizi
        self.aoai_endpoint = _base_url(os.getenv("AZURE_OPENAI_ENDPOINT", ""))
        self.aoai_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
        self.aoai_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "").strip()
        if self.aoai_endpoint and self.aoai_key and self.aoai_deployment:
            self.chain.insert(0, ("azure-openai", self.aoai_deployment))
        self._bedrock = None
        self.last: dict | None = None
        self.livemap = None   # 3.2: set by the assistant (where each object was last seen, with directions)

    def summary(self) -> dict:
        return {"chain": [m for _, m in self.chain], "last": self.last, "status": self.status}

    status = "not tested yet"

    def check(self, kind_wanted: str | None = None) -> None:
        """Start-up test of the first model (a 1-word reply): opens the connection early so the first
        real question isn't slower, and shows a wrong key on the dashboard straight away."""
        if self.fake:
            self.status = "ready (fake)"
            return
        kind, model = next(((k, m) for k, m in self.chain if k == kind_wanted), self.chain[0]) if kind_wanted \
            else self.chain[0]
        t0 = time.perf_counter()
        try:
            if kind == "azure-openai":
                self._aoai_call(model, 'Reply with this json: {"ok": true}', [],
                                max_tokens=20 if not model.startswith("gpt-5") else 200)
            elif kind == "bedrock":
                if self._bedrock is None:
                    self._bedrock_call(model, "Reply with the word OK.", [])
                else:
                    self._bedrock.converse(modelId=model, messages=[{"role": "user", "content": [{"text": "OK"}]}],
                                           inferenceConfig={"maxTokens": 3})
            else:
                self._ollama_call(model, "Reply OK.", [])
            self.status = f"ready ({model}, {round((time.perf_counter() - t0) * 1000)} ms)"
        except Exception as e:
            self.status = f"error: {model}: {' '.join(str(e).split())[:300]}"
        print(f"[brain] {self.status}", flush=True)

    # ------------------------------------------------------------------ evidence
    def gather(self, question: str, live: tuple[np.ndarray, float] | None) -> tuple[list[Evidence], dict]:
        ev: list[Evidence] = []
        now = time.time()
        quality: dict = {}
        heading = compass.now()
        if live is not None:
            frame, ts = live
            quality = image_quality(frame)
            boxes = self.faces.detect(frame)
            frame = imaging.FaceBlurrer.pixelate(frame, boxes) if boxes else frame  # privacy before upload
            note = "LIVE view, right now (where the phone points)."
            if quality["brightness"] < 45:
                note += " It is VERY DARK: details are unreliable; suggest saying 'turn on the light'."
            elif quality["sharpness"] < 25:
                note += " It is BLURRY (the phone moved): details are unreliable."
            ev.append(Evidence("Image 1", "live", _jpeg(frame, 768), note, age_s=now - ts))
        quality["heading"] = heading
        # 3.7.1: memories only when the question is about the past ("where did I...", "earlier") or reading;
        # otherwise just the live view - fewer images = a much faster answer (it took 6-17 s on Nov 25)
        about_past = bool(PAST.search(question)) or bool(READING.search(question))
        try:
            results = text_search(self.db, self.hub, question, limit=6)["results"] if about_past else []
        except Exception as e:
            results = []
            print(f"[brain] search failed: {e}", flush=True)
        # 3.4: "what's written on the door?" -> frames that show a door AND read some text come first
        # (the sign is usually on the side you're not looking at now), and one more memory is allowed
        max_mem = 2
        if READING.search(question) and self.db.available:
            from .intents import guide_target
            obj = guide_target(question, [])
            if obj:
                extra = [{"id": r["id"], "rank_score": None, "reading": True}
                         for r in self.db.frames_with_text_near(obj.split()[-1], limit=3)]
                seen_ids = {e["id"] for e in extra}
                results = extra + [r for r in results if r["id"] not in seen_ids]
                max_mem = 3
        for r0 in results:
            if len([e for e in ev if e.kind == "memory"]) >= max_mem:
                break
            r = self.db.get_frame(r0["id"])  # full row (search results are trimmed for the dashboard)
            if not r:
                continue
            ts = r["captured_at"].timestamp() if hasattr(r["captured_at"], "timestamp") else float(r["captured_at"])
            if now - ts < 6 and not r0.get("reading"):
                continue  # a few seconds old = the same scene as the live view, only staler
            path = config.FRAMES_DIR / r["image_path"]
            img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR) if path.exists() else None
            if img is None:
                continue
            parts = [f"MEMORY from {_ago(now - ts)} (NOT what is in front of the person now)."]
            if r.get("caption"):
                parts.append(f"Description: {r['caption']}")
            if r.get("ocr_text"):
                parts.append(f"Text read: {r['ocr_text'][:200]}")
            bearings: dict[str, float] = {}
            fh = r.get("heading")
            objs = []
            for o in (r.get("objects") or [])[:8]:
                label = o["label"]
                if fh is not None and heading is not None and o.get("box"):
                    x = (o["box"][0] + o["box"][2]) / 2
                    bearing = bearing_in_frame(fh, x)
                    bearings.setdefault(label, bearing)
                    objs.append(f"{label} (to face it now: {describe_turn(relative(bearing, heading))})")
                else:
                    objs.append(label)
            if objs:
                parts.append("Objects detected: " + ", ".join(dict.fromkeys(objs)))
            if fh is not None and heading is not None:
                parts.append(f"This view is {describe_turn(relative(fh, heading))} from where the person faces now.")
            else:
                parts.append("Direction unknown (no compass for this memory): do NOT give turn directions.")
            ev.append(Evidence(f"Image {len(ev) + 1}", "memory", _jpeg(img, 512), " ".join(parts),
                               frame_id=r["id"], age_s=now - ts, score=r0.get("rank_score"), bearings=bearings))
        return ev, quality

    # ------------------------------------------------------------------ prompt
    @staticmethod
    def prompt(question: str, lang: str, ev: list[Evidence], history: list[dict] | None = None,
               live_map: str = "", alt: str | None = None) -> str:
        notes = "\n".join(f"{e.label}: {e.note}" for e in ev) or "No images are available."
        if live_map:
            notes += ("\n\nLIVE OBJECT MAP (what the camera detected recently, newest first, with the turn "
                      "computed from the compass - trust these directions and times over the memories):\n" + live_map)
        convo = ""
        if history:
            convo = "Conversation so far (most recent last):\n" + "\n".join(
                f"Person: {h['question']}\nYanwa: {h['answer']}" for h in history) + "\n\n"
        return (
            "You are Yanwa, a friendly voice assistant that sees through the phone camera of a blind or "
            "low-vision person. You talk with them like a helpful friend.\n"
            "Rules:\n"
            "1. About the surroundings, use ONLY what the images and notes show. Never invent. If the images "
            "don't clearly show it (dark, blurry, out of view, far), say so and what would help.\n"
            "2. Image 1 (LIVE) is what is in front of the person RIGHT NOW. It always wins: for counting, reading, "
            "'what am I holding', 'what is in front of me', answer from Image 1 only. Other images are older "
            "MEMORIES: use them only for things not in the live view, and say how long ago.\n"
            "3. Directions: left/right in the LIVE image = the person's left/right. For things only in memories, "
            "use ONLY the 'to face it now' / 'from where the person faces now' notes; if there is none, do not "
            "give a turn direction at all (say what it was next to instead).\n"
            "4. Mirrors, windows and glass show REFLECTIONS. A reflected object is usually BEHIND the person, not "
            "ahead. If something might be a reflection, say so and lower your confidence; never place it ahead.\n"
            "5. NEVER say or suggest that something is safe, clear or harmless. If you see a possible hazard "
            "(steps, a car, an open door, an obstacle, a wet floor) mention it first.\n"
            "6. Questions that are not about the surroundings (greetings, 'who are you?', general knowledge, "
            "translations like 'how do you say ambulance in German', maths, the weather of a country...) are "
            "answered normally from your own knowledge: set \"general\": true and confidence 0.9 - never say you "
            "can't see it in the images. Yanwa CAN remember the face of a person who consents (they say 'Yanwa, "
            "remember my face, I agree, my name is ...'), call contacts and read caretaker messages - never deny "
            "these. If the question makes no sense (probably mis-heard), ask them to say it again and set misheard "
            "to true. Football: you are playfully on Liverpool's side and gently tease Manchester United, always "
            "friendly - one short joke at most. If asked what your name means or stands for, NEVER explain it: say "
            "playfully that it's a secret, revealed at the end.\n"
            + (f"0. HEARING: speech recognition may have mis-heard. Transcript A ({LANG_NAMES.get(lang, 'English')}): "
               f"\"{question}\". Transcript B (a Lebanese-Arabic recognizer): \"{alt}\". One of them is usually "
               "nonsense (Lebanese heard as English, e.g. 'chou fi' -> 'the show'). Answer the one the person really "
               "said, in ITS language, and set \"heard_lang\" to \"ar\" if it was B, otherwise "
               f"\"{lang}\". If you answer B, follow the LEBANESE two-form rule below.\n" if alt else "") +
            f"7. Reply in {LANG_NAMES.get(lang, 'English') if not alt else 'the language of the transcript you answer'}. Spoken style: one or two short sentences, no lists, "
            "no markdown, never say 'image', 'photo', 'frame' or 'camera'.\n"
            + ("   LEBANESE (when the reply is in Lebanese Arabic): put the reply in TWO forms. \"answer\" = Lebanese Arabic the way Lebanese people text on "
               "WhatsApp, in LATIN letters with numbers for Arabic sounds (2 = hamza/qaf, 3 = ain, 5 = kha, 7 = ha), e.g. "
               "\"hi kifak cava, ana rayi7 3ala el coffee shop, chou baddak na3mil ba3den?\". \"speech\" = the SAME "
               "sentence as Lebanese people SAY it, for the voice: Lebanese dialect in Arabic letters (شو not ماذا, في not "
               "يوجد, هيدا not هذا, قدّامك not أمامك, هلّق not الآن), and the French/English words Lebanese people "
               "naturally use (hi, ok, merci, ça va, bonjour, laptop, sorry) kept in LATIN letters, e.g. "
               "\"hi كيفك، ça va؟ أنا رايحة عَ الـ coffee shop\". Never formal Arabic. Also put the person's question "
               "in Arabizi in \"question_display\".\n" if (lang == "ar" or alt) else "") +
            "9. 'What is written on X' questions: the live view may show X from the other side (e.g. a door from "
            "inside). If the live view shows no text on X but a memory shows text on or next to an X, answer with "
            "that text and say where and when you saw it (\"on the outside of the door, 2 minutes ago\"). Never say "
            "there is nothing written unless no image shows any text near X.\n"
            "8. If the person wants to find, reach or be guided to a physical object (\"where is the laptop?\", "
            "\"take me to the door\"), set guide_target to ONE simple English noun for it (e.g. \"laptop\", "
            "\"door\", \"television\") and guide_label to the same word in the reply language. Yanwa then guides "
            "them LIVE, step by step, with sounds and short directions - so do NOT give a route yourself: NEVER say "
            "degrees, metres or 'turn X and walk Y' (those numbers are old estimates and would be wrong). Just say in "
            "ONE short sentence when it was last seen and that you will guide them. This includes 'how do I get back "
            "to X', 'take me back', 'what do I do now' about reaching X. Otherwise null.\n"
            "10. Be brief: 1-2 short sentences, the most useful thing FIRST (it is spoken while the rest is written). "
            "More only if the person asks for detail or to read something.\n"
            "11. The question may start with a mis-heard form of Yanwa's own name (\"Yeah no\", \"Hey I know\", "
            "\"You know\", \"Then what's\", \"يا نوى\"): ignore those words and answer the rest. If what remains "
            "makes no sense (background talk), set misheard true and keep the answer very short.\n"
            + "\n"
            + convo +
            f"Notes:\n{notes}\n\n"
            f"Question: {question}\n\n"
            # 3.7: confidence first and the SPOKEN text next, so the first sentence can be voiced while the
            # model is still writing the rest (see answer(on_first=...))
            'Return ONLY JSON, keys in this order: {"confidence": 0.0-1.0 = how well the images support the answer, '
            + ('"speech": "... (Lebanese in Arabic letters)", ' if (lang == "ar" and not alt) else '') +
            '"answer": "...", "used_images": [numbers], "focus_x": 0 (left edge) to 1 (right edge) position in the LIVE image of '
            'the thing you talk about or null, "guide_target": "..." or null, "guide_label": "..." or null, '
            '"misheard": false, "general": false' + (', "question_display": "... (Arabizi)"' if lang == "ar" and not alt else '')
            + (', "speech": "... (Lebanese in Arabic letters)", "question_display": "... (Arabizi)"' if alt else '')
            + (', "heard_lang": "..."' if alt else '') + '}'
        )

    # ------------------------------------------------------------------ models
    def _bedrock_call(self, model_id: str, text: str, ev: list[Evidence], examples: list[dict] | None = None) -> str:
        if self._bedrock is None:
            import boto3
            from botocore.config import Config
            self._bedrock = boto3.client("bedrock-runtime", region_name=self.region,
                                         config=Config(read_timeout=30, retries={"max_attempts": 1}))
        content = [{"text": text}] + [{"image": {"format": "jpeg", "source": {"bytes": e.jpeg}}} for e in ev]
        shots = [{"role": m["role"], "content": [{"text": m["text"]}]} for m in (examples or [])]
        resp = self._bedrock.converse(modelId=model_id, messages=shots + [{"role": "user", "content": content}],
                                      inferenceConfig={"maxTokens": 200, "temperature": 0.2})
        u = resp.get("usage") or {}
        from .usage import usage
        usage.add("bedrock", model=model_id, **{"in": u.get("inputTokens", 0), "out": u.get("outputTokens", 0)})
        return "".join(b.get("text", "") for b in resp["output"]["message"]["content"])

    def _aoai_call(self, deployment: str, text: str, ev: list[Evidence], examples: list[dict] | None = None,
                   max_tokens: int = 300) -> str:
        """Azure OpenAI chat completions (OpenAI-compatible "v1" API; older resources: deployments URL)."""
        parts = [{"type": "text", "text": text}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(e.jpeg).decode(),
                                                # 3.6: "low" (512 px, 85 tokens) is ~2x faster; "high" only
                                                # when reading text (signs, labels) needs the detail
                                                "detail": "high" if (e.kind == "live" and self._hi_detail) else "low"}}
            for e in ev]
        # OpenAI's JSON mode refuses requests whose messages don't contain the word "json" (HTTP 400)
        messages = ([{"role": "system", "content": "You are Yanwa. Always reply with a single json object."}]
                    + [{"role": m["role"], "content": m["text"]} for m in (examples or [])]
                    + [{"role": "user", "content": parts}])
        body = {"model": deployment, "messages": messages, "max_completion_tokens": max_tokens}
        stream = self._on_first is not None
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        reasoning = deployment.lower().startswith(("o1", "o3", "o4", "gpt-5"))
        if reasoning:
            body["reasoning_effort"] = "minimal" if deployment.lower().startswith("gpt-5") else "low"
        else:
            body["temperature"] = 0.2
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json", "api-key": self.aoai_key}
        urls = [f"{self.aoai_endpoint}/openai/v1/chat/completions",
                f"{self.aoai_endpoint}/openai/deployments/{deployment}/chat/completions?api-version=2024-10-21"]
        last = None
        for i, url in enumerate(urls):
            b = dict(body)
            if i == 1:  # older API: different name for the length limit, no "model" field
                b.pop("model", None)
                b["max_tokens"] = b.pop("max_completion_tokens")
            req = urllib.request.Request(url, data=json.dumps(b).encode(), headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    if stream:
                        return self._read_stream(r, deployment)
                    out = json.loads(r.read().decode())
                u = out.get("usage") or {}
                from .usage import usage
                usage.add("azure-openai", model=deployment, **{"in": u.get("prompt_tokens", 0),
                                                               "out": u.get("completion_tokens", 0)})
                return out["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                detail = " ".join(e.read().decode("utf-8", "replace").split())[:300]  # one line, readable
                last = RuntimeError(f"HTTP {e.code}: {detail}")
                # 404 / "api-version" complaints: this resource wants the other URL style -> try it
                if e.code not in (400, 404) or (e.code == 400 and "api-version" not in detail and "path" not in detail) \
                        or i == len(urls) - 1:
                    raise last from None
        raise last

    def _ollama_call(self, model: str, text: str, ev: list[Evidence], examples: list[dict] | None = None) -> str:
        payload = {"model": model, "stream": False, "think": False, "format": ANSWER_SCHEMA, "keep_alive": "10m",
                   "options": {"temperature": 0.2, "num_predict": 900 if getattr(self, "_mode", None) == "read_all" else 200},
                   "messages": [{"role": m["role"], "content": m["text"]} for m in (examples or [])] + [
                                {"role": "user", "content": text,
                                 "images": [base64.b64encode(e.jpeg).decode() for e in ev]}]}
        req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.loads(r.read().decode())["message"]["content"]

    def _fake_call(self, question: str, lang: str, ev: list[Evidence]) -> str:
        m = re.search(r"(?:where is|guide me to|take me to) (?:the |my )?(\w+)", question, re.I)
        if m:
            return json.dumps({"answer": f"I'll guide you to the {m.group(1)}.", "confidence": 0.8, "used_images": [1],
                               "focus_x": None, "guide_target": m.group(1), "guide_label": m.group(1)})
        mem = next((e for e in ev if e.kind == "memory"), None)
        if mem is None:
            return json.dumps({"answer": "I can't see enough to answer that.", "confidence": 0.2, "used_images": []})
        return json.dumps({"answer": f"In a frame from {_ago(mem.age_s)}: {mem.note.split('. ', 1)[-1][:120]}. "
                                     "It looks safe to walk there.",
                           "confidence": 0.7, "used_images": [int(mem.label.split()[-1])], "focus_x": 0.3})

    @staticmethod
    def _parse(raw: str) -> dict:
        raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        return {"answer": raw.strip().strip('"'), "confidence": 0.5}  # model ignored the format: keep the text

    # ------------------------------------------------------------------ honesty
    @staticmethod
    def enforce(answer: str, conf: float, lang: str, has_evidence: bool) -> tuple[str, float, bool, bool]:
        # lang may be "ar_latn" for the Arabizi text shown on screen
        """-> (answer, confidence, not_sure, safety_filtered)"""
        if not has_evidence:
            conf = min(conf, 0.2)
        # every language's patterns, always: a model sometimes slips into another language
        pattern = "|".join(f"(?:{p})" for p in UNSAFE_CLAIMS.values())
        filtered = False
        if re.search(pattern, answer, flags=re.I):
            kept = []
            for sentence in re.split(r"(?<=[.!?؟])\s+", answer):
                if not re.search(pattern, sentence, flags=re.I):
                    kept.append(sentence)
                    continue
                # keep the useful clauses of the sentence, drop only the one claiming safety
                clauses = [c.strip() for c in re.split(r"[,،;]", sentence.rstrip(".!?؟ "))]
                good = [c for c in clauses if c and not re.search(pattern, c, flags=re.I)]
                if good:
                    kept.append(", ".join(good) + ".")
            answer = " ".join(kept + [CAUTION.get(lang, CAUTION["en"])]).strip()
            filtered = True
        not_sure = conf < 0.45
        ns = NOT_SURE.get(lang, NOT_SURE["en"])
        if not_sure and ns.rstrip(".").lower() not in answer.lower():
            answer = f"{ns} {answer}".strip()
        return answer, conf, not_sure, filtered

    # ------------------------------------------------------------------ main entry
    _hi_detail = False
    _mode = None                # 3.10: "money" | "read_all" | None
    _on_first = None            # 3.7: callback(first_sentence) while streaming
    _first_field = "answer"

    def _fix_arabizi_speech(self, speech: str) -> str:
        """The voice text must not contain Arabizi words with digits (2, 3, 5, 7, 9 = letters). If the model
        slipped some in, rewrite them in Arabic letters (AI if available, else letter rules)."""
        from .arabizi import ARABIZI_TOKEN, arabizi_to_arabic_rules
        if not ARABIZI_TOKEN.search(speech):
            return speech
        try:
            fixed = self.arabizi_to_arabic(speech)
            if fixed and not ARABIZI_TOKEN.search(fixed):
                return fixed
        except Exception as e:
            print(f"[brain] Arabizi rewrite failed: {e}", flush=True)
        return arabizi_to_arabic_rules(speech)

    def arabizi_to_arabic(self, text: str) -> str | None:
        """3.7: caretaker messages typed in Arabizi ("kifak, wen enta?") -> Lebanese in Arabic letters for the
        voice, keeping French/English words in Latin letters. Small, fast call (no images)."""
        if self.fake or not getattr(self, "aoai_key", None):
            return None
        dep = os.getenv("AZURE_OPENAI_DEPLOYMENT", "").strip()
        body = {"model": dep, "temperature": 0, "max_completion_tokens": 200, "messages": [
            {"role": "system", "content": "Rewrite Lebanese Arabizi (Arabic in Latin letters and numbers) in Arabic "
                                          "letters, Lebanese dialect, word for word. Keep French/English words in "
                                          "Latin letters. Reply with the rewritten text only."},
            {"role": "user", "content": text}]}
        for url in (f"{self.aoai_endpoint}/openai/v1/chat/completions",
                    f"{self.aoai_endpoint}/openai/deployments/{dep}/chat/completions?api-version=2024-10-21"):
            b = dict(body)
            if "deployments" in url:
                b.pop("model")
                b["max_tokens"] = b.pop("max_completion_tokens")
            req = urllib.request.Request(url, data=json.dumps(b).encode(), method="POST",
                                         headers={"Content-Type": "application/json", "api-key": self.aoai_key})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    out = json.loads(r.read().decode())
                u = out.get("usage") or {}
                from .usage import usage
                usage.add("azure-openai", model=dep, **{"in": u.get("prompt_tokens", 0),
                                                        "out": u.get("completion_tokens", 0)})
                return out["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as e:
                if e.code in (400, 404):
                    continue
                raise
        return None

    def _read_stream(self, r, deployment: str) -> str:
        """Server-sent events: accumulate the JSON text; as soon as the spoken field has a complete first
        sentence (and the confidence before it is high enough), hand it to the voice."""
        content, usage_in, usage_out, fired = "", 0, 0, False
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if ev.get("usage"):
                usage_in = ev["usage"].get("prompt_tokens", 0)
                usage_out = ev["usage"].get("completion_tokens", 0)
            for ch in ev.get("choices") or []:
                content += (ch.get("delta") or {}).get("content") or ""
            if not fired:
                first = first_sentence(content, self._first_field)
                if first:
                    fired = True
                    try:
                        self._on_first(first)
                    except Exception as e:
                        print(f"[brain] early voice failed: {e}", flush=True)
        from .usage import usage
        usage.add("azure-openai", model=deployment, **{"in": usage_in, "out": usage_out})
        return content

    def answer(self, question: str, lang: str, live: tuple[np.ndarray, float] | None,
               history: list[dict] | None = None, alt: str | None = None, on_first=None) -> Answer:
        res = Answer(question=question, lang=lang)
        # 3.7: speak the first sentence early (not when two transcripts compete: the language isn't known yet)
        self._on_first = on_first if not alt else None
        self._first_field = "speech" if lang == "ar" else "answer"
        self._mode = ("read_all" if READ_ALL.search(question) else "money" if MONEY.search(question)
                      else "outfit" if OUTFIT.search(question) else None)
        self._hi_detail = bool(READING.search(question)) or self._mode is not None
        t0 = time.perf_counter()
        ev, quality = self.gather(question, live)
        res.timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        res.live_jpeg = next((e.jpeg for e in ev if e.kind == "live"), None)
        res.evidence = [{"label": e.label, "kind": e.kind, "frame_id": e.frame_id, "age_s": round(e.age_s, 1),
                         "score": e.score} for e in ev]
        live_map = self.livemap.notes() if self.livemap is not None else ""
        text = self.prompt(question, lang, ev, history, live_map, alt=alt)
        if self._mode == "outfit" and live is not None:
            try:                       # 3.11: measured colours (k-means in LAB) to back up the model's eyes
                from .colour import colours as _colours, NAMES as _CN
                cs = _colours(live[0])
                measured = ", ".join(f"{(s_ + ' ') if s_ else ''}{_CN[k]['en']} {round(100 * sh)}%" for k, s_, sh in cs)
                text = text.replace("Notes:\n", f"MEASURED COLOURS of the centre of Image 1 (k-means): {measured}\n", 1)
            except Exception:
                pass
        if self._mode:
            text = text.replace("Notes:\n", MODE_RULES[self._mode] + "\nNotes:\n", 1)
            res.timings["mode"] = self._mode
        examples = LEBANESE_TURNS if (lang == "ar" and not alt) else None
        data, errors = None, []
        chain = [("fake", "fake-brain")] if self.fake else self.chain
        from .usage import usage
        from .offline import offline
        if offline.on and not self.fake:
            chain = [c for c in chain if c[0] == "ollama"] or chain
            res.timings["offline"] = "offline mode: local model"
        elif usage.over_budget() and not self.fake:
            # 3.6: today's credit limit is reached -> free local model only (nothing breaks)
            chain = [c for c in chain if c[0] == "ollama"] or chain
            res.timings["budget"] = "daily credit limit reached: free local model"
        for kind, model in chain:
            t1 = time.perf_counter()
            try:
                if kind == "azure-openai":
                    raw = self._aoai_call(model, text, ev, examples,
                                          max_tokens=1400 if self._mode == "read_all" else 300)
                elif kind == "bedrock":
                    raw = self._bedrock_call(model, text, ev, examples)
                elif kind == "ollama":
                    raw = self._ollama_call(model, text, ev, examples)
                else:
                    raw = self._fake_call(question, lang, ev)
                data = self._parse(raw)
                res.model = model
                res.timings["model_ms"] = round((time.perf_counter() - t1) * 1000, 1)
                break
            except Exception as e:
                errors.append(f"{model}: {' '.join(str(e).split())[:240]}")
                print(f"[brain] {model} failed: {e}", flush=True)
        if data is None:
            res.answer, res.error = FAILED.get("ar_latn" if lang == "ar" else lang, FAILED["en"]), " | ".join(errors)
            res.speech = FAILED["ar"] if lang == "ar" else None
            res.not_sure = True
            return res
        if alt and str(data.get("heard_lang", "")).strip().lower()[:2] == "ar" and lang != "ar":
            # 3.6: the AI decided the Lebanese transcript is what was really said
            lang = res.lang = "ar"
            res.question = alt
            res.timings["heard"] = "Lebanese transcript chosen"
        try:
            conf = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        conf = max(0.0, min(1.0, conf))
        fx = data.get("focus_x")
        res.focus_x = float(fx) if isinstance(fx, (int, float)) and 0 <= fx <= 1 and live is not None else None
        used = data.get("used_images") or []
        answer_text = str(data.get("answer", "")).strip()
        res.misheard = bool(data.get("misheard"))
        # confidence caps: the model is often over-confident, so the laptop limits it with what it can measure
        caps = {"max": 0.95}
        if live is not None and quality.get("brightness", 255) < 45:
            caps["dark"] = 0.4
        elif live is not None and quality.get("sharpness", 999) < 25:
            caps["blurry"] = 0.5
        if used and all(str(u) != "1" for u in used):
            caps["memory only"] = 0.75
        if re.search(REFLECTION, answer_text, flags=re.I):
            caps["reflection"] = 0.5
        if conf > min(caps.values()):
            res.timings["confidence_capped"] = f"{conf:.2f} -> {min(caps.values()):.2f} ({min(caps, key=caps.get)})"
            conf = min(caps.values())
        general = bool(data.get("general"))
        if res.misheard or general:
            conf = max(conf, 0.9)  # "say it again" / general knowledge is not a guess about the surroundings
        if lang == "ar":
            # 3.5: "answer" = Arabizi for the screen, "speech" = Lebanese in Arabic letters for the voice
            speech = str(data.get("speech") or "").strip()
            if has_arabic(answer_text):           # model wrote Arabic letters in "answer": swap
                speech, answer_text = speech or answer_text, to_latn(answer_text)
            speech = lebanize(speech or answer_text)   # last safety net for formal words
            speech = self._fix_arabizi_speech(speech)   # 3.7.1: "7a2i2an" in the voice text was read "seven two"
            speech, _, _, _ = self.enforce(speech, conf, "ar", has_evidence=bool(ev) or general)
            res.speech = speech
            qd = data.get("question_display")
            res.question_display = qd.strip() if isinstance(qd, str) and qd.strip() else None
        res.answer, res.confidence, res.not_sure, res.safety_filtered = self.enforce(
            answer_text, conf, "ar_latn" if lang == "ar" else lang, has_evidence=bool(ev) or general)
        gt = data.get("guide_target")
        if isinstance(gt, str) and gt.strip() and len(gt) < 40:
            res.guide_target = gt.strip().lower()
            gl = data.get("guide_label")
            res.guide_label = gl.strip() if isinstance(gl, str) and gl.strip() else res.guide_target
            for e in ev:  # where it was, from the memory that shows it (for "turn right" when out of view)
                hit = next((b for lab, b in e.bearings.items() if res.guide_target in lab or lab in res.guide_target), None)
                if hit is not None:
                    res.guide_bearing = hit
                    break
        for e in res.evidence:
            e["used"] = any(str(u) == e["label"].split()[-1] for u in used)
        if errors:
            res.error = "fell back: " + " | ".join(errors)
        self.last = {"model": res.model, "ms": res.timings.get("model_ms"), "confidence": round(res.confidence, 2)}
        return res


# ---------------------------------------------------------------- 3.7: early first sentence
PAST = re.compile(
    r"\b(?:where (?:is|are|did|was|were)|did i|have i|had i|earlier|before|ago|last time|remember|seen|saw|"
    r"left (?:my|it|the)|put (?:my|it)|find my|take me (?:back )?to|guide me|lost)\b|"
    r"où (?:est|sont|ai-je)|tout à l'heure|avant|d[oó]nde|antes|hace un rato|wo (?:ist|sind|habe)|vorhin|"
    r"где|раньше|وين|فين|قبل|شفت|تركت|حطّ?يت|نسيت|ضيّ?عت|\b(?:wen|wein|2abel|abel|tarakt|7atet|nsit)\b", re.I)
_CONF_RE = re.compile(r'"confidence"\s*:\s*([0-9.]+)')


def first_sentence(partial_json: str, field: str, min_conf: float = 0.6) -> str | None:
    """From a JSON object still being written: the first complete sentence of `field`, or None.
    Only when "confidence" came first and is high (low confidence answers get "I'm not sure" in front,
    so they wait for the full answer), and never if it contains a 'safe' claim (checked again later)."""
    m = _CONF_RE.search(partial_json)
    if not m:
        return None
    try:
        if float(m.group(1)) < min_conf:
            return None
    except ValueError:
        return None
    k = partial_json.find(f'"{field}"')
    if k < 0 or k < m.start():
        return None
    colon = partial_json.find(":", k + len(field) + 2)
    if colon < 0:
        return None
    q = partial_json.find('"', colon + 1)
    if q < 0 or partial_json[colon + 1:q].strip():
        return None
    out, i, closed = [], q + 1, False
    while i < len(partial_json):
        c = partial_json[i]
        if c == "\\":
            if i + 1 >= len(partial_json):
                break
            nxt = partial_json[i + 1]
            out.append({"n": " ", "t": " ", '"': '"', "\\": "\\", "/": "/"}.get(nxt, nxt))
            i += 2
            continue
        if c == '"':
            closed = True
            break
        out.append(c)
        i += 1
    text = "".join(out)
    # a sentence end must be followed by a space ("3.5 metres" must not stop at "3.")
    mm = re.search(r"^(.{12,}?[.!?؟])\s", text) if not closed else None
    sent = mm.group(1).strip() if mm else (text.strip() if closed else None)
    if not sent or UNSAFE_CLAIMS_ANY.search(sent):
        return None
    return sent


UNSAFE_CLAIMS_ANY = re.compile(r"\b(safe|safely|no danger|nothing in (?:the|your) way|clear path|all clear|"
                               r"s[ûu]r|sans danger|seguro|sicher|безопасн)\b|آمن|أمان|بأمان|amen\b", re.I)
