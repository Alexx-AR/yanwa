"""3.7 - remembering the faces of people who CONSENTED, so Yanwa can say who is with you and guide you
to them ("Yanwa, who is with me?" -> "Rami is in front of you, about 2 metres, a little to the left").

The project rule was "no face recognition"; what it means is no recognition WITHOUT CONSENT. So:
  - CONSENT COMES FROM THE PERSON THEMSELF, on camera and out loud. The blind user says "Yanwa, remember
    my friend's face". Yanwa answers: "Ask your friend to look at the phone and say: I agree that Yanwa
    remembers my face, my name is ...". Within 40 s, Yanwa must HEAR that sentence (with a name) AND SEE
    exactly one face, close to the camera, at the same moment. If the voice lock knows the owner's voice
    and it's the owner speaking, it is refused: nobody can consent for someone else.
  - What is stored: a 128-number face "embedding" (SFace) per sample + the name + the consent sentence and
    time - never a photo. In data/faces.json, on the laptop only. Unknown faces are compared and forgotten
    at once; frames are still pixelated before storage and before anything goes to the cloud.
  - Withdrawal at any time: "Yanwa, forget Rami's face", or the dashboard's delete button.

Models: YuNet (face detection, already used for pixelation) + SFace (OpenCV Zoo face recognition, 37 MB
ONNX, runs on the CPU in ~10 ms). Cosine similarity >= 0.40 = same person (SFace's paper threshold 0.363,
a little stricter here).
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import config

SFACE_FILE = "face_recognition_sface_2021dec.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/" + SFACE_FILE
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
MATCH = 0.40
PATH = config.DATA_DIR / "faces.json"
CONSENT_WINDOW_S = 40

CONSENT_RE = re.compile(
    r"\b(?:i (?:agree|consent|accept)|i give (?:my )?(?:consent|permission)|j'accepte|je suis d'accord|"
    r"je donne mon (?:accord|consentement)|acepto|estoy de acuerdo|doy mi consentimiento|ich bin einverstanden|"
    r"ich stimme zu|я согласен|я согласна|согласен|согласна)\b|موافق|موافقة|بوافق|بقبل|بسمح|"
    r"\b(?:mwafe2|mwef2a|b2bal|bisma7)\b", re.I)
NAME_RE = re.compile(
    r"(?:my name is|i am|i'm|call me|je m'appelle|mon nom est|me llamo|mi nombre es|ich hei(?:ß|ss)e|"
    r"mein name ist|меня зовут|اسمي|إسمي|أنا اسمي|esme|ismi|ana esme)\s+([^\s,.!?؟،]+(?:\s+[^\s,.!?؟،]+)?)",
    re.I)
ASK_ENROLL_RE = re.compile(
    r"(?:remember|save|learn|store)\s+(?:the\s+)?(?:face|faces)|(?:remember|save|learn)\s+(?:my\s+)?\w+'?s?\s+face|"
    r"(?:m[ée]morise|retiens|enregistre)\s+(?:le\s+)?visage|(?:recuerda|guarda)\s+(?:la\s+)?cara|"
    r"merk\s+dir\s+(?:das\s+)?gesicht|запомни\s+лицо|احفظ\s+(?:وج|وش)|تذكّ?ر\s+(?:وج|وش)|"
    r"\b(?:ehfaz|i7faz)\s+(?:wej|wesh)", re.I)
FORGET_RE = re.compile(r"(?:forget|delete|remove)\s+(?P<a>.+?)'?s?\s+face|(?:oublie|efface)\s+le\s+visage\s+de\s+(?P<b>.+)|"
                       r"olvida\s+la\s+cara\s+de\s+(?P<c>.+)|vergiss\s+(?:das\s+)?gesicht\s+von\s+(?P<d>.+)|"
                       r"забудь\s+лицо\s+(?P<e>.+)|انسى\s+(?:وج|وش)\w*\s+(?P<f>.+)", re.I)
WHO_RE = re.compile(r"who(?:'s| is| are)? (?:with me|here|around|in front of me|next to me|near me)|"
                    r"qui est (?:avec moi|l[àa]|devant moi)|qui(?:en)? est[aá] (?:conmigo|aqu[ií]|delante)|"
                    r"wer ist (?:bei mir|hier|vor mir)|кто (?:со мной|здесь|рядом|передо мной)|"
                    r"مين (?:معي|معي هون|حدّ?ي|قدّ?امي|هون)|\bmin (?:ma3e|ma3i|hon|2eddeme)\b", re.I)

TEXT = {
    "ask": {"en": "OK. Point the camera at your friend. Friend, please look at the phone and say: I agree that "
                  "Yanwa remembers my face, my name is, and your name.",
            "ar": "ماشي. وجّه الكاميرا عَ رفيقك. يا رفيقو، طلّع بالتلفون وقول: أنا موافق إنو Yanwa يتذكّر وجّي، "
                  "واسمي، وقول اسمك.",
            "fr": "D'accord. Dirige la caméra vers ton ami. L'ami, regarde le téléphone et dis : j'accepte que Yanwa "
                  "retienne mon visage, je m'appelle, puis ton prénom.",
            "es": "Vale. Apunta la cámara a tu amigo. Amigo, mira el teléfono y di: acepto que Yanwa recuerde mi "
                  "cara, me llamo, y tu nombre.",
            "de": "OK. Richte die Kamera auf deinen Freund. Bitte schau aufs Handy und sag: Ich bin einverstanden, "
                  "dass Yanwa sich mein Gesicht merkt, ich heiße, und deinen Namen.",
            "ru": "Хорошо. Направь камеру на друга. Друг, посмотри на телефон и скажи: я согласен, чтобы Янва "
                  "запомнила моё лицо, меня зовут, и своё имя."},
    "ask_self": {"en": "OK. Hold the phone in front of your face and say: I agree that Yanwa remembers my face, my name is, "
                       "and your name.",
                 "ar": "ماشي. حطّ التلفون قدّام وجّك وقول: أنا موافق إنو Yanwa يتذكّر وجّي، واسمي، وقول اسمك.",
                 "fr": "D'accord. Tiens le téléphone devant ton visage et dis : j'accepte que Yanwa retienne mon visage, "
                       "je m'appelle, puis ton prénom.",
                 "es": "Vale. Pon el teléfono delante de tu cara y di: acepto que Yanwa recuerde mi cara, me llamo, y tu nombre.",
                 "de": "OK. Halte das Handy vor dein Gesicht und sag: Ich bin einverstanden, dass Yanwa sich mein Gesicht "
                       "merkt, ich heiße, und deinen Namen.",
                 "ru": "Хорошо. Держи телефон перед лицом и скажи: я согласен, чтобы Янва запомнила моё лицо, меня зовут, "
                       "и своё имя."},
    "saved": {"en": "Thank you, {name}. I'll remember your face. You can ask me to forget it at any time.",
              "ar": "شكراً {name}. رح إتذكّر وجّك. فيك تطلب مني إنساه إيمتى ما بدّك.",
              "fr": "Merci, {name}. Je retiens ton visage. Tu peux me demander de l'oublier à tout moment.",
              "es": "Gracias, {name}. Recordaré tu cara. Puedes pedirme que la olvide cuando quieras.",
              "de": "Danke, {name}. Ich merke mir dein Gesicht. Du kannst jederzeit sagen, dass ich es vergessen soll.",
              "ru": "Спасибо, {name}. Я запомню твоё лицо. Ты можешь в любой момент попросить забыть его."},
    "no_face": {"en": "I heard the consent, but I need to see exactly one face, close to the camera. Please try again.",
                "ar": "سمعت الموافقة، بس لازم شوف وجّ واحد بس، قريب من الكاميرا. جرّبوا كمان مرّة.",
                "fr": "J'ai entendu l'accord, mais je dois voir un seul visage, près de la caméra. Réessayez.",
                "es": "Oí el consentimiento, pero necesito ver una sola cara, cerca de la cámara. Intentadlo otra vez.",
                "de": "Ich habe die Zustimmung gehört, sehe aber nicht genau ein Gesicht nah an der Kamera. Bitte noch einmal.",
                "ru": "Я услышала согласие, но мне нужно видеть ровно одно лицо рядом с камерой. Попробуйте ещё раз."},
    "owner": {"en": "That was your own voice. The consent has to come from your friend.",
              "ar": "هيدا كان صوتك إنت. لازم الموافقة تجي من رفيقك.",
              "fr": "C'était ta propre voix. L'accord doit venir de ton ami.",
              "es": "Esa era tu voz. El consentimiento tiene que darlo tu amigo.",
              "de": "Das war deine eigene Stimme. Die Zustimmung muss von deinem Freund kommen.",
              "ru": "Это был твой голос. Согласие должен дать сам друг."},
    "forgot": {"en": "Done, I forgot {name}'s face.", "ar": "تمام، نسيت وجّ {name}.", "fr": "C'est fait, j'ai oublié le visage de {name}.",
               "es": "Hecho, olvidé la cara de {name}.", "de": "Erledigt, ich habe das Gesicht von {name} vergessen.",
               "ru": "Готово, я забыла лицо: {name}."},
    "unknown_name": {"en": "I don't have a face saved for {name}.", "ar": "ما عندي وجّ محفوظ لـ{name}.",
                     "fr": "Je n'ai pas de visage enregistré pour {name}.", "es": "No tengo guardada la cara de {name}.",
                     "de": "Ich habe kein Gesicht für {name} gespeichert.", "ru": "У меня нет сохранённого лица: {name}."},
    "nobody": {"en": "I don't see anyone I know right now.", "ar": "ما عم شوف حدا بعرفو هلّق.",
               "fr": "Je ne vois personne que je connais pour l'instant.", "es": "Ahora no veo a nadie que conozca.",
               "de": "Ich sehe gerade niemanden, den ich kenne.", "ru": "Сейчас я не вижу никого из знакомых."},
    "unknown_people": {"en": "{n} person I don't know.", "ar": "{n} حدا ما بعرفو.", "fr": "{n} personne que je ne connais pas.",
                       "es": "{n} persona que no conozco.", "de": "{n} Person, die ich nicht kenne.", "ru": "незнакомых: {n}."},
}
WHERE = {"en": "{name} is {side}, about {d}.", "ar": "{name} {side}، شي {d}.", "fr": "{name} est {side}, à environ {d}.",
         "es": "{name} está {side}, a unos {d}.", "de": "{name} ist {side}, etwa {d}.", "ru": "{name} {side}, примерно {d}."}


def _side(x: float, lang: str) -> str:
    from .intents import SIDE
    key = "left" if x < 0.4 else "right" if x > 0.6 else "ahead"
    return SIDE[key].get(lang, SIDE[key]["en"])


class FaceBook:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.people: dict[str, dict] = {}
        try:
            self.people = json.loads(PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        self._det = self._rec = None
        self.status = "waiting"
        self.seen: dict[str, dict] = {}          # name -> {"ts", "x", "box", "distance"}
        self.unknown = (0.0, 0)                  # (ts, how many unknown faces)
        self.waiting_until = 0.0                 # consent window open until
        self.wait_lang = "en"
        self.self_mode = False                   # "remember MY face": the owner consents for themself

    # ------------------------------------------------------------------ models
    def _load(self) -> bool:
        if self._rec is not None:
            return True
        if self.status.startswith("error"):
            return False
        try:
            import cv2
            models = Path(config.MODELS_DIR)
            sface = models / SFACE_FILE
            if not sface.exists():
                print("[faces] downloading SFace (37 MB, once)…", flush=True)
                urllib.request.urlretrieve(SFACE_URL, sface)
            self._det = cv2.FaceDetectorYN.create(str(models / YUNET_FILE), "", (320, 320), 0.7, 0.3, 20)
            self._rec = cv2.FaceRecognizerSF.create(str(sface), "")
            self.status = "ready"
        except Exception as e:
            self.status = "error: " + str(e).splitlines()[0][:160]
        print(f"[faces] {self.status}", flush=True)
        return self._rec is not None

    def embed_all(self, frame) -> list[tuple[np.ndarray, list[float]]]:
        """-> [(embedding, box 0..1)] for every face in the frame (nothing is stored here)."""
        if not self._load():
            return []
        import cv2
        h, w = frame.shape[:2]
        scale = 640 / max(h, w)
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        self._det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self._det.detect(small)
        out = []
        for f in (faces if faces is not None else []):
            aligned = self._rec.alignCrop(small, f)
            emb = self._rec.feature(aligned).flatten().astype(np.float32)
            emb /= (np.linalg.norm(emb) + 1e-9)
            x, y, fw, fh = f[:4]
            out.append((emb, [x / small.shape[1], y / small.shape[0], (x + fw) / small.shape[1], (y + fh) / small.shape[0]]))
        return out

    # ------------------------------------------------------------------ watching (called ~1x per second)
    def watch(self, frame, depth=None) -> None:
        if not self.people:
            return
        faces = self.embed_all(frame)
        now = time.time()
        unknown = 0
        for emb, box in faces:
            name, score = self._match(emb)
            if name is None:
                unknown += 1
                continue
            dist = None
            if depth is not None:
                H, W = depth.shape
                x1, y1, x2, y2 = box
                patch = depth[int(y1 * H):max(int(y1 * H) + 1, int(y2 * H)), int(x1 * W):max(int(x1 * W) + 1, int(x2 * W))]
                dist = float(np.median(patch)) if patch.size else None
            self.seen[name] = {"ts": now, "x": (box[0] + box[2]) / 2, "box": box, "distance": dist, "score": score}
        self.unknown = (now, unknown)

    def _match(self, emb: np.ndarray) -> tuple[str | None, float]:
        best, best_s = None, MATCH
        with self._lock:
            for name, p in self.people.items():
                s = float(np.max(np.asarray(p["emb"], np.float32) @ emb))
                if s >= best_s:
                    best, best_s = name, s
        return best, best_s

    # ------------------------------------------------------------------ consent + enrolment
    def open_consent(self, lang: str, self_mode: bool = False) -> str:
        self.waiting_until = time.time() + CONSENT_WINDOW_S
        self.wait_lang = lang
        self.self_mode = self_mode
        key = "ask_self" if self_mode else "ask"
        return TEXT[key].get(lang, TEXT[key]["en"])

    def consent_heard(self, text: str, is_owner: bool | None, grab_frames) -> str | None:
        """While the window is open: a consent sentence with a name -> enrol. Returns what Yanwa should say,
        or None if this sentence is not a consent (it then goes on as usual)."""
        if time.time() > self.waiting_until or not CONSENT_RE.search(text):
            return None
        return self.enroll(text, self.wait_lang, is_owner, grab_frames, allow_owner=self.self_mode)

    def enroll(self, text: str, L: str, is_owner: bool | None, grab_frames, allow_owner: bool) -> str | None:
        """The consent sentence (with a name) was heard: save the ONE face in view. The owner's own voice
        is accepted only for their own face ("remember my face"), never for a friend's."""
        m = NAME_RE.search(text)
        if not m:
            return None
        if is_owner is True and not allow_owner:
            return TEXT["owner"].get(L, TEXT["owner"]["en"])
        name = m.group(1).strip().strip(".").title()
        samples = []
        for frame in grab_frames(5, 0.35):
            faces = self.embed_all(frame)
            big = [(e, b) for e, b in faces if (b[2] - b[0]) >= 0.12]
            if len(big) == 1:
                samples.append(big[0][0])
        if len(samples) < 3:
            return TEXT["no_face"].get(L, TEXT["no_face"]["en"])
        with self._lock:
            self.people[name] = {"emb": [s.round(5).tolist() for s in samples], "consent": text.strip(),
                                 "consent_at": time.strftime("%Y-%m-%d %H:%M:%S"), "lang": L}
        self._save()
        self.waiting_until = 0.0
        print(f"[faces] saved {name} with consent: \"{text.strip()}\" ({len(samples)} samples)", flush=True)
        return TEXT["saved"].get(L, TEXT["saved"]["en"]).format(name=name)

    def forget(self, name: str) -> str | None:
        with self._lock:
            key = next((k for k in self.people if k.lower() == name.strip().lower()), None)
            if key:
                self.people.pop(key)
                self.seen.pop(key, None)
        if key:
            self._save()
        return key

    def _save(self) -> None:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            PATH.write_text(json.dumps(self.people), encoding="utf-8")

    # ------------------------------------------------------------------ answers
    def who(self, lang: str) -> str:
        from .safety import metres
        now = time.time()
        parts = []
        for name, s in sorted(self.seen.items(), key=lambda kv: -kv[1]["ts"]):
            if now - s["ts"] > 6:
                continue
            parts.append(WHERE.get(lang, WHERE["en"]).format(
                name=name, side=_side(s["x"], lang), d=metres(s["distance"], lang) if s["distance"] else "?"))
        ts, n = self.unknown
        if not parts:
            text = TEXT["nobody"].get(lang, TEXT["nobody"]["en"])
        else:
            text = " ".join(parts)
        if now - ts < 6 and n:
            text += " " + TEXT["unknown_people"].get(lang, TEXT["unknown_people"]["en"]).format(n=n)
        return text

    def summary(self) -> dict:
        now = time.time()
        return {"faces": self.status, "people": [{"name": k, "consent_at": v.get("consent_at"),
                                                   "consent": v.get("consent")} for k, v in self.people.items()],
                "seen_now": [k for k, v in self.seen.items() if now - v["ts"] < 6],
                "consent_window_open": now < self.waiting_until}


facebook = FaceBook()
