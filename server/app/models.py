"""The "understanding" models, loaded once on the GPU and shared by the whole server.

  OCR        EasyOCR, two recognisers on the SAME text boxes: the Latin model (generation 2:
             English, French, Spanish with all accents) and the Arabic model (generation 1). Asked for ["ar","en"] together, EasyOCR would
             use only the older Arabic model for everything - it misreads English and writes
             digits as Arabic-Indic numerals (5 -> ٥, 8 -> ٨). So each box is read by both and
             the script that fits wins ("script arbitration").
  Objects    YOLO-World v2 (open vocabulary): we *name* the objects we care about —
             "door", "stairs", "exit sign"... — no retraining. Standard YOLO (COCO) has no "door".
  Meaning    open_clip xlm-roberta-base-ViT-B-32: one model whose text side understands
             ~100 languages (Arabic, French, Spanish...) and whose image side lives in the
             same 512-number space, so "مخرج", "sortie" and "exit" land near the same photos.

Models load in a background thread (takes ~20-60 s the first time, downloads ~1.5 GB once).
If one fails, the others still work and the dashboard shows the reason.
Set WOL_FAKE_MODELS=1 to use tiny fake models (for testing without a GPU / downloads).
"""
from __future__ import annotations

from .loadlock import fix_default_dtype, loading
import hashlib
import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import config

# What the detector looks for. Phrases are allowed (it's open-vocabulary).
VOCABULARY = [
    # getting around (warnings)
    "person", "door", "doorway", "stairs", "escalator", "elevator", "ramp", "handrail", "window",
    "exit sign", "sign", "wet floor sign", "fire extinguisher", "pillar",
    # outdoors
    "car", "bus", "truck", "motorcycle", "bicycle", "scooter", "traffic light", "crosswalk",
    "stop sign", "trash can", "bench", "tree", "pole",
    # furniture and rooms
    "chair", "table", "desk", "couch", "bed", "shelf", "cabinet", "refrigerator", "sink",
    "toilet", "mirror", "potted plant", "clock", "television",
    # devices
    "laptop", "computer monitor", "keyboard", "computer mouse", "cell phone",
    "laptop charger", "cable", "power outlet", "light switch", "remote control", "headphones",
    # everyday things
    "book", "paper", "pen", "bottle", "cup", "plate", "backpack", "handbag", "wallet", "keys",
    "glasses", "umbrella", "box", "shoe",
    # money (feature 9) and football (feature 12)
    "banknote", "coin", "football", "scarf", "football jersey", "flag", "banner",
    # animals
    "dog", "cat",
]


# 3.8.3: the things people ask Yanwa to FIND are small and personal, and with 72 words at once the detector
# gives them low scores (the laptop half under a blanket: never above 0.3, so never saved, never outlined).
# These words are kept from a lower score; everything else keeps the normal bar.
PERSONAL = {"laptop", "cell phone", "keys", "wallet", "glasses", "backpack", "handbag", "remote control",
            "headphones", "bottle", "cup", "book", "keyboard", "computer mouse", "umbrella", "shoe"}
PERSONAL_MIN_CONF = 0.15


def keep_detection(label: str, conf: float, min_conf: float) -> bool:
    return conf >= (min(min_conf, PERSONAL_MIN_CONF) if label in PERSONAL else min_conf)


@dataclass
class TextBox:
    text: str
    conf: float
    box: list[float]  # x1, y1, x2, y2 normalised 0..1
    lang: str = "latin"  # which recogniser won: "latin" (English/French/Spanish) or "ar"


# Arabic-Indic (٠-٩) and Persian (۰-۹) digits -> 0-9, so "330" is searchable however it was read
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _arabic_letters(s: str) -> int:
    return sum(1 for c in s if "\u0621" <= c <= "\u064A" or "\u0671" <= c <= "\u06D3")


@dataclass
class Detection:
    label: str
    conf: float
    box: list[float]  # x1, y1, x2, y2 normalised 0..1


class ModelHub:
    def __init__(self):
        self.fake = os.getenv("WOL_FAKE_MODELS") == "1"
        self.device = "cpu"
        self.status: dict[str, str] = {"ocr": "waiting", "detector": "waiting", "embedder": "waiting"}
        self.load_seconds: dict[str, float] = {}
        self.ready = threading.Event()  # set once every model has *tried* to load
        self._ocr = None      # Latin reader: text detector (CRAFT) + EN/FR/ES recogniser
        self._ocr_ar = None   # Arabic recogniser only (re-uses the boxes found above)
        self._det = None
        self._clip = None
        self._clip_pre = None
        self._clip_tok = None
        self._locks = {k: threading.Lock() for k in self.status}

    # ------------------------------------------------------------------ loading
    def load_in_background(self) -> None:
        threading.Thread(target=self._load_all, daemon=True, name="model-loader").start()

    def _load_all(self) -> None:
        if self.fake:
            self.device = "fake"
            self.status = {k: "ready (fake)" for k in self.status}
            self.ready.set()
            return
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception as e:  # torch missing
            self.status = {k: f"error: PyTorch not installed ({e})" for k in self.status}
            self.ready.set()
            return
        for name, loader in (("embedder", self._load_clip), ("detector", self._load_detector), ("ocr", self._load_ocr)):
            self.status[name] = "loading"
            t0 = time.time()
            try:
                with loading():  # one model load at a time (see loadlock.py)
                    loader()
                self.load_seconds[name] = round(time.time() - t0, 1)
                self.status[name] = f"ready ({self.device})"
            except Exception as e:
                self.status[name] = f"error: {str(e).splitlines()[0][:200]}"
                print(f"[models] {name} failed to load: {e}", flush=True)
        print(f"[models] {self.status}", flush=True)
        self.ready.set()

    def _load_ocr(self) -> None:
        import easyocr
        store = config.MODELS_DIR / "easyocr"
        store.mkdir(parents=True, exist_ok=True)
        gpu = self.device == "cuda"
        # English + French + Spanish -> EasyOCR's second-generation LATIN model (latin_g2), which has
        # every accented letter (é è ç à ñ á ...). English alone would load english_g2, which has none.
        self._ocr = easyocr.Reader(["en", "fr", "es"], gpu=gpu, model_storage_directory=str(store), verbose=False)
        self._ocr_ar = easyocr.Reader(["ar"], gpu=gpu, model_storage_directory=str(store),
                                      detector=False, verbose=False)

    def _load_detector(self) -> None:
        from ultralytics import YOLO
        model = YOLO("yolov8s-worldv2.pt")  # downloaded on first use (~25 MB)
        model.set_classes(VOCABULARY)        # CLIP turns the words into detector weights, once
        if self.device == "cuda":
            model.to("cuda")
        self._det = model

    def _load_clip(self) -> None:
        import open_clip
        import torch
        name = "xlm-roberta-base-ViT-B-32"
        model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained="laion5b_s13b_b90k")
        model.eval().to(self.device)
        self._clip, self._clip_pre, self._clip_tok = model, preprocess, open_clip.get_tokenizer(name)
        self._torch = torch

    # ------------------------------------------------------------------ helpers
    def is_ready(self, name: str) -> bool:
        return self.status.get(name, "").startswith("ready")

    def summary(self) -> dict:
        return {"device": self.device, "status": self.status, "load_seconds": self.load_seconds,
                "vocabulary_size": len(VOCABULARY)}

    # ------------------------------------------------------------------ OCR
    def read_text(self, img_bgr: np.ndarray) -> list[TextBox]:
        """1) find text boxes once, 2) drop boxes too small to read, 3) read every box with the
        Latin (EN/FR/ES) AND the Arabic recogniser, 4) per box keep the one whose script fits."""
        if not self.is_ready("ocr"):
            return []
        if self.fake:
            return _fake_ocr(img_bgr)
        h, w = img_bgr.shape[:2]
        min_h = max(12, int(0.012 * max(h, w)))       # text shorter than this is unreadable noise
        grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        with self._locks["ocr"]:
            horiz, free = self._ocr.detect(img_bgr, min_size=min_h, text_threshold=0.7, canvas_size=1600)
            horiz = [b for b in horiz[0] if b[3] - b[2] >= min_h]           # [x1, x2, y1, y2]
            free = [p for p in free[0] if max(q[1] for q in p) - min(q[1] for q in p) >= min_h]
            if not horiz and not free:
                return []
            res_en = self._ocr.recognize(grey, horiz, free, detail=1, paragraph=False, reformat=False)
            res_ar = self._ocr_ar.recognize(grey, horiz, free, detail=1, paragraph=False, reformat=False)

        def key(points):
            return tuple(int(round(v)) for p in points for v in p)

        arabic = {key(p): (str(t).strip(), float(c)) for p, t, c in res_ar}
        out = []
        for points, text, conf in res_en:
            text, conf, lang = str(text).strip(), float(conf), "latin"
            a_text, a_conf = arabic.get(key(points), ("", 0.0))
            letters = _arabic_letters(a_text)
            alnum = sum(ch.isalnum() for ch in a_text) or 1
            # Arabic wins only if it really produced Arabic letters, mostly, with decent confidence
            if letters >= 2 and letters >= 0.6 * alnum and a_conf >= max(0.3, 0.7 * conf):
                text, conf, lang = a_text, a_conf, "ar"
            text = text.translate(_DIGITS)
            useful = sum(ch.isalnum() for ch in text)
            if conf < 0.35 or useful < 2:
                continue
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            out.append(TextBox(text, round(conf, 3),
                               [min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h], lang))
        out.sort(key=lambda t: (round(t.box[1], 2), t.box[0]))  # reading order: top to bottom
        return out

    # ------------------------------------------------------------------ objects
    def detect(self, img_bgr: np.ndarray, min_conf: float = 0.25) -> list[Detection]:
        if not self.is_ready("detector"):
            return []
        fix_default_dtype()
        if self.fake:
            return _fake_detect(img_bgr)
        with self._locks["detector"]:
            # agnostic_nms: one label per object (a charger isn't also reported as a "box")
            res = self._det.predict(img_bgr, conf=min(min_conf, PERSONAL_MIN_CONF), iou=0.5, imgsz=640,
                                    verbose=False, agnostic_nms=True, device=0 if self.device == "cuda" else "cpu")[0]
        names = res.names
        out = []
        boxes = res.boxes
        for xyxyn, cls, conf in zip(boxes.xyxyn.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()):
            label = names[int(cls)] if isinstance(names, (dict, list)) else str(int(cls))
            if not keep_detection(str(label), float(conf), min_conf):
                continue
            out.append(Detection(str(label), round(float(conf), 3), [round(float(v), 4) for v in xyxyn]))
        out.sort(key=lambda d: -d.conf)
        return out

    # ------------------------------------------------------------------ embeddings
    def embed_image(self, img_bgr: np.ndarray) -> np.ndarray | None:
        if not self.is_ready("embedder"):
            return None
        fix_default_dtype()
        if self.fake:
            return _fake_image_embedding(img_bgr)
        from PIL import Image
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        with self._locks["embedder"], self._torch.inference_mode():
            x = self._clip_pre(pil).unsqueeze(0).to(self.device)
            v = self._clip.encode_image(x, normalize=True)
        return v[0].float().cpu().numpy()

    def embed_text(self, text: str) -> np.ndarray | None:
        if not self.is_ready("embedder"):
            return None
        if self.fake:
            return _fake_text_embedding(text)
        with self._locks["embedder"], self._torch.inference_mode():
            tokens = self._clip_tok([text]).to(self.device)
            v = self._clip.encode_text(tokens, normalize=True)
        return v[0].float().cpu().numpy()


# ---------------------------------------------------------------------- fake models (tests only)
def _unit(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


_PROJ = np.random.default_rng(42).normal(size=(96, 512)).astype(np.float32)


def _fake_image_embedding(img: np.ndarray) -> np.ndarray:
    from .imaging import hsv_histogram, small_copy
    return _unit(hsv_histogram(small_copy(img)) @ _PROJ)


def _fake_text_embedding(text: str) -> np.ndarray:
    seed = int(hashlib.md5(text.lower().encode()).hexdigest()[:8], 16)
    return _unit(np.random.default_rng(seed).normal(size=512))


def _fake_ocr(img: np.ndarray) -> list[TextBox]:
    b, g, r = (float(c) for c in img.reshape(-1, 3).mean(axis=0))
    if r > g + 25 and r > b + 25:
        return [TextBox("EXIT", 0.91, [0.3, 0.4, 0.7, 0.5]), TextBox("مخرج", 0.82, [0.3, 0.52, 0.7, 0.6], "ar")]
    if g > r + 15:
        return [TextBox("Room 204", 0.77, [0.1, 0.1, 0.4, 0.18])]
    return []


def _fake_detect(img: np.ndarray) -> list[Detection]:
    mean = float(img.mean())
    dets = [Detection("door", 0.71, [0.35, 0.15, 0.65, 0.95])] if mean > 100 else []
    if img.std() > 60:
        dets.append(Detection("sign", 0.55, [0.1, 0.1, 0.4, 0.3]))
    return dets
