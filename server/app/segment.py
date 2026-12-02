"""3.7 - SEGMENTATION: what every pixel is (floor, wall, door, stairs, chair...) and the exact outline
of the object we guide to.

Two kinds, for two jobs:

1. SEMANTIC segmentation (one class per pixel) - SegFormer-B0 trained on ADE20K (150 indoor and outdoor
   classes: floor, wall, door, stairs, chair, table, person, sidewalk, road...). Used for SAFETY:
     - walkable = floor / rug / sidewalk / road / grass / path pixels. Everything else in your walking
       corridor that is close (from the depth model) is an obstacle - including a bag lying on the floor,
       which the old "height above the floor" rule missed, and the floor itself is never an obstacle even
       when the phone tilts and the height estimate is wrong.
     - the obstacle gets a real name ("a chair", "a wall", "a glass door") from the pixels that block you.
     - doors and stairs are found pixel by pixel (door crossings for "take me back"; stairs warnings).
   Why SegFormer: a transformer encoder + a tiny all-MLP decoder; the B0 size (3.7 M parameters) runs in
   ~10-20 ms on a laptop GPU, and ADE20K is the scene-parsing dataset with exactly our indoor/outdoor classes.

2. INSTANCE segmentation of the target - SAM (Segment Anything, the small "MobileSAM" version), PROMPTED
   with the detector's box. YOLO-World says "laptop is in this box"; SAM returns the laptop's exact outline.
   The distance is then measured on the laptop's own pixels, not on a box that also contains the desk and
   the wall behind it -> better "about 1 metre" and better "you've arrived".

Both are optional: if a model can't load, Yanwa falls back to the Part 3.6 behaviour and says so in the log.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np

SEG_MODEL = os.getenv("WOL_SEG_MODEL", "nvidia/segformer-b0-finetuned-ade-512-512")
SAM_MODEL = os.getenv("WOL_SAM_MODEL", "mobile_sam.pt")
SEG_SIZE = 384

WALKABLE = {"floor", "road", "sidewalk", "earth", "grass", "rug", "field", "path", "sand", "runway",
            "dirt track", "land"}
ABOVE = {"ceiling", "sky", "light", "chandelier", "sconce", "streetlight", "awning", "canopy"}
DOOR = {"door", "screen door"}
STAIRS = {"stairs", "stairway", "step", "escalator"}
# ADE20K name -> the name Yanwa speaks (keys of guide.OBSTACLE_NAMES)
SPOKEN = {
    "chair": "chair", "armchair": "chair", "swivel chair": "chair", "seat": "chair", "stool": "chair",
    "ottoman": "chair", "table": "table", "desk": "desk", "coffee table": "table", "counter": "counter",
    "countertop": "counter", "kitchen island": "counter", "bar": "counter", "person": "person", "wall": "wall",
    "building": "wall", "door": "door", "screen door": "door", "sofa": "couch", "bed": "couch",   # a café bench is often labelled "bed"
    "cabinet": "cabinet",
    "wardrobe": "cabinet", "chest of drawers": "cabinet", "bookcase": "shelf", "shelf": "shelf",
    "plant": "potted plant", "flower": "potted plant", "tree": "pole", "palm": "pole", "pole": "pole",
    "column": "pillar", "car": "car", "bicycle": "bicycle", "minibike": "bicycle", "bench": "bench",
    "bag": "bag", "box": "bag", "basket": "bag", "ashcan": "trash can", "windowpane": "glass",
    "railing": "railing", "bannister": "railing", "fence": "railing", "stairs": "stairs", "stairway": "stairs",
    "step": "stairs", "escalator": "stairs", "refrigerator": "cabinet", "washer": "cabinet",
}


def _short(name: str) -> str:
    return name.split(",")[0].strip().lower()


class Segmenter:
    """SegFormer-ADE20K. segment(frame, (h, w)) -> int class map at the depth map's size."""

    def __init__(self) -> None:
        self.fake = os.getenv("WOL_FAKE_MODELS") == "1"
        self.enabled = os.getenv("WOL_SEGMENTATION", "1") != "0"
        self.status = "waiting" if self.enabled else "off (WOL_SEGMENTATION=0)"
        self._model = self._proc = None
        self._lock = threading.Lock()
        self.names: list[str] = []
        self.ms = 0.0
        self.walkable = self.above = self.door = self.stairs = np.zeros(0, np.int64)
        self.fake_seg: np.ndarray | None = None

    def load(self) -> None:
        if not self.enabled:
            return
        if self.fake:
            self.names = ["wall", "floor", "door", "stairs", "chair", "person", "ceiling", "table"]
            self._index()
            self.status = "ready (fake)"
            return
        from .loadlock import loading
        try:
            with loading():
                import torch
                from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
                from . import config
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                cache = str(config.MODELS_DIR / "hf")
                self._proc = SegformerImageProcessor.from_pretrained(SEG_MODEL, cache_dir=cache)
                self._model = SegformerForSemanticSegmentation.from_pretrained(
                    SEG_MODEL, cache_dir=cache, dtype=torch.float16 if self.device == "cuda" else torch.float32
                ).to(self.device).eval()
                id2label = self._model.config.id2label
                self.names = [_short(id2label[i]) for i in range(len(id2label))]
            self._index()
            self.status = f"ready ({self.device})"
        except Exception as e:
            self.status = "error: " + str(e).splitlines()[0][:200]
        print(f"[segment] {SEG_MODEL}: {self.status}", flush=True)

    def _index(self) -> None:
        ids = lambda group: np.array([i for i, n in enumerate(self.names) if n in group], np.int64)
        self.walkable, self.above, self.door, self.stairs = ids(WALKABLE), ids(ABOVE), ids(DOOR), ids(STAIRS)

    def ready(self) -> bool:
        return self.status.startswith("ready")

    def segment(self, frame_bgr: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray | None:
        if not self.ready():
            return None
        if self.fake:
            return self.fake_seg if self.fake_seg is not None else np.full(out_hw, 0, np.int64)
        import cv2
        import torch
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (SEG_SIZE, SEG_SIZE))
        rgb = np.ascontiguousarray(small[:, :, ::-1])
        with self._lock, torch.inference_mode():
            inputs = self._proc(images=rgb, return_tensors="pt", do_resize=False)
            inputs = {k: v.to(self.device, self._model.dtype) for k, v in inputs.items()}
            logits = self._model(**inputs).logits                       # (1, 150, S/4, S/4)
            logits = torch.nn.functional.interpolate(logits.float(), size=out_hw, mode="bilinear",
                                                     align_corners=False)
            seg = logits.argmax(1)[0].cpu().numpy()
        self.ms = (time.perf_counter() - t0) * 1000
        return seg

    # ------------------------------------------------------------------ helpers on a class map
    def is_walkable(self, seg: np.ndarray) -> np.ndarray:
        return np.isin(seg, self.walkable)

    def is_above(self, seg: np.ndarray) -> np.ndarray:
        return np.isin(seg, self.above)

    def spoken(self, class_id: int) -> str | None:
        if 0 <= class_id < len(self.names):
            return SPOKEN.get(self.names[class_id])
        return None

    def region(self, seg: np.ndarray, depth: np.ndarray, group: str, min_frac: float = 0.03) -> dict | None:
        """Biggest door/stairs area in the picture -> {"x": centre 0..1, "distance": m, "frac": share of picture}."""
        ids = self.door if group == "door" else self.stairs
        mask = np.isin(seg, ids)
        frac = float(mask.mean()) if mask.size else 0.0
        if frac < min_frac:
            return None
        cols = np.nonzero(mask.any(0))[0]
        rows = np.nonzero(mask.any(1))[0]
        return {"x": float(mask.nonzero()[1].mean() / seg.shape[1]), "distance": float(np.median(depth[mask])),
                "frac": frac, "box": [float(cols.min() / seg.shape[1]), float(rows.min() / seg.shape[0]),
                                      float((cols.max() + 1) / seg.shape[1]), float((rows.max() + 1) / seg.shape[0])]}

    def summary(self) -> dict:
        return {"segmentation": self.status, "seg_ms": round(self.ms)}


class TargetMasker:
    """MobileSAM, prompted with a box -> the object's exact outline."""

    def __init__(self) -> None:
        self.fake = os.getenv("WOL_FAKE_MODELS") == "1"
        self.enabled = os.getenv("WOL_SAM", "1") != "0"
        self.status = "waiting" if self.enabled else "off (WOL_SAM=0)"
        self._model = None
        self._lock = threading.Lock()
        self.ms = 0.0

    def _load(self) -> None:
        if self._model is not None or not self.enabled or self.status.startswith("error"):
            return
        if self.fake:
            self.status = "ready (fake)"
            self._model = "fake"
            return
        from .loadlock import loading
        try:
            with loading():
                from ultralytics import SAM
                self._model = SAM(SAM_MODEL)       # downloads mobile_sam.pt (~40 MB) the first time
            self.status = "ready"
        except Exception as e:
            self.status = "error: " + str(e).splitlines()[0][:200]
        print(f"[segment] SAM {SAM_MODEL}: {self.status}", flush=True)

    def mask(self, frame_bgr: np.ndarray, box_norm: list[float], out_hw: tuple[int, int]) -> np.ndarray | None:
        """box_norm = [x1, y1, x2, y2] in 0..1 -> bool mask at out_hw (the depth map's size), or None."""
        self._load()
        if self._model is None:
            return None
        import cv2
        if self.fake:
            m = np.zeros(out_hw, bool)
            H, W = out_hw
            x1, y1, x2, y2 = box_norm
            m[int(y1 * H):max(int(y1 * H) + 1, int(y2 * H)), int(x1 * W):max(int(x1 * W) + 1, int(x2 * W))] = True
            return m
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        box = [box_norm[0] * w, box_norm[1] * h, box_norm[2] * w, box_norm[3] * h]
        try:
            with self._lock:
                res = self._model(frame_bgr, bboxes=[box], verbose=False)[0]
            if res.masks is None or len(res.masks.data) == 0:
                return None
            m = res.masks.data[0].cpu().numpy().astype(np.uint8)
            m = cv2.resize(m, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            self.ms = (time.perf_counter() - t0) * 1000
            return m if m.any() else None
        except Exception as e:
            print(f"[segment] SAM failed: {e}", flush=True)
            return None


def masks_for_boxes(masker: "TargetMasker", frame_bgr: np.ndarray, boxes_norm: list[list[float]]) -> list:
    """3.8.2: one exact outline per detected object (MobileSAM prompted with every detector box at once),
    for the Timeline. -> list of bool masks at the frame's size (None where SAM found nothing)."""
    masker._load()
    if masker._model is None or not boxes_norm:
        return [None] * len(boxes_norm)
    h, w = frame_bgr.shape[:2]
    if masker.fake:
        return [masker.mask(frame_bgr, b, (h, w)) for b in boxes_norm]
    boxes = [[b[0] * w, b[1] * h, b[2] * w, b[3] * h] for b in boxes_norm]
    try:
        with masker._lock:
            res = masker._model(frame_bgr, bboxes=boxes, verbose=False)[0]
        if res.masks is None:
            return [None] * len(boxes_norm)
        import cv2
        out = []
        for i in range(len(boxes_norm)):
            if i >= len(res.masks.data):
                out.append(None)
                continue
            m = res.masks.data[i].cpu().numpy().astype(np.uint8)
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            out.append(m if m.any() else None)
        return out
    except Exception as e:
        print(f"[segment] SAM (timeline) failed: {e}", flush=True)
        return [None] * len(boxes_norm)
