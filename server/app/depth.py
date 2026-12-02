"""3.3 - how far things are, in METRES, from one camera picture (monocular depth estimation).

Model: Depth Anything V2 Small, fine-tuned for INDOOR METRIC depth (Hypersim). 24.8 M parameters,
~15-25 ms per frame on the laptop GPU. It looks at one picture and predicts, for every pixel, the
distance in metres - the way we judge distance with one eye closed (sizes, perspective, shading).

What we do with the depth map (classic image processing on top of a neural network):
  1. FLOOR REMOVAL - the floor in front of your feet is close but is not an obstacle. Knowing how
     high the phone is (~1.3 m) and how much it points down (pitch, from the phone's motion
     sensor), we compute for every image row how far away the floor WOULD be. Pixels nearer than
     that are something standing on the floor = an obstacle. Pixels above head height are ignored.
  2. COLUMNS - the picture is cut into vertical strips; for each strip, the nearest obstacle
     (10th percentile, to ignore a few noisy pixels) = how far you could walk in that direction.
  3. Each strip has a compass direction (phone heading + its angle in the picture), so the
     navigator can build a 360-degree map of free space as you look around (see navmap.py).
"""
from __future__ import annotations

import math
import os
import threading
import time

import numpy as np

MODEL_ID = os.getenv("WOL_DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
CAMERA_HEIGHT_M = float(os.getenv("WOL_CAMERA_HEIGHT_M", "1.3"))  # phone held at chest height
HEAD_HEIGHT_M = 2.0
COLUMNS = 9


def fov(width: int, height: int) -> tuple[float, float]:
    """(horizontal, vertical) field of view in degrees of the iPhone main camera video.
    Landscape 16:9 video is ~65 x 39 degrees; held upright (portrait) the two swap."""
    return (39.0, 65.0) if height > width else (65.0, 39.0)


class DepthEstimator:
    def __init__(self) -> None:
        self.fake = os.getenv("WOL_FAKE_MODELS") == "1"
        self.status = "waiting"
        self._model = self._proc = None
        self._lock = threading.Lock()
        self.ms = 0.0
        self.fake_depth: np.ndarray | None = None  # tests can put a scene here

    def load(self) -> None:
        if self.fake:
            self.status = "ready (fake)"
            return
        from .loadlock import loading
        try:
            with loading():  # one model load at a time (see loadlock.py)
                import torch
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation
                from . import config
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                cache = str(config.MODELS_DIR / "hf")
                self._proc = AutoImageProcessor.from_pretrained(MODEL_ID, cache_dir=cache)
                self._model = AutoModelForDepthEstimation.from_pretrained(
                    MODEL_ID, cache_dir=cache, dtype=torch.float16 if self.device == "cuda" else torch.float32
                ).to(self.device).eval()
            self.status = f"ready ({self.device})"
        except Exception as e:
            self.status = "error: " + str(e).splitlines()[0][:200]
        print(f"[depth] {MODEL_ID}: {self.status}", flush=True)

    def ready(self) -> bool:
        return self.status.startswith("ready")

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """-> depth map in metres, about 96 pixels wide (enough for obstacles, fast to analyse)."""
        if not self.ready():
            return None
        h, w = frame_bgr.shape[:2]
        out_w = 96
        out_h = max(8, round(out_w * h / w))
        if self.fake:
            if self.fake_depth is not None:
                return self.fake_depth
            return np.full((out_h, out_w), 4.0, np.float32)
        import cv2
        import torch
        t0 = time.perf_counter()
        small = cv2.resize(frame_bgr, (392, round(392 * h / w)) if w < h else (round(392 * w / h), 392))
        rgb = np.ascontiguousarray(small[:, :, ::-1])  # 3.5.2: a reversed view can't become a tensor
        with self._lock, torch.inference_mode():
            inputs = self._proc(images=rgb, return_tensors="pt", size={"height": 392, "width": 392})
            inputs = {k: v.to(self.device, self._model.dtype) for k, v in inputs.items()}
            pred = self._model(**inputs).predicted_depth          # (1, H', W') metres
            pred = torch.nn.functional.interpolate(pred[:, None].float(), size=(out_h, out_w),
                                                   mode="bilinear", align_corners=False)[0, 0]
        self.ms = (time.perf_counter() - t0) * 1000
        return pred.cpu().numpy()


def obstacles(depth: np.ndarray, pitch_deg: float | None, hfov: float, vfov: float, seg: np.ndarray | None = None,
              segm=None, labels_out: dict | None = None) -> list[tuple[float, float | None, float]]:
    """-> per column: (angle from the picture's centre in degrees (+ = right),
                       nearest obstacle in metres along the ground or None,
                       how far that column was actually visible in metres).

    3.6 fix: rows that look almost straight down (more than 80 degrees below the horizon) are
    dropped. With the phone tilted down 60-85 degrees, the bottom rows looked BEHIND the vertical,
    cos() became negative and Yanwa said "something in front of you, about -40 centimetres".
    Anything closer than 25 cm along the ground is the person's own hand/feet, not an obstacle."""
    H, W = depth.shape
    pitch = 10.0 if pitch_deg is None else float(pitch_deg)       # degrees the camera points down
    rows = (np.arange(H) + 0.5) / H - 0.5                          # -0.5 (top) .. 0.5 (bottom)
    a_v = rows * vfov                                              # angle below the optical axis
    below_deg = pitch + a_v                                        # angle below the horizon, per row
    valid_row = (below_deg < 80.0)[:, None]
    below = np.radians(np.clip(below_deg, -89.0, 80.0))
    cos_av = np.cos(np.radians(a_v))[:, None]
    ray = depth / cos_av                                           # distance along each pixel's ray
    ground = np.maximum(ray * np.cos(below)[:, None], 0.0)         # horizontal distance, never negative
    height = CAMERA_HEIGHT_M - ray * np.sin(below)[:, None]        # height of that point above the floor
    # where the floor would be for each row (rows looking down only)
    with np.errstate(divide="ignore", invalid="ignore"):
        floor_ray = np.where(below > np.radians(2), CAMERA_HEIGHT_M / np.sin(below), np.inf)[:, None]
    if seg is not None and segm is not None and seg.shape == depth.shape:
        # 3.7: SEGMENTATION decides what is floor. Floor/rug/sidewalk pixels are never obstacles (even when
        # the tilt is wrong); anything else that is close and below head height is - even a bag lying on
        # the floor (height down to 4 cm), which the height rule alone ignored.
        not_floor = ~segm.is_walkable(seg) & ~segm.is_above(seg)
        is_obstacle = (valid_row & not_floor & (height > 0.04) & (height < HEAD_HEIGHT_M)
                       & (ground >= 0.25) & (ground < 4.0))
    else:
        is_obstacle = (valid_row & (height > 0.12) & (height < HEAD_HEIGHT_M) & (ray < 0.85 * floor_ray)
                       & (ground >= 0.25) & (ground < 4.0))
    out = []
    edges = np.linspace(0, W, COLUMNS + 1).astype(int)
    for i in range(COLUMNS):
        sl = slice(edges[i], edges[i + 1])
        centre = ((edges[i] + edges[i + 1]) / 2 / W - 0.5) * hfov
        g = ground[:, sl][is_obstacle[:, sl]]
        nearest = float(np.percentile(g, 10)) if g.size >= 6 else None
        if nearest is not None and labels_out is not None and seg is not None and segm is not None \
                and seg.shape == depth.shape:
            # the class of the pixels that block this column, near the nearest distance
            col_ground = ground[:, sl]
            near_px = is_obstacle[:, sl] & (col_ground <= nearest + 0.3)
            ids = seg[:, sl][near_px]
            if ids.size:
                name = segm.spoken(int(np.bincount(ids).argmax()))
                if name:
                    labels_out[i] = name
        gv = ground[:, sl][np.broadcast_to(valid_row, ground.shape)[:, sl]]
        visible = float(np.clip(np.percentile(gv, 90), 0, 6.0)) if gv.size else 0.0
        out.append((centre, nearest, visible))
    return out


def corridor(columns: list[tuple[float, float | None, float]], half_width: float = 0.35,
             skip: set[int] | None = None) -> tuple[float | None, int | None, float]:
    """3.6: the nearest obstacle INSIDE the walking corridor straight ahead (a strip as wide as a
    person), instead of anywhere in the picture. A column at angle a holds something at lateral
    offset d*sin(a); only things within half a body width (+ margin) of the walking line count.
    -> (nearest metres or None, its column, how far ahead the corridor was visible)."""
    best, col = None, None
    seen = []
    for i, (angle, nearest, visible) in enumerate(columns):
        if abs(angle) <= 6:
            seen.append(visible)
        if nearest is None or (skip and i in skip):
            continue
        if abs(nearest * math.sin(math.radians(angle))) > half_width:
            continue
        if best is None or nearest < best:
            best, col = nearest, i
    return best, col, (min(seen) if seen else 0.0)


def object_distance(depth: np.ndarray, box: list[float]) -> float | None:
    """Median depth (metres) inside a detection box (normalised x1, y1, x2, y2)."""
    H, W = depth.shape
    x1, y1, x2, y2 = box
    r = depth[int(y1 * H):max(int(y1 * H) + 1, int(y2 * H)), int(x1 * W):max(int(x1 * W) + 1, int(x2 * W))]
    return float(np.median(r)) if r.size else None


def bearing_of_column(heading: float, angle: float) -> float:
    return (heading + angle) % 360


__all__ = ["DepthEstimator", "obstacles", "corridor", "object_distance", "fov", "bearing_of_column", "math"]
