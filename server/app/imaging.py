"""Image processing building blocks (course chapters 2–5 applied to a live stream).

Everything here is a pure function on OpenCV BGR images so it can be tested and
explained on its own:

  quality metrics ... sharpness (Laplacian variance), brightness, contrast, noise
  descriptors ....... difference hash (dHash) and HSV colour histogram (Ch. 3)
  enhancement ....... denoise (bilateral, Ch. 4), CLAHE + gamma for dark frames,
                      histogram stretching (Ch. 3 lab), unsharp-mask sharpening
  privacy ........... face detection (YuNet, Haar fallback) + pixelation
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ANALYSIS_WIDTH = 320  # all metrics are computed on a 320-px-wide copy, so values are comparable


# --------------------------------------------------------------------------- metrics
def small_copy(frame: np.ndarray, width: int = ANALYSIS_WIDTH) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    return cv2.resize(frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def estimate_noise(gray: np.ndarray) -> float:
    """Immerkær's fast noise estimate: convolve with a Laplacian-difference kernel that
    cancels image structure and keeps noise. Returns the noise standard deviation."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    h, w = gray.shape
    response = cv2.filter2D(gray.astype(np.float64), -1, kernel)
    return float(np.sqrt(np.pi / 2) * np.abs(response[1:-1, 1:-1]).sum() / (6 * (w - 2) * (h - 2)))


@dataclass
class Quality:
    sharpness: float   # variance of the Laplacian: edge energy, low = blurry
    brightness: float  # mean grey level 0..255
    contrast: float    # std of grey levels
    noise: float       # estimated noise sigma


def measure(frame_small: np.ndarray) -> Quality:
    gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
    return Quality(
        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        noise=estimate_noise(gray),
    )


# --------------------------------------------------------------------------- descriptors
def dhash(frame_small: np.ndarray) -> int:
    """Difference hash: 64 bits saying whether each pixel is brighter than its right
    neighbour on a 9x8 thumbnail. Similar images -> few differing bits."""
    gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
    tiny = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (tiny[:, 1:] > tiny[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def hsv_histogram(frame_small: np.ndarray, bins: int = 32) -> np.ndarray:
    """Colour signature (Ch. 3): one histogram per HSV channel, concatenated and
    normalised so each channel sums to 1. 96 numbers describe the colour content."""
    hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)
    parts = []
    for ch, top in ((0, 180), (1, 256), (2, 256)):
        h = cv2.calcHist([hsv], [ch], None, [bins], [0, top]).flatten()
        parts.append(h / max(h.sum(), 1.0))
    return np.concatenate(parts).astype(np.float32)


def histogram_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya distance (0 = identical colour distribution, 1 = no overlap)."""
    return float(np.mean([
        cv2.compareHist(a[i:i + 32], b[i:i + 32], cv2.HISTCMP_BHATTACHARYYA) for i in (0, 32, 64)
    ]))


# --------------------------------------------------------------------------- enhancement
DARK_BELOW = 75        # mean grey level
LOW_CONTRAST_BELOW = 40
NOISY_ABOVE = 5.0      # noise sigma on the 320-px copy
SOFT_BELOW = 150       # Laplacian variance


def denoise(img: np.ndarray) -> np.ndarray:
    """Edge-preserving smoothing (bilateral filter): averages similar neighbours only, so
    noise is removed without blurring letters — unlike a plain mean filter (Ch. 4)."""
    return cv2.bilateralFilter(img, d=7, sigmaColor=40, sigmaSpace=7)


def brighten(img: np.ndarray) -> np.ndarray:
    """Dark scenes: CLAHE (local histogram equalisation) on the lightness channel only,
    so colours don't shift, then a gamma curve chosen to lift the mean towards mid-grey."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    mean = max(float(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean()), 1.0) / 255.0
    if mean < 0.45:
        gamma = float(np.clip(np.log(0.5) / np.log(mean), 0.45, 1.0))
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)
    return out


def stretch_contrast(img: np.ndarray) -> np.ndarray:
    """Histogram stretching (Ch. 3 lab): map the 1st..99th percentile of brightness to
    0..255 — (v - min) * 255 / (max - min) — using percentiles so a few extreme pixels
    don't cancel the effect. Same mapping on all channels to keep colours."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(gray, (1, 99))
    if hi - lo < 10:
        return img
    lut = np.clip((np.arange(256) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def sharpen(img: np.ndarray) -> np.ndarray:
    """Unsharp mask: add back the difference between the image and a blurred copy."""
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
    return cv2.addWeighted(img, 1.6, blurred, -0.6, 0)


VERY_DARK_BELOW = 40   # sensor noise hides in the dark and appears once brightened


def denoise_strong(img: np.ndarray) -> np.ndarray:
    """Non-local means: averages similar patches from across the image. Slower than the
    bilateral filter, but removes the heavy grain that brightening a near-black frame reveals."""
    return cv2.fastNlMeansDenoisingColored(img, None, h=9, hColor=9, templateWindowSize=5, searchWindowSize=11)


def enhance(img: np.ndarray, q: Quality) -> tuple[np.ndarray, list[str]]:
    """Apply only the fixes this frame needs, in a sensible order; return the labels used.

    Order matters: in a near-black frame the noise is invisible until it is brightened,
    so very dark frames are denoised AFTER brightening and never sharpened (sharpening
    would amplify the grain). Lesson learned from the first real test.
    """
    applied: list[str] = []
    out = img
    very_dark = q.brightness < VERY_DARK_BELOW
    if q.noise > NOISY_ABOVE and not very_dark:
        out = denoise(out)
        applied.append("denoise")
    if q.brightness < DARK_BELOW:
        out = brighten(out)
        applied.append("brighten")
        if very_dark:
            out = denoise_strong(out)
            applied.append("denoise")
    if q.contrast < LOW_CONTRAST_BELOW and "brighten" not in applied:
        out = stretch_contrast(out)
        applied.append("contrast stretch")
    if 20 <= q.sharpness < SOFT_BELOW and not very_dark:
        out = sharpen(out)
        applied.append("sharpen")
    return out, applied


# --------------------------------------------------------------------------- privacy
class FaceBlurrer:
    """Detects faces and pixelates them before anything is stored.
    Detection only here. (3.7: recognising a person happens ONLY for people who gave spoken consent on
    camera - see faces.py; everyone else is just pixelated.)"""

    YUNET_FILE = "face_detection_yunet_2023mar.onnx"

    def __init__(self, models_dir: Path):
        self.method = "none"
        self._yunet = None
        self._haar = None
        model = models_dir / self.YUNET_FILE
        if model.exists() and hasattr(cv2, "FaceDetectorYN"):
            self._yunet = cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.6, 0.3, 50)
            self.method = "YuNet (CNN)"
        else:
            cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade.exists():
                self._haar = cv2.CascadeClassifier(str(cascade))
                self.method = "Haar cascade"

    def detect(self, img: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = img.shape[:2]
        scale = min(1.0, 640 / max(w, h))
        small = cv2.resize(img, (round(w * scale), round(h * scale))) if scale < 1 else img
        boxes: list[tuple[int, int, int, int]] = []
        if self._yunet is not None:
            self._yunet.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self._yunet.detect(small)
            if faces is not None:
                boxes = [tuple(int(v / scale) for v in f[:4]) for f in faces]
        elif self._haar is not None:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            found = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(28, 28))
            boxes = [tuple(int(v / scale) for v in f) for f in found]
        return boxes

    @staticmethod
    def pixelate(img: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
        out = img.copy()
        H, W = out.shape[:2]
        for x, y, w, h in boxes:
            # grow the box 20 % so hair/edges are covered too
            x0, y0 = max(0, x - w // 5), max(0, y - h // 5)
            x1, y1 = min(W, x + w + w // 5), min(H, y + h + h // 5)
            roi = out[y0:y1, x0:x1]
            if roi.size == 0:
                continue
            tiny = cv2.resize(roi, (8, 8), interpolation=cv2.INTER_LINEAR)
            out[y0:y1, x0:x1] = cv2.resize(tiny, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        return out


def encode_jpeg(img: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()
