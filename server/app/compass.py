"""Part 3.1 - which way the phone is facing (compass heading from the phone, 0 = north, 90 = east).

The phone sends its heading a few times a second. Each stored frame gets the heading it was taken
with, so later "where is the TV?" can be answered with a real turn ("turn about 90 degrees to your
right") computed from geometry, instead of the language model guessing "turn around".
Only differences between headings are used, so the absolute north doesn't need to be perfect.
"""
from __future__ import annotations

import threading
import time
from collections import deque

CAMERA_FOV = 39.0  # horizontal field of view of the iPhone main camera held upright (portrait), degrees


class Compass:
    def __init__(self) -> None:
        self._hist: deque[tuple[float, float]] = deque(maxlen=3000)  # (time, heading) ~ last 10 min
        self._lock = threading.Lock()
        self.accuracy: float | None = None
        self.pitch: float | None = None       # degrees the camera points down (0 = straight ahead)
        self.pitch_at = 0.0

    def update(self, deg: float, accuracy: float | None = None, pitch: float | None = None) -> None:
        with self._lock:
            self._hist.append((time.time(), float(deg) % 360))
        self.accuracy = accuracy
        if pitch is not None:
            self.pitch, self.pitch_at = float(pitch), time.time()

    def pitch_now(self) -> float | None:
        return self.pitch if time.time() - self.pitch_at < 5 else None

    def now(self, max_age: float = 5.0) -> float | None:
        with self._lock:
            if self._hist and time.time() - self._hist[-1][0] <= max_age:
                return self._hist[-1][1]
        return None

    def at(self, ts: float, tolerance: float = 2.0) -> float | None:
        """Heading at a past moment (for a frame captured at `ts`)."""
        with self._lock:
            best = None
            for t, h in reversed(self._hist):
                if abs(t - ts) <= tolerance and (best is None or abs(t - ts) < abs(best[0] - ts)):
                    best = (t, h)
                if t < ts - tolerance:
                    break
        return best[1] if best else None

    def summary(self) -> dict:
        h = self.now()
        p = self.pitch_now()
        return {"heading": round(h) if h is not None else None, "accuracy": self.accuracy,
                "pitch": round(p) if p is not None else None}


def relative(target: float, facing: float) -> float:
    """Signed turn from `facing` to `target`, in -180..180 (positive = turn right)."""
    return (target - facing + 540) % 360 - 180


def bearing_in_frame(frame_heading: float, x_center: float, hfov: float = CAMERA_FOV) -> float:
    """Compass direction of something seen at horizontal position x (0 left .. 1 right) in a frame."""
    return (frame_heading + (x_center - 0.5) * hfov) % 360


def describe_turn(turn: float) -> str:
    a = abs(turn)
    side = "right" if turn > 0 else "left"
    if a < 20:
        return "straight ahead (the way you face now)"
    if a < 55:
        return f"slightly to your {side} (about {round(a / 5) * 5} degrees)"
    if a < 130:
        return f"to your {side} (turn about {round(a / 5) * 5} degrees {side})"
    return "behind you (turn around)"


compass = Compass()
