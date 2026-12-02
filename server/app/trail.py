"""3.2 - where the person has walked: pedestrian dead reckoning (PDR).

GPS can't do this indoors: inside a building it is off by 5-50 m and a room is 4 m wide. Instead,
like a submarine without GPS, we add up movements:
    every step the phone counts -> move one stride (~0.65 m) in the direction the compass shows.
That gives a 2-D track (x = east, y = north, in metres). It drifts a little with each step, which is
fine for "the way back to the laptop" inside a home, and the camera takes over at the end (once the
laptop is in view, guidance switches to the live detector).

To go back somewhere we RETRACE the walked path backwards (waypoints where the direction changed),
instead of a straight line: the path you walked is known to be walkable, a straight line may go
through a wall.
"""
from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

from .compass import compass

STRIDE_M = float(os.getenv("WOL_STRIDE_M", "0.65"))
TURN_SPLIT_DEG = 35.0   # a direction change bigger than this starts a new leg (= a waypoint)
SHORTCUT_M = 0.8        # a part of the track this close to you can be reached directly


@dataclass
class Point:
    ts: float
    step: int
    x: float
    y: float
    heading: float | None


class Trail:
    def __init__(self) -> None:
        self.points: deque[Point] = deque(maxlen=4000)  # ~45 min of walking
        self.steps = 0
        self.x = self.y = 0.0
        self._phone_total = 0
        self._lock = threading.Lock()

    def on_step(self, phone_total: int) -> None:
        """The phone sends its running step count; we add the new steps."""
        new = phone_total - self._phone_total if phone_total > self._phone_total else 1
        self._phone_total = phone_total
        heading = compass.now()
        if heading is None:
            # no direction: the step can't be placed on the track, but it still counts as WALKING
            # (3.7.1: obstacle warnings depend on knowing you walk, compass or not)
            with self._lock:
                for _ in range(min(new, 5)):
                    self.steps += 1
                    self.points.append(Point(time.time(), self.steps, self.x, self.y, None))
            return
        rad = math.radians(heading)
        with self._lock:
            for _ in range(min(new, 5)):
                self.steps += 1
                self.x += STRIDE_M * math.sin(rad)
                self.y += STRIDE_M * math.cos(rad)
                self.points.append(Point(time.time(), self.steps, self.x, self.y, heading))
                if self.steps % 10 == 0:
                    print(f"[trail] {self.steps} steps, at ({self.x:.1f}, {self.y:.1f}) m, heading {heading:.0f}", flush=True)

    def position(self) -> tuple[float, float, int]:
        with self._lock:
            return self.x, self.y, self.steps

    def summary(self) -> dict:
        return {"steps": self.steps, "x": round(self.x, 1), "y": round(self.y, 1)}

    def at_step(self, step: int) -> tuple[float, float] | None:
        """Where the track was at a given step (None if not recorded)."""
        with self._lock:
            for p in reversed(self.points):
                if p.step <= step:
                    return (p.x, p.y)
        return None

    def last_step_at(self) -> float:
        with self._lock:
            return self.points[-1].ts if self.points else 0.0

    def walking_cadence(self, window_s: float = 2.2) -> bool:
        """3.7.1: really walking = at least 2 steps in the last ~2 s, each 0.25-1.5 s apart (a walking rhythm).
        One "step" from moving the phone while sitting is not enough."""
        now = time.time()
        with self._lock:
            ts = [p.ts for p in self.points if now - p.ts <= window_s]
        if len(ts) < 2:
            return False
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        return any(0.25 <= g <= 1.5 for g in gaps)

    def walking(self, within_s: float = 1.6) -> bool:
        """3.6: a step was counted in the last ~1.6 s = the person is moving."""
        return time.time() - self.last_step_at() < within_s

    def path_back(self, since_step: int) -> list[tuple[float, float]]:
        """Waypoints from where the person is now back to where they stood at step `since_step`.

        3.3: not a full replay any more. Walking "left 4 steps, then turn around 2 steps" leaves
        a back-and-forth on the track; a step-by-step replay would send you through it again.
        So we SHORTCUT: from where you are, jump to the OLDEST point of the track that is within
        1 m (it's next to you), and repeat from there. Loops and doubling-back disappear, but the
        route still only uses places you actually walked (so it doesn't cut through walls).
        Then straight stretches are merged, leaving only the corners."""
        with self._lock:
            pts = [p for p in self.points if p.step >= since_step][-600:]
            here = (self.x, self.y)
        if not pts:
            return []
        rad = math.radians(pts[0].heading) if pts[0].heading is not None else None
        start = ((pts[0].x - STRIDE_M * math.sin(rad), pts[0].y - STRIDE_M * math.cos(rad)) if rad is not None
                 else (pts[0].x, pts[0].y))
        seq = [start] + [(p.x, p.y) for p in pts]
        route: list[tuple[float, float]] = []
        anchor, limit = here, len(seq)
        while True:
            # a jump must skip at least 3 track points: that's doubling back, not a corner
            # (cutting corners could clip a doorway)
            near = [i for i in range(max(0, limit - 3)) if math.dist(seq[i], anchor) <= SHORTCUT_M]
            i = min(near) if near else limit - 1
            if i == 0:
                break
            route.append(seq[i])
            anchor, limit = seq[i], i
            if limit <= 0:
                break
        route.append(start)
        # keep corners only: drop a point if the direction barely changes through it
        way = [here] + route
        keep = [way[0]]
        for k in range(1, len(way) - 1):
            b1, _ = bearing_to(keep[-1], way[k])
            b2, _ = bearing_to(way[k], way[k + 1])
            if abs((b2 - b1 + 540) % 360 - 180) > TURN_SPLIT_DEG:
                keep.append(way[k])
        keep.append(way[-1])
        return [w for w in keep[1:] if math.dist(w, here) > 0.3] or [start]


def bearing_to(frm: tuple[float, float], to: tuple[float, float]) -> tuple[float, float]:
    """-> (compass bearing in degrees, distance in metres) from one point to another."""
    dx, dy = to[0] - frm[0], to[1] - frm[1]
    return (math.degrees(math.atan2(dx, dy)) + 360) % 360, math.hypot(dx, dy)


trail = Trail()
