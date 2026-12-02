"""3.3 - a 360-degree map of free space around the person: a "polar histogram".

This is the idea of the Vector Field Histogram (Borenstein & Koren, 1991), used by mobile robots:
divide the directions around you into 36 slices of 10 degrees; for each slice remember how far you
can walk before hitting something. The camera only sees ~40 degrees at a time, so the map fills in
as the person looks around ("point the phone to your left...") and slices expire after a few seconds
(you moved, things changed). To head somewhere, pick the free slice closest to the goal direction.
"""
from __future__ import annotations

import math
import threading
import time

BIN_DEG = 10
FRESH_S = 6.0        # a slice measured longer ago than this counts as "unknown"
HALF_WIDTH_M = 0.35  # half a person's width + a little margin


class NavMap:
    def __init__(self) -> None:
        self.bins: dict[int, tuple[float, float, str | None]] = {}   # bin -> (free metres, time, what blocks it)
        self._lock = threading.Lock()
        self.front: tuple[float, float | None, str | None] = (0.0, None, None)  # (time, nearest ahead, label)

    @staticmethod
    def bin_of(bearing: float) -> int:
        return int(((bearing % 360) + BIN_DEG / 2) // BIN_DEG) % (360 // BIN_DEG)

    def update(self, heading: float, columns: list[tuple[float, float | None, float]],
               labels: dict[int, str] | None = None) -> None:
        """columns from depth.obstacles(); labels: column index -> name of the object in it."""
        now = time.time()
        with self._lock:
            for i, (angle, nearest, visible) in enumerate(columns):
                free = nearest if nearest is not None else visible
                self.bins[self.bin_of(heading + angle)] = (free, now, (labels or {}).get(i) if nearest is not None else None)
            mid = [c for c in columns if abs(c[0]) <= 8]
            near = [c[1] for c in mid if c[1] is not None]
            label = None
            if labels and near:
                k = min(range(len(columns)), key=lambda j: abs(columns[j][0]))
                label = labels.get(k)
            self.front = (now, min(near) if near else None, label)

    def free(self, bearing: float) -> tuple[float | None, str | None]:
        """-> (free metres in that direction or None if unknown, the obstacle's name)"""
        with self._lock:
            v = self.bins.get(self.bin_of(bearing))
        if v is None or time.time() - v[1] > FRESH_S:
            return None, None
        return v[0], v[2]

    def ahead(self) -> tuple[float | None, str | None]:
        """Nearest obstacle straight ahead from the LATEST picture (None = nothing close / unknown)."""
        t, d, label = self.front
        return (d, label) if time.time() - t < 1.0 else (None, None)

    def passable(self, bearing: float, need_m: float) -> bool | None:
        """Can a PERSON (not a thin ray) walk `need_m` metres that way? A person is ~0.6 m wide, so
        an obstacle in a neighbouring slice also blocks if it is within 0.35 m of the walking line
        (lateral offset = distance x sin(angle)). -> True / False / None (that way not looked at)."""
        free, _ = self.free(bearing)
        if free is None:
            return None
        if free < need_m:
            return False
        for k in range(1, 9):                       # neighbours up to 80 degrees away
            for side in (1, -1):
                f, _ = self.free(bearing + side * k * BIN_DEG)
                if f is None or f >= need_m:
                    continue
                if f * math.sin(math.radians(k * BIN_DEG)) < HALF_WIDTH_M:
                    return False
        return True

    def choose(self, goal: float, need_m: float, max_dev: float = 100.0) -> tuple[float | None, str]:
        """Best direction toward `goal`: -> (bearing, why) where why is
        "clear" | "detour" | "unknown" (no fresh look that way) | "blocked" (everything known is blocked)."""
        ok = self.passable(goal, need_m)
        if ok:
            return goal, "clear"
        if ok is None:
            # never detour AWAY from a direction we simply haven't looked at: look first
            return None, "unknown"
        for dev in range(BIN_DEG, int(max_dev) + 1, BIN_DEG):
            for side in (1, -1):
                b = (goal + side * dev) % 360
                if self.passable(b, need_m):
                    return b, "detour"
        return None, ("unknown" if ok is None else "blocked")

    def summary(self) -> dict:
        now = time.time()
        with self._lock:
            fresh = {b: v for b, v in self.bins.items() if now - v[1] <= FRESH_S}
        d, label = self.ahead()
        return {"known_directions": len(fresh) * BIN_DEG, "ahead_m": round(d, 2) if d else None, "ahead": label}
