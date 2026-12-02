"""3.6 - route memory: the LANDMARKS passed on the way, recorded automatically while you walk.

Why: in Part 3.2-3.5, "take me back to the laptop" relied on steps x compass (dead reckoning).
The real test showed it drifts by ~15 m after 70 steps: indoors the compass is pulled by metal
and electronics, and the phone is turned around while looking. A wrong map leads a blind person
into the wrong room - not acceptable.

So, like a person who says "I went through the kitchen door, then the office door", Yanwa now
remembers DOORS it saw you walk through (the detector sees a door ahead, it gets closer, then you
are past it). Going back = the same doors in reverse order, newest first, then the object. Each
door is FOUND WITH THE CAMERA (not with the step count), so drift no longer matters; the step
track only gives a hint about which way to start looking.

Outdoors, the phone's GPS (+/- 5 m in the open) is stored with each sighting and each door, so
far-away places can be approached by GPS, and the camera finishes the last metres.

Nothing is recorded in advance: it all happens in the background while you walk normally.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from .trail import STRIDE_M, trail

DOOR_WORDS = ("door", "doorway")
APPROACH_M = 2.2       # a door this close, roughly ahead, while walking = you are heading through it
PASS_STEPS = 2         # ... and you kept walking this many steps past where it disappeared
THROUGH_M = 1.4        # it must have come at least this close (walking PAST a door is not going through it)
SAME_DOOR_M = 1.8      # two door crossings this close on the step track = the same door twice
MIN_DOOR_H = 0.45      # 3.8: a door you are about to walk through fills at least ~half the picture height
UNDO_S = 4.0           # 3.8: the "crossed" door is back in front of you within this time = detector blink
SAME_DOOR_S = 6.0      # 3.8: two crossings this close in time, the same way = one door


@dataclass
class GpsFix:
    lat: float
    lon: float
    acc: float      # metres (68 % radius)
    ts: float


class Gps:
    """Latest GPS position from the phone (only meaningful outdoors)."""

    def __init__(self) -> None:
        self.fix: GpsFix | None = None

    def update(self, lat: float, lon: float, acc: float) -> None:
        self.fix = GpsFix(float(lat), float(lon), float(acc), time.time())

    def now(self, max_age: float = 10.0, max_acc: float = 25.0) -> GpsFix | None:
        f = self.fix
        if f is None or time.time() - f.ts > max_age or f.acc > max_acc:
            return None
        return f

    def summary(self) -> dict:
        f = self.fix
        if f is None:
            return {"gps": "none"}
        return {"gps": f"±{f.acc:.0f} m, {time.time() - f.ts:.0f} s ago"}


def gps_bearing(a: GpsFix | tuple, b: GpsFix | tuple) -> tuple[float, float]:
    """-> (compass bearing degrees, distance metres) from a to b (equirectangular, fine for < 1 km)."""
    lat1, lon1 = (a.lat, a.lon) if isinstance(a, GpsFix) else a
    lat2, lon2 = (b.lat, b.lon) if isinstance(b, GpsFix) else b
    k = math.cos(math.radians((lat1 + lat2) / 2))
    dx = math.radians(lon2 - lon1) * k * 6371000
    dy = math.radians(lat2 - lat1) * 6371000
    return (math.degrees(math.atan2(dx, dy)) + 360) % 360, math.hypot(dx, dy)


@dataclass
class Landmark:
    kind: str                       # "door"
    ts: float
    step: int                       # step count when you went through it
    pos: tuple[float, float]        # step-track position (a hint only)
    heading: float | None           # which way you walked through it
    gps: tuple[float, float, float] | None = None
    extra: dict = field(default_factory=dict)


class RouteMemory:
    def __init__(self) -> None:
        self.landmarks: deque[Landmark] = deque(maxlen=200)
        self._approach: dict | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ recording (called ~3x per second)
    def on_view(self, objects: list[dict], heading: float | None, walking: bool) -> None:
        """objects: [{"label", "x", "distance", "height", "source"?}] from the live map's latest frame.

        A crossing = a door roughly ahead came within 1.4 m while you moved toward it, then it
        disappeared while you kept facing the same way.
        3.8 (the real test counted 3 doors for 2): 
          - only the DETECTOR's doors count here. Segmentation's "door" pixels also cover wardrobes,
            glass panels and door frames seen from the side, and they flicker - they are still used to
            FIND a door when going back, but not to COUNT crossings;
          - the door must be big in the picture (a real door 1.4 m away fills most of the frame);
          - you must really have moved toward it (a step, or the door came >= 0.6 m closer);
          - a door that is "gone" only for a moment and comes back, as close, the same way = the
            detector blinked, not a crossing: the crossing is UNDONE;
          - a second crossing a few seconds after the first, the same way = the same door twice."""
        from .compass import relative
        x, y, steps = trail.position()
        now = time.time()
        doors = [o for o in objects if o["label"] in DOOR_WORDS and o.get("source") != "segmentation"
                 and abs(o["x"] - 0.5) < 0.3]
        near = min((o for o in doors if o.get("distance")), key=lambda o: o["distance"], default=None)
        last = self.landmarks[-1] if self.landmarks else None
        if near is not None and last is not None and last.kind == "door" and not last.extra.get("kept") \
                and now - last.ts < UNDO_S and near["distance"] <= THROUGH_M + 0.4 \
                and (heading is None or last.heading is None or abs(relative(heading, last.heading)) <= 45):
            with self._lock:
                if self.landmarks and self.landmarks[-1] is last:
                    self.landmarks.pop()
            print("[route] that door is still right in front of you: not a crossing (undone)", flush=True)
            self._approach = {"first": near["distance"] + 0.6, "dist": near["distance"], "seen": now,
                              "heading": heading, "steps_at_seen": steps, "steps0": max(0, steps - 1),
                              "max_h": max(near.get("height", 0.0), last.extra.get("max_h", 0.0))}
            return
        if last is not None and now - last.ts >= UNDO_S:
            last.extra["kept"] = True
        a = self._approach
        if near is not None and near["distance"] <= APPROACH_M:
            h = float(near.get("height") or 0.0)
            if a is None or now - a["seen"] > 6:
                self._approach = {"first": near["distance"], "dist": near["distance"], "seen": now,
                                  "heading": heading, "steps_at_seen": steps, "steps0": steps, "max_h": h}
            else:
                a.update(dist=min(a["dist"], near["distance"]), seen=now, steps_at_seen=steps,
                         heading=heading if heading is not None else a["heading"], max_h=max(a["max_h"], h))
            return
        if a is None:
            return
        gone = now - a["seen"]
        same_way = heading is None or a["heading"] is None or abs(relative(heading, a["heading"])) <= 45
        moved = a["first"] - a["dist"] >= 0.6 or steps > a["steps0"]
        stepped_past = steps >= a["steps_at_seen"] + 1
        if a["dist"] <= THROUGH_M and a["max_h"] >= MIN_DOOR_H and moved and same_way \
                and (stepped_past or gone >= 2.0):
            self._approach = None
            if last is not None and last.kind == "door" and now - last.ts < SAME_DOOR_S and (
                    a["heading"] is None or last.heading is None or abs(relative(a["heading"], last.heading)) <= 60):
                print("[route] same door again a moment later: counted once", flush=True)
                return
            lm = Landmark("door", now, steps, (x, y), a["heading"], self._gps_tuple())
            lm.extra["max_h"] = a["max_h"]
            self._add(lm)
        elif gone > 8 or not same_way:
            self._approach = None        # turned away before reaching it

    def undo_last(self) -> bool:
        """3.8: "Yanwa, I didn't go through a door" / a test reset."""
        with self._lock:
            if self.landmarks:
                self.landmarks.pop()
                return True
        return False

    def _gps_tuple(self):
        f = gps.now()
        return (f.lat, f.lon, f.acc) if f else None

    def _add(self, lm: Landmark) -> None:
        with self._lock:
            self.landmarks.append(lm)
        print(f"[route] went through a door at step {lm.step} (track {lm.pos[0]:.1f},{lm.pos[1]:.1f}), "
              f"heading {None if lm.heading is None else round(lm.heading)}"
              + (f", GPS ±{lm.gps[2]:.0f} m" if lm.gps else ""), flush=True)

    # ------------------------------------------------------------ going back
    def doors_since(self, since_ts: float) -> list[Landmark]:
        """Doors walked through after `since_ts`, NEWEST FIRST (= the order to go back through them).
        A door crossed back the other way (headings ~opposite, and not far apart on the step track)
        cancels out: you are on the same side again. 3.6.2: by time, not step count (steps can be missed)."""
        from .compass import relative
        with self._lock:
            seq = [lm for lm in self.landmarks if lm.ts > since_ts and lm.kind == "door"]
        merged: list[Landmark] = []
        for lm in seq:                # 3.8: one door seen "twice" within a few seconds, same way = once
            p = merged[-1] if merged else None
            if p is not None and lm.ts - p.ts < SAME_DOOR_S and (
                    p.heading is None or lm.heading is None or abs(relative(lm.heading, p.heading)) <= 60):
                continue
            merged.append(lm)
        seq = merged
        stack: list[Landmark] = []
        for lm in seq:
            prev = stack[-1] if stack else None
            opposite = (prev is not None and prev.heading is not None and lm.heading is not None
                        and abs(relative(lm.heading, prev.heading)) > 120)
            if prev is not None and (opposite or prev.heading is None or lm.heading is None) \
                    and math.dist(prev.pos, lm.pos) < 3.0:
                stack.pop()           # same door again -> back where you were
            else:
                stack.append(lm)
        return list(reversed(stack))

    def summary(self) -> dict:
        with self._lock:
            n = len(self.landmarks)
        return {"doors_passed": n, "approaching_door": self._approach is not None, **gps.summary()}


gps = Gps()
route = RouteMemory()
