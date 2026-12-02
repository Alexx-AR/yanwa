"""3.2 - the live object map: where each kind of object was LAST seen, updated ~3 times a second.

Why: stored frames are a memory for searching, not a tracker. The frame selector deliberately
skips views it has already stored in the last 2 minutes (to keep the database small), so when the
laptop was shown again just before "take me back to the laptop", no new frame was stored and Yanwa
said "last seen 10 minutes ago". The live map doesn't store pictures: it runs the object detector on
the newest frame continuously and remembers, per object, WHEN it was seen, WHERE in the picture,
which way the phone faced (compass) and where the person was standing (step track).

So "where is the plant?" -> "seen 18 s ago, about 40 degrees to your left", and "take me back to the
laptop" knows exactly where the person stood when they last saw it.
"""
from __future__ import annotations

import threading
from collections import deque
import time
from dataclasses import dataclass

from .compass import bearing_in_frame, compass, describe_turn, relative
from .depth import DepthEstimator, corridor, fov, object_distance, obstacles
from .navmap import NavMap
from .route import gps, route
from .segment import Segmenter, TargetMasker
from .trail import trail

RATE_HZ = 3.0
CONFIRM_HITS = 3   # detected in >= 3 of the last 5 checks = really there
KEEP_S = 30 * 60   # same as the frame retention


@dataclass
class Sighting:
    label: str
    ts: float
    x: float            # horizontal centre in the picture, 0 = left .. 1 = right
    height: float       # box height as a fraction of the picture (bigger = closer)
    conf: float
    heading: float | None
    pos: tuple[float, float] | None   # where the person stood (step track), metres
    step: int
    distance: float | None = None     # 3.3: metres from the camera (depth model)
    hfov: float = 39.0
    gps: tuple[float, float, float] | None = None   # 3.6: (lat, lon, accuracy m) when outdoors

    def bearing(self) -> float | None:
        return bearing_in_frame(self.heading, self.x, self.hfov) if self.heading is not None else None


class LiveMap(threading.Thread):
    def __init__(self, reader, hub) -> None:
        super().__init__(daemon=True, name="livemap")
        self.reader, self.hub = reader, hub
        self.last: dict[str, Sighting] = {}
        self.paused = threading.Event()
        self.last_door: dict | None = None     # 3.9: the last door seen ahead, open or closed
        self._stop = threading.Event()
        self.ms = 0.0
        self.depth = DepthEstimator()
        self.nav = NavMap()
        self.last_view: dict = {}   # latest frame's detections with distances (for warnings)
        self.depth_at = 0.0         # when the last depth map was made (guidance checks it is working)
        self._frame_no = 0
        self._hits: dict[str, deque] = {}
        self.recent: deque[dict] = deque(maxlen=3)   # 3.6: last 3 depth analyses (for confirmed warnings)
        self.seg = Segmenter()                         # 3.7: what each pixel is (floor, door, stairs...)
        self.masker = TargetMasker()                   # 3.7: exact outline of the guided object (SAM)
        self.last_depth: tuple[float, np.ndarray, np.ndarray | None] | None = None   # (ts, depth, class map)
        self.stairs: dict | None = None                # 3.7: stairs seen by segmentation {x, distance, frac, ts}
        self.on_depth = None                           # 3.7: called after each depth picture (always-on safety)
        self._faces_at = 0.0

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        self.depth.load()
        self.seg.load()
        try:
            self.masker._load()        # 3.8: load SAM NOW, not the first time guiding sees the object (that froze
        except Exception as e:         # depth for ~2 s right when "Stop, I see the laptop" should have been said)
            print(f"[segment] SAM not loaded: {e}", flush=True)
        while not self._stop.wait(1 / RATE_HZ):
            if self.paused.is_set() or not self.hub.is_ready("detector"):
                continue
            live = self.reader.latest_frame()
            if live is None:
                continue
            frame, ts = live
            t0 = time.perf_counter()
            try:
                dets = self.hub.detect(frame, min_conf=0.3)
            except Exception as e:
                print(f"[livemap] detector failed: {e}", flush=True)
                continue
            self.ms = (time.perf_counter() - t0) * 1000
            heading = compass.at(ts, tolerance=1.0)
            if heading is None:
                heading = compass.now()
            x, y, step = trail.position()
            pos = (x, y)   # 3.8.3: also before the first step (the start point is a real position)
            h_px, w_px = frame.shape[:2]
            hfov, vfov = fov(w_px, h_px)
            depth = None
            try:
                depth = self.depth.estimate(frame)
            except Exception as e:
                print(f"[depth] failed: {e}", flush=True)
            if depth is not None:
                self.depth_at = time.time()
                pitch = compass.pitch_now()
                seg = None
                try:
                    seg = self.seg.segment(frame, depth.shape)
                except Exception as e:
                    print(f"[segment] failed: {e}", flush=True)
                seg_labels: dict[int, str] = {}
                cols = obstacles(depth, pitch, hfov, vfov, seg=seg, segm=self.seg, labels_out=seg_labels)
                self.last_depth = (ts, depth, seg)
                self.stairs = None
                if seg is not None:
                    st = self.seg.region(seg, depth, "stairs", min_frac=0.04)
                    self.stairs = dict(st, ts=time.time()) if st else None
                labels = dict(seg_labels)       # segmentation names first (it saw the pixels that block you)
                for i, (angle, nearest, _vis) in enumerate(cols):
                    if nearest is None or i in labels:
                        continue
                    cx = angle / hfov + 0.5
                    for d in dets:
                        if d.box[0] <= cx <= d.box[2]:
                            labels[i] = d.label
                            break
                if heading is not None:
                    self.nav.update(heading, cols, labels)
                else:
                    # no compass: still know what's straight ahead (for "stop" warnings)
                    self.nav.update(0.0, cols, labels)
                self.recent.append({"ts": time.time(), "cols": cols, "labels": labels, "pitch": pitch})
                if self.on_depth is not None:
                    try:
                        self.on_depth(self)
                    except Exception as e:
                        print(f"[safety] failed: {e}", flush=True)
            self.last_view = {"ts": ts, "objects": [
                {"label": d.label, "x": (d.box[0] + d.box[2]) / 2, "height": d.box[3] - d.box[1], "conf": d.conf,
                 "box": d.box, "distance": object_distance(depth, d.box) if depth is not None else None}
                for d in dets]}
            if depth is not None and self.last_depth is not None and self.last_depth[2] is not None:
                door = self.seg.region(self.last_depth[2], depth, "door", min_frac=0.05)
                if door:   # 3.7: a door found pixel by pixel (more reliable than the box detector up close)
                    self.last_view["objects"].append({"label": "door", "x": door["x"], "height": door["box"][3] -
                                                      door["box"][1], "conf": 0.5, "box": door["box"],
                                                      "distance": door["distance"], "source": "segmentation"})
            # 3.9 bonus: is each door in view open or closed? (depth inside vs its frame + segmentation)
            if depth is not None:
                from .door_state import door_state
                seg_now = self.last_depth[2] if self.last_depth is not None else None
                for o in self.last_view["objects"]:
                    if o["label"] in ("door", "doorway") and o.get("box"):
                        try:
                            st, dd, info = door_state(depth, o["box"], seg_now, self.seg.door)
                        except Exception:
                            st, dd, info = "unknown", None, {}
                        o["state"], o["state_info"] = st, info
                        if st != "unknown" and abs(o["x"] - 0.5) < 0.3:
                            self.last_door = {"ts": time.time(), "state": st, "distance": dd, "x": o["x"], **info}
            try:
                route.on_view(self.last_view["objects"], heading, trail.walking())
            except Exception as e:
                print(f"[route] failed: {e}", flush=True)
            # 3.5.2: an object counts as SEEN only if it was detected in at least 3 of the last 5
            # checks (~1.7 s). A single false detection (a monitor "looking like" a laptop for one
            # frame) made Yanwa say "the laptop is in front of you" in another room.
            self._frame_no += 1
            best: dict[str, object] = {}
            from .models import keep_detection
            for d in dets:
                if keep_detection(d.label, d.conf, 0.3) and (d.label not in best or d.conf > best[d.label].conf):
                    best[d.label] = d
            for label in best:
                self._hits.setdefault(label, deque(maxlen=5)).append(self._frame_no)
            for label, d in best.items():
                recent = [n for n in self._hits[label] if n > self._frame_no - 5]
                if len(recent) < CONFIRM_HITS:
                    continue
                x1, y1, x2, y2 = d.box
                dist = object_distance(depth, d.box) if depth is not None else None
                g = gps.now()
                self.last[label] = Sighting(label, ts, (x1 + x2) / 2, y2 - y1, d.conf, heading, pos, step, dist, hfov,
                                            (g.lat, g.lon, g.acc) if g else None)
            # 3.7: faces of people who CONSENTED (faces.py), checked about once per second
            if time.time() - self._faces_at > 1.0:
                self._faces_at = time.time()
                try:
                    from .faces import facebook
                    if facebook.people:
                        facebook.watch(frame, depth)
                        for name, f in facebook.seen.items():
                            if time.time() - f["ts"] < 1.5:
                                g = gps.now()
                                self.last[name.lower()] = Sighting(name.lower(), ts, f["x"], f["box"][3] - f["box"][1],
                                                                   f["score"], heading, pos, step, f["distance"], hfov,
                                                                   (g.lat, g.lon, g.acc) if g else None)
                except Exception as e:
                    print(f"[faces] failed: {e}", flush=True)
            cutoff = time.time() - KEEP_S
            for k in [k for k, v in self.last.items() if v.ts < cutoff]:
                self.last.pop(k, None)

    # ---------------------------------------------------------------- queries
    def find(self, word: str) -> Sighting | None:
        """Last sighting of an object by name ("laptop", "plant" matches "potted plant")."""
        w = word.lower().strip()
        if w in self.last:
            return self.last[w]
        hits = [s for k, s in self.last.items() if w in k or k in w]
        return max(hits, key=lambda s: s.ts) if hits else None

    def describe(self, s: Sighting, now: float | None = None) -> str:
        now = now or time.time()
        age = now - s.ts
        heading = compass.now()
        if age < 1.5:
            side = "slightly left" if s.x < 0.4 else "slightly right" if s.x > 0.6 else "straight ahead"
            where = f"IN VIEW NOW, {side}" + (f", about {s.distance:.1f} m away" if s.distance else "")
        else:
            where = f"seen {int(age)} s ago" if age < 120 else f"seen {int(age // 60)} min ago"
            b = s.bearing()
            if b is not None and heading is not None:
                where += f", {describe_turn(relative(b, heading))}"
            if s.pos is not None:
                x, y, _ = trail.position()
                dist = ((x - s.pos[0]) ** 2 + (y - s.pos[1]) ** 2) ** 0.5
                if dist > 1.0:
                    where += f", and you have walked about {round(dist)} m since (guidance can take you back)"
        return f"{s.label}: {where}"

    def notes(self, limit: int = 20) -> str:
        """For the answer model: what is around, most recent first."""
        items = sorted(self.last.values(), key=lambda s: -s.ts)[:limit]
        lines = ["- " + self.describe(s) for s in items]
        ld = self.last_door
        if ld and time.time() - ld["ts"] < 3:     # 3.9: measured, not guessed (depth inside the door vs its frame)
            lines.insert(0, f"- door ahead, about {ld['distance']:.1f} m: {ld['state'].upper()} "
                            f"(measured: depth through the door {ld.get('inside_m')} m vs its frame {ld.get('frame_m')} m)")
        return "\n".join(lines)

    def path_ahead(self, ignore: tuple[str, ...] = ()) -> dict:
        """3.6: is the walking corridor straight ahead clear? Used for "Stop" warnings and for how many
        steps to say. An obstacle counts only if it is in the corridor in at least 2 of the last 3
        depth pictures (one noisy picture no longer shouts "Stop"). Things named in `ignore` (the
        object you are being guided to) are not obstacles.
        -> {"ok": can the camera see the path, "dist": nearest obstacle m or None, "label": its name,
            "visible": how far ahead the path is seen, "why": reason when not ok}"""
        now = time.time()
        frames = [f for f in self.recent if now - f["ts"] < 1.5]
        if not self.depth_working() or not frames:
            return {"ok": False, "dist": None, "label": None, "visible": 0.0, "why": "no depth"}
        pitch = frames[-1]["pitch"]
        if pitch is not None and pitch > 50:
            return {"ok": False, "dist": None, "label": None, "visible": 0.0, "why": "pointing down"}
        if pitch is not None and pitch < -25:
            return {"ok": False, "dist": None, "label": None, "visible": 0.0, "why": "pointing up"}
        dists, labels, vis = [], [], []
        for f in frames:
            skip = {i for i, lab in f["labels"].items() if lab in ignore}
            d, col, v = corridor(f["cols"], skip=skip)
            dists.append(d if d is not None else 99.0)
            labels.append(f["labels"].get(col) if col is not None else None)
            vis.append(v)
        order = sorted(range(len(dists)), key=lambda i: dists[i])
        k = order[1] if len(order) >= 2 else order[0]       # 2nd nearest = seen in 2 of 3 pictures
        dist = dists[k] if dists[k] < 90 else None
        return {"ok": True, "dist": dist, "label": labels[order[0]] if dist is not None else None,
                "visible": round(min(vis), 2), "why": ""}

    def depth_working(self) -> bool:
        return self.depth.ready() and time.time() - self.depth_at < 3.5   # 3.8: was 2.0 (too strict when the GPU is busy)

    def summary(self) -> dict:
        now = time.time()
        return {"objects": len(self.last), "in_view": sorted(k for k, s in self.last.items() if now - s.ts < 1.5),
                "ms": round(self.ms, 1), "depth": self.depth.status, "depth_ms": round(self.depth.ms, 1),
                "free_space": self.nav.summary(), "route": route.summary(), **self.seg.summary(),
                "sam": self.masker.status}
