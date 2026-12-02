"""Decides which frames are worth keeping, improves them, protects privacy, stores them.

Pipeline for every analysed frame (runs in its own thread so the 60 fps reader never waits):

  1. sample      examine ~5 frames per second (ANALYSIS_FPS), not all 60
  2. burst pick  within each ~1 s burst keep only the SHARPEST candidate
  3. novelty     compare with the last kept frame: dHash bits + colour-histogram distance;
                 keep if the scene changed, or a heartbeat every 15 s; else "duplicate"
  4. enhance     only what the frame needs: denoise / brighten / stretch / sharpen
  5. privacy     detect faces and pixelate them (stored images never contain faces)
  6. store       JPEG + thumbnail on disk, metadata + histogram vector in PostgreSQL
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, imaging
from .compass import compass
from .db import Database


@dataclass
class Candidate:
    frame: np.ndarray
    small: np.ndarray
    ts: float
    q: imaging.Quality


class FrameSelector(threading.Thread):
    def __init__(self, db: Database):
        super().__init__(daemon=True, name="frame-selector")
        self.db = db
        self.faces = imaging.FaceBlurrer(config.MODELS_DIR)
        self._cond = threading.Condition()
        self._pending: tuple[np.ndarray, float] | None = None
        self._stop = threading.Event()
        self._burst: list[Candidate] = []
        self._burst_start = 0.0
        self._last_analysis = 0.0
        self._last_kept: dict | None = None  # {"dhash", "hist", "ts"}
        self._seen: deque[tuple[float, int]] = deque(maxlen=40)  # (ts, dhash) of recent kept frames
        self.session_id: int | None = None
        self.recent: deque[dict] = deque(maxlen=16)
        self._analysis_times: deque[float] = deque(maxlen=30)
        self._process_ms: deque[float] = deque(maxlen=30)
        self.stats = {
            "analyzed": 0, "kept": 0,
            "rejected": {"duplicate": 0, "too blurry": 0, "unusable": 0, "not stored (db offline)": 0},
            "enhanced": {"denoise": 0, "brighten": 0, "contrast stretch": 0, "sharpen": 0},
            "faces_blurred": 0,
            "last_decision": None,
        }

    # Hook: called with (frame_id, stored_image) after a frame is saved (-> enricher).
    on_stored = staticmethod(lambda frame_id, img: None)

    def annotate(self, frame_id: int, info: dict) -> None:
        """Enricher results flow back into the live filmstrip (text read, objects found)."""
        for entry in self.recent:
            if entry.get("id") == frame_id:
                if "caption" in info:  # from the describer
                    entry["caption"] = (info.get("caption") or "")[:140]
                else:                  # from the enricher
                    entry["objects"] = info.get("objects", [])[:4]
                    entry["text"] = (info.get("text") or "")[:80]
                break

    # ---- inputs from the stream reader ----------------------------------
    def submit(self, frame: np.ndarray, ts: float) -> None:
        """Called for every decoded frame; only the newest one waits (older are dropped)."""
        with self._cond:
            self._pending = (frame, ts)
            self._cond.notify()

    def on_connect(self) -> None:
        self.session_id = self.db.start_session()
        self._last_kept = None
        self._seen.clear()
        self._burst = []

    def on_disconnect(self) -> None:
        self._flush_burst()
        self.db.end_session(self.session_id)
        self.session_id = None

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify()

    # ---- status for the dashboard -----------------------------------------
    def summary(self) -> dict:
        times = list(self._analysis_times)
        fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
        ms = list(self._process_ms)
        return {
            **self.stats,
            "analysis_fps": round(fps, 1),
            "process_ms": round(sum(ms) / len(ms), 1) if ms else 0.0,
            "face_detector": self.faces.method,
            "db": {"available": self.db.available, "error": self.db.error},
            "recent": list(self.recent),
        }

    # ---- worker loop --------------------------------------------------------
    def run(self) -> None:
        min_gap = 1.0 / max(config.ANALYSIS_FPS, 0.5)
        while not self._stop.is_set():
            with self._cond:
                while self._pending is None and not self._stop.is_set():
                    self._cond.wait(timeout=0.5)
                    if self._burst and time.time() - self._burst_start > config.BURST_SECONDS * 2:
                        break  # stream paused: decide on what we have
                item, self._pending = self._pending, None
            if self._stop.is_set():
                break
            if item is None:
                self._flush_burst()
                continue
            frame, ts = item
            if ts - self._last_analysis < min_gap:
                continue
            self._last_analysis = ts
            self._analyze(frame, ts)

    def _analyze(self, frame: np.ndarray, ts: float) -> None:
        small = imaging.small_copy(frame)
        q = imaging.measure(small)
        self.stats["analyzed"] += 1
        self._analysis_times.append(ts)
        if not self._burst:
            self._burst_start = ts
        self._burst.append(Candidate(frame, small, ts, q))
        if ts - self._burst_start >= config.BURST_SECONDS:
            self._flush_burst()

    def _flush_burst(self) -> None:
        if not self._burst:
            return
        best = max(self._burst, key=lambda c: c.q.sharpness)  # sharpest frame of the burst
        self._burst = []
        try:
            self._decide(best)
        except Exception as e:  # never let one bad frame stop the pipeline
            self._record(best.ts, f"error: {e}", kept=False)

    def _decide(self, c: Candidate) -> None:
        t0 = time.perf_counter()
        if c.q.brightness < 8 or c.q.sharpness < 3:
            self.stats["rejected"]["unusable"] += 1
            return self._record(c.ts, "unusable (lens covered / black)", kept=False)

        dh = imaging.dhash(c.small)
        hist = imaging.hsv_histogram(c.small)
        heartbeat = False
        if self._last_kept is None:
            reason, novelty = "first frame", 1.0
        else:
            bits = imaging.hamming(dh, self._last_kept["dhash"])
            hdist = imaging.histogram_distance(hist, self._last_kept["hist"])
            novelty = max(bits / 64, hdist)
            heartbeat = c.ts - self._last_kept["ts"] >= config.HEARTBEAT_SECONDS
            # walked back to something kept in the last 2 minutes? (e.g. pacing past the same door)
            seen_recently = any(c.ts - t < 120 and imaging.hamming(dh, h) <= 6 for t, h in self._seen)
            if (bits >= 12 or hdist >= 0.25) and seen_recently and not heartbeat:
                self.stats["rejected"]["duplicate"] += 1
                return self._record(c.ts, "already seen in the last 2 min", kept=False)
            if bits >= 12 or hdist >= 0.25:
                reason = f"new scene (Δ {novelty:.2f})"
            elif heartbeat:
                reason = f"heartbeat ({config.HEARTBEAT_SECONDS:.0f} s)"
            else:
                self.stats["rejected"]["duplicate"] += 1
                return self._record(c.ts, f"duplicate (Δ {novelty:.2f})", kept=False)

        if c.q.sharpness < 20 and not heartbeat:
            self.stats["rejected"]["too blurry"] += 1
            return self._record(c.ts, f"too blurry (sharpness {c.q.sharpness:.0f})", kept=False)

        if not self.db.available:
            self.stats["rejected"]["not stored (db offline)"] += 1
            return self._record(c.ts, "database offline — not stored", kept=False)

        # 4. enhance, 5. privacy
        enhanced, ops = imaging.enhance(c.frame, c.q)
        boxes = self.faces.detect(enhanced)
        stored = imaging.FaceBlurrer.pixelate(enhanced, boxes) if boxes else enhanced
        original = imaging.FaceBlurrer.pixelate(c.frame, boxes) if (ops and boxes) else (c.frame if ops else None)

        # 6. store
        captured = datetime.fromtimestamp(c.ts, tz=timezone.utc)
        day = captured.astimezone().strftime("%Y-%m-%d")
        stem = captured.astimezone().strftime("%H%M%S_%f")[:-3] + "_" + uuid.uuid4().hex[:6]
        folder = config.FRAMES_DIR / day
        folder.mkdir(parents=True, exist_ok=True)
        rel = lambda name: f"{day}/{name}"  # noqa: E731
        (folder / f"{stem}.jpg").write_bytes(imaging.encode_jpeg(stored, 88))
        (folder / f"{stem}_t.jpg").write_bytes(imaging.encode_jpeg(imaging.small_copy(stored, 360), 72))
        if original is not None:
            (folder / f"{stem}_o.jpg").write_bytes(imaging.encode_jpeg(original, 80))

        h, w = stored.shape[:2]
        frame_id = self.db.insert_frame({
            "session_id": self.session_id, "captured_at": captured,
            "image_path": rel(f"{stem}.jpg"), "thumb_path": rel(f"{stem}_t.jpg"),
            "original_path": rel(f"{stem}_o.jpg") if original is not None else None,
            "width": w, "height": h,
            "sharpness": round(c.q.sharpness, 1), "brightness": round(c.q.brightness, 1),
            "contrast": round(c.q.contrast, 1), "noise": round(c.q.noise, 2),
            "novelty": round(novelty, 3), "keep_reason": reason,
            "enhancements": ops, "faces_blurred": len(boxes), "hist": hist,
            "heading": compass.at(c.ts),   # which way the phone faced (for turn directions later)
        })

        self.on_stored(frame_id, stored)
        self._last_kept = {"dhash": dh, "hist": hist, "ts": c.ts}
        self._seen.append((c.ts, dh))
        self.stats["kept"] += 1
        self.stats["faces_blurred"] += len(boxes)
        for op in ops:
            self.stats["enhanced"][op] = self.stats["enhanced"].get(op, 0) + 1
        self._process_ms.append((time.perf_counter() - t0) * 1000)
        self._record(c.ts, reason, kept=True, extra={
            "id": frame_id, "thumb": f"/media/{rel(stem + '_t.jpg')}",
            "enhancements": ops, "faces_blurred": len(boxes),
        })

    def _record(self, ts: float, reason: str, kept: bool, extra: dict | None = None) -> None:
        entry = {"ts": ts, "reason": reason, "kept": kept, **(extra or {})}
        self.stats["last_decision"] = entry
        if kept:
            self.recent.appendleft(entry)


def run_retention(db: Database, frames_dir: Path, minutes: int, stop: threading.Event) -> None:
    """Privacy: every minute, delete frames older than the retention window (files + rows)."""
    while not stop.wait(60):
        for row in db.delete_expired(minutes):
            for key in ("image_path", "thumb_path", "original_path"):
                if row.get(key):
                    (frames_dir / row[key]).unlink(missing_ok=True)
