"""Runs the understanding models on every stored frame, in the background.

Frame selection stays fast (it never waits for the GPU): it stores the frame and drops
it in this queue. The enricher then reads its text (OCR), finds objects, computes its
meaning vector, and updates the database row. Frames stored while the models were
still loading are picked up automatically ("backfill").
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Callable

import cv2
import numpy as np

from . import config
from .db import Database
from .models import ModelHub


class Enricher(threading.Thread):
    def __init__(self, db: Database, hub: ModelHub):
        super().__init__(daemon=True, name="enricher")
        self.db = db
        self.hub = hub
        self.q: queue.Queue[tuple[int, np.ndarray | None]] = queue.Queue(maxsize=300)
        self._stop = threading.Event()
        self._ms: dict[str, deque[float]] = {k: deque(maxlen=30) for k in ("ocr", "objects", "embedding")}
        self.done = 0
        self.dropped = 0
        self.last: dict | None = None
        self.listeners: list[Callable[[int, dict], None]] = []  # e.g. warnings, football (Part 4)

    def submit(self, frame_id: int | None, img: np.ndarray) -> None:
        if frame_id is None:
            return
        try:
            self.q.put_nowait((frame_id, img))
        except queue.Full:
            self.dropped += 1

    def stop(self) -> None:
        self._stop.set()

    def summary(self) -> dict:
        avg = {k: round(sum(v) / len(v), 1) if v else 0.0 for k, v in self._ms.items()}
        return {"done": self.done, "queue": self.q.qsize(), "dropped": self.dropped, "avg_ms": avg, "last": self.last}

    # ------------------------------------------------------------------
    def run(self) -> None:
        self.hub.ready.wait()
        self._backfill()
        while not self._stop.is_set():
            try:
                frame_id, img = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._process(frame_id, img)
            except Exception as e:
                print(f"[enricher] frame {frame_id}: {e}", flush=True)

    def _backfill(self) -> None:
        for _ in range(60):  # wait up to ~60 s for the database
            if self.db.available:
                break
            time.sleep(1)
        rows = self.db.frames_to_enrich()
        for row in reversed(rows):  # oldest first
            self.submit(row["id"], None)  # image is loaded from disk when processed
        if rows:
            print(f"[enricher] backfilling {len(rows)} stored frames", flush=True)

    def _load(self, frame_id: int) -> np.ndarray | None:
        row = self.db.get_frame(frame_id)
        if not row:
            return None  # deleted by retention meanwhile
        path = config.FRAMES_DIR / row["image_path"]
        if not path.exists():
            return None
        # np.fromfile + imdecode works with any Windows path (spaces, non-ASCII)
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)

    def _process(self, frame_id: int, img: np.ndarray | None) -> None:
        if img is None:
            img = self._load(frame_id)
            if img is None:
                return
        t = time.perf_counter()
        texts = self.hub.read_text(img)
        t_ocr = time.perf_counter()
        dets = self.hub.detect(img)
        t_det = time.perf_counter()
        emb = self.hub.embed_image(img)
        t_emb = time.perf_counter()

        if self.hub.is_ready("ocr"):
            self._ms["ocr"].append((t_ocr - t) * 1000)
        if self.hub.is_ready("detector"):
            self._ms["objects"].append((t_det - t_ocr) * 1000)
        if emb is not None:
            self._ms["embedding"].append((t_emb - t_det) * 1000)

        ocr_text = " | ".join(x.text for x in texts) or None
        ocr_conf = round(float(np.mean([x.conf for x in texts])), 3) if texts else None
        items = [{"text": x.text, "conf": x.conf, "box": x.box, "lang": x.lang} for x in texts]
        objects = [{"label": d.label, "conf": d.conf, "box": d.box} for d in dets]
        self.db.update_enrichment(frame_id, ocr_text, ocr_conf, items, objects, emb)

        self.done += 1
        result = {"id": frame_id, "text": ocr_text, "objects": list(dict.fromkeys(o["label"] for o in objects)),  # unique, best first
                  "ms": round((t_emb - t) * 1000, 1)}
        self.last = result
        for fn in self.listeners:
            try:
                fn(frame_id, {**result, "items": items, "detections": objects})
            except Exception as e:
                print(f"[enricher] listener failed: {e}", flush=True)
