"""Reads the phone's live video from MediaMTX (RTSP) in a background thread.

Part 1 only measures the stream (fps, resolution, sharpness, brightness) and keeps
the latest frame. Later parts plug the frame-selection / OCR / detection pipeline
into `on_frame`.

Decoding uses PyAV (FFmpeg) rather than cv2.VideoCapture: WebRTC starts at a low
resolution and ramps up as bandwidth allows, and cv2.VideoCapture keeps the size of
the *first* frame, silently downscaling every later frame to it (we measured
180x320 on a stream that was really HD). PyAV returns every frame at its true size.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, asdict

import av
import cv2
import numpy as np

# RTSP over TCP (no packet loss on localhost) with minimal buffering for low latency.
AV_OPTIONS = {"rtsp_transport": "tcp", "fflags": "nobuffer", "flags": "low_delay"}


@dataclass
class StreamStatus:
    online: bool = False
    fps: float = 0.0
    width: int = 0
    height: int = 0
    frames_received: int = 0
    sharpness: float = 0.0      # variance of the Laplacian: higher = sharper
    brightness: float = 0.0     # mean gray level, 0..255
    contrast: float = 0.0       # std of gray level
    last_frame_age_ms: int = -1
    connected_since: float = 0.0
    rotation: int = 0           # degrees clockwise applied to make frames upright
    behind_ms: int = 0          # 3.2: how far the AI's view lags behind the phone's stream
    skipped_to_catch_up: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def measure_quality(frame: np.ndarray) -> tuple[float, float, float]:
    """Cheap quality metrics on a downscaled grayscale copy.

    - sharpness: variance of the Laplacian (edge energy). Blurry frames score low.
    - brightness: mean intensity (dark scenes score low).
    - contrast: standard deviation of intensity (flat/washed-out scenes score low).
    """
    h, w = frame.shape[:2]
    scale = 320 / max(w, 1)
    small = cv2.resize(frame, (320, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return sharpness, float(gray.mean()), float(gray.std())


_ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotate_upright(frame: np.ndarray, degrees_cw: int) -> np.ndarray:
    """Rotate a frame so the scene is upright (the phone reports which way gravity points)."""
    code = _ROTATIONS.get(degrees_cw % 360)
    return cv2.rotate(frame, code) if code is not None else frame


class StreamReader(threading.Thread):
    def __init__(self, url: str):
        super().__init__(daemon=True, name="stream-reader")
        self.url = url
        self.status = StreamStatus()
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._latest_ts = 0.0
        self._latest_id = 0
        self._jpeg_cache: tuple[int, bytes] | None = None
        self._stop = threading.Event()
        self._times: deque[float] = deque(maxlen=60)
        self.rotation = 0  # set by the API from the phone's motion sensor (0/90/180/270)

    # ---- public API -------------------------------------------------------
    def latest_frame(self) -> tuple[np.ndarray, float] | None:
        """Part 3: the newest upright frame (a copy) and when it arrived."""
        with self._lock:
            if self._latest is None or time.time() - self._latest_ts > 3:
                return None
            return self._latest.copy(), self._latest_ts

    def snapshot_jpeg(self, quality: int = 80) -> bytes | None:
        with self._lock:
            if self._latest is None:
                return None
            if self._jpeg_cache and self._jpeg_cache[0] == self._latest_id:
                return self._jpeg_cache[1]
            ok, buf = cv2.imencode(".jpg", self._latest, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                return None
            self._jpeg_cache = (self._latest_id, buf.tobytes())
            return self._jpeg_cache[1]

    def get_status(self) -> dict:
        with self._lock:
            s = StreamStatus(**self.status.to_dict())
            if self._latest_ts:
                s.last_frame_age_ms = int((time.time() - self._latest_ts) * 1000)
            # Consider the stream offline if no frame arrived for 3 seconds.
            if s.last_frame_age_ms > 3000:
                s.online, s.fps = False, 0.0
            return s.to_dict()

    def stop(self) -> None:
        self._stop.set()

    # ---- hooks (set by main.py) ---------------------------------------------
    on_frame = staticmethod(lambda frame, ts: None)   # every decoded, upright frame
    on_connect = staticmethod(lambda: None)           # phone started streaming
    on_disconnect = staticmethod(lambda: None)        # phone stopped streaming
    on_audio = staticmethod(lambda pcm, ts: None)     # Part 3: 16 kHz mono float32 microphone audio


    def _handle_video(self, decoded) -> None:
        frame = rotate_upright(decoded.to_ndarray(format="bgr24"), self.rotation)
        now = time.time()
        self._times.append(now)
        n = self.status.frames_received + 1

        metrics = None
        if n % 5 == 1:  # quality metrics on every 5th frame is plenty
            metrics = measure_quality(frame)

        with self._lock:
            self._latest = frame
            self._latest_ts = now
            self._latest_id = n
            s = self.status
            s.online = True
            s.frames_received = n
            s.height, s.width = frame.shape[:2]
            s.rotation = self.rotation
            if len(self._times) > 1:
                span = self._times[-1] - self._times[0]
                s.fps = round((len(self._times) - 1) / span, 1) if span > 0 else 0.0
            if metrics:
                s.sharpness, s.brightness, s.contrast = (round(m, 1) for m in metrics)

        self.on_frame(frame, now)

    # ---- thread loop ------------------------------------------------------
    def run(self) -> None:
        while not self._stop.is_set():
            try:
                container = av.open(self.url, options=AV_OPTIONS, timeout=(5.0, 5.0))
            except Exception:
                time.sleep(1.0)  # phone not streaming yet; try again
                continue

            with self._lock:
                self.status.online = True
                self.status.connected_since = time.time()
            self._times.clear()
            self.on_connect()

            try:
                video = container.streams.video[0]
                # Part 3: the phone's microphone travels in the same WebRTC stream (Opus). We read
                # both streams packet by packet and resample the audio to 16 kHz mono for speech.
                audio = container.streams.audio[0] if container.streams.audio else None
                resampler = av.AudioResampler(format="s16", layout="mono", rate=16000) if audio else None
                streams = [video] + ([audio] if audio else [])
                offset = None   # wall clock minus stream clock, at its smallest = "no delay"
                skip_from: float | None = None
                last_handed = 0.0
                for packet in container.demux(*streams):
                    if self._stop.is_set():
                        break
                    if packet.stream.type == "audio":
                        for af in packet.decode():
                            for rf in resampler.resample(af):
                                pcm = rf.to_ndarray().reshape(-1).astype(np.float32) / 32768.0
                                self.on_audio(pcm, time.time())
                        continue
                    for decoded in packet.decode():
                        # 3.2: never fall behind. If converting/handing on frames is slower than the
                        # stream for a moment (busy CPU), frames queue up and EVERYTHING the AI sees
                        # gets older and older. So: measure the delay, and when it grows, still decode
                        # (needed for the next frames) but skip the rest until we've caught up.
                        now = time.time()
                        if decoded.time is not None:
                            d = now - decoded.time
                            offset = d if offset is None else min(offset, d)
                            behind = d - offset
                            self.status.behind_ms = int(behind * 1000)
                            if behind > 0.15:
                                # 3.8.2: a Wi-Fi hiccup can make the WHOLE stream arrive later from then on
                                # (a new normal delay). Before, that skipped EVERY frame for up to ~30 s
                                # ("depth 18 s old", the guide seeing nothing). Now: skip at most 1 s, always
                                # pass on a frame every 0.25 s, then accept the new delay as normal.
                                skip_from = skip_from or now
                                if now - skip_from < 1.0 and now - last_handed < 0.25:
                                    self.status.skipped_to_catch_up += 1
                                    offset += 0.0005  # forgive slow drift between the two clocks
                                    continue
                                if now - skip_from >= 1.0:
                                    offset, skip_from = d, None
                            else:
                                skip_from = None
                        last_handed = now
                        self._handle_video(decoded)
            except Exception:
                pass  # stream ended or network hiccup; reconnect below
            finally:
                container.close()
                with self._lock:
                    self.status.online = False
                    self.status.fps = 0.0
                self.on_disconnect()
