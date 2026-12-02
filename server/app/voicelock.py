"""3.5 - voice lock: in a noisy place (a coffee shop), only listen to the owner's voice.

Speaker VERIFICATION, not identification: there is exactly one enrolled voice - the user's own, on
their request - and the only question is "is this the owner, yes or no?". Like Face ID unlocking
your own phone. Nobody else's voice is stored or identified; other people are simply ignored.

How:
  * WavLM-Base-Plus-SV (Microsoft) turns an utterance into a 512-number "voiceprint" (an x-vector).
    Same person -> vectors point the same way (cosine similarity close to 1).
  * Enrolment: the user reads a few sentences (~20 s). The average of their voiceprints is saved
    (data/voiceprint.npz - numbers only, no audio). The threshold is set from how similar their own
    sentences were to each other, so it adapts to the phone's microphone.
  * Later, every utterance longer than 0.7 s is compared; below the threshold -> "someone else".
    Very short commands ("stop", "Yanwa") are too short to verify and are always accepted.
  * "Forget my voice" deletes the file.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from . import config

PATH = Path(config.DATA_DIR) / "voiceprint.npz"
ENROLL_SECONDS = 90.0   # 3.8.2: repeat-after-me takes longer than reading
ENROLL_MIN = 3   # 3.8.2: 4 spoken sentences, one may be missed


class VoiceLock:
    def __init__(self) -> None:
        self.enabled = os.getenv("WOL_VOICE_LOCK", "1") != "0"
        self.centroid: np.ndarray | None = None
        self.threshold = 0.80
        self.enrolling_until = 0.0
        self._samples: list[np.ndarray] = []
        self.last_score: float | None = None
        self._load()

    def _load(self) -> None:
        try:
            if PATH.exists():
                d = np.load(PATH)
                self.centroid, self.threshold = d["centroid"], min(0.70, float(d["threshold"]))
                self._samples_kept = d["samples"] if "samples" in d.files else None
        except Exception as e:
            print(f"[voice lock] could not read {PATH.name}: {e}", flush=True)

    def active(self) -> bool:
        return self.enabled and self.centroid is not None and not self.enrolling()

    def enrolling(self) -> bool:
        return time.time() < self.enrolling_until

    def start(self) -> None:
        self._samples = []
        self.enrolling_until = time.time() + ENROLL_SECONDS

    def add(self, vp: list | None) -> int:
        if vp is not None:
            self._samples.append(np.asarray(vp, np.float32))
        return len(self._samples)

    def finish(self) -> bool:
        self.enrolling_until = 0.0
        if len(self._samples) < ENROLL_MIN:
            return False
        X = np.stack(self._samples)
        c = X.mean(0)
        c /= np.linalg.norm(c) + 1e-9
        sims = X @ c
        # accept voices about as similar as the owner's own sentences were (minus a margin)
        # noise lowers the match a little, so leave room below the owner's own average
        forced = os.getenv("WOL_VOICE_LOCK_THRESHOLD", "").strip()
        # 3.8.2: never above 0.70. The test: learned at 0.79, then the owner himself scored 0.69 from 1 m away
        # with people talking -> "another person's voice", and Yanwa stopped answering him.
        self.threshold = float(forced) if forced else float(np.clip(sims.mean() - 0.15, 0.55, 0.70))
        self._samples_kept = X
        self.centroid = c
        PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(PATH, centroid=c, threshold=self.threshold, samples=X)
        print(f"[voice lock] learned the owner's voice from {len(X)} sentences "
              f"(self-similarity {sims.mean():.2f} ± {sims.std():.2f}, threshold {self.threshold:.2f})", flush=True)
        return True

    def forget(self) -> None:
        self.centroid = None
        self._samples_kept = None
        try:
            PATH.unlink()
        except FileNotFoundError:
            pass

    def is_owner(self, vp: list | None) -> bool | None:
        """True / False, or None when the utterance was too short to tell."""
        if not self.active() or vp is None:
            return None
        v = np.asarray(vp, np.float32)
        score = float(np.dot(v, self.centroid))
        X = getattr(self, "_samples_kept", None)
        if X is not None and len(X):
            # 3.8.2: also compare with each learned sentence (best 2): a voice that sounds like ONE way the owner
            # said something still counts, so noise lowers the score less
            sims = np.sort(X @ v / (np.linalg.norm(X, axis=1) * (np.linalg.norm(v) + 1e-9) + 1e-9))[::-1]
            score = max(score, float(sims[:2].mean()))
        self.last_score = score
        return self.last_score >= self.threshold

    def summary(self, model_status: str) -> str:
        if not self.enabled:
            return "off"
        if self.enrolling():
            return f"learning your voice ({len(self._samples)} sentences)"
        if self.centroid is None:
            return f"not set up - say \"learn my voice\" (model: {model_status})"
        s = f", last match {self.last_score:.2f}" if self.last_score is not None else ""
        return f"on (threshold {self.threshold:.2f}{s})"
