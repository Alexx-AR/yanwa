"""3.2 - Lebanese speech-to-text with Azure (ar-LB).

Whisper was trained mostly on formal Arabic and on other languages; Lebanese questions came out as
nonsense ("Víktá haki na de beneden"). Azure has a speech recogniser for Arabic as spoken in Lebanon
(locale ar-LB) on the same free student resource as the voice (5 audio hours / month).

Used ONLY for speech already meant for Yanwa (after the name, a tap, or during a conversation) -
other people's speech never leaves the laptop. Whisper still decides the language and handles
English, French and Spanish locally.

REST "short audio" API: one WAV (16 kHz, 16-bit, mono, < 60 s) in, best guess + confidence out.
"""
from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.request
import wave

import numpy as np


class AzureSTT:
    def __init__(self) -> None:
        self.key = os.getenv("AZURE_SPEECH_KEY", "").strip()
        self.region = os.getenv("AZURE_SPEECH_REGION", "uaenorth").strip().lower().replace(" ", "")
        self.enabled = bool(self.key) and os.getenv("WOL_AZURE_STT", "1") != "0"
        self.last_error: str | None = None

    @staticmethod
    def wav_bytes(pcm: np.ndarray, sr: int = 16000) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
        return buf.getvalue()

    def recognize(self, pcm: np.ndarray, locale: str = "ar-LB") -> dict | None:
        """-> {"text", "confidence"} or None when nothing was recognised. Raises on key/network errors."""
        url = (f"https://{self.region}.stt.speech.microsoft.com/speech/recognition/conversation/"
               f"cognitiveservices/v1?language={locale}&format=detailed&profanity=raw")
        req = urllib.request.Request(url, data=self.wav_bytes(pcm), method="POST", headers={
            "Ocp-Apim-Subscription-Key": self.key,
            "Content-Type": "audio/wav; codecs=audio/pcm; samplerate=16000",
            "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            self.last_error = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:120]}"
            raise RuntimeError(self.last_error) from None
        except (urllib.error.URLError, TimeoutError) as e:
            self.last_error = f"cannot reach {self.region}.stt.speech.microsoft.com ({getattr(e, 'reason', e)})"
            raise RuntimeError(self.last_error) from None
        self.last_error = None
        from .usage import usage
        usage.add("azure-stt", seconds=len(pcm) / 16000)     # free tier: 5 h/month, counted
        if data.get("RecognitionStatus") != "Success" or not data.get("NBest"):
            return None
        best = data["NBest"][0]
        return {"text": (best.get("Display") or data.get("DisplayText") or "").strip(),
                "confidence": float(best.get("Confidence", 0.0))}
