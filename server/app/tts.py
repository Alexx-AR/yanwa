"""Part 3 - speaking: answer text -> natural voice (MP3) with Azure AI Speech neural voices.

Why Azure: it is the only free option we found with a real *Lebanese* Arabic voice (ar-LB). The
student "F0" tier includes 0.5 million characters per month; an answer is ~100 characters.
Called through its plain REST API (no SDK to install). If Azure is not configured or fails, the
phone falls back to its own built-in voice (less natural, but it never stays silent).

3.1: the server tests Azure once at start-up, so a wrong key/region shows on the dashboard straight
away (with Azure's own error message) instead of silently failing on the first answer. Short
guidance phrases ("turn left") are cached, so they play without waiting for Azure again.
"""
from __future__ import annotations

import os
import re
import threading
import time
import urllib.error
import urllib.request
from xml.sax.saxutils import escape

VOICES = {
    "ar": ("ar-LB", os.getenv("AZURE_VOICE_AR", "ar-LB-LaylaNeural")),
    "en": ("en-US", os.getenv("AZURE_VOICE_EN", "en-US-JennyNeural")),
    "fr": ("fr-FR", os.getenv("AZURE_VOICE_FR", "fr-FR-DeniseNeural")),
    "es": ("es-ES", os.getenv("AZURE_VOICE_ES", "es-ES-ElviraNeural")),
}
# 3.6: the Lebanese voice can come from OpenAI's gpt-4o-mini-tts (deployed in Azure, paid from the
# student credit, ~$0.015 per minute). Unlike Layla it can be TOLD how to speak: a Beirut accent that
# mixes Arabic, French and English like Lebanese people do ("hi kifak, ça va?"). Layla stays as the
# free backup (and is used automatically when the daily credit limit is reached).
OPENAI_TTS_DEPLOYMENT = os.getenv("AZURE_OPENAI_TTS_DEPLOYMENT", "").strip()
# 3.6.1: Azure for Students can't create resources in East US 2, the only region with this model, so
# the same model is used straight from OpenAI (platform.openai.com, prepaid). The 2025-03-20 snapshot
# is asked for first: developers report the newer 2025-12-15 one ignores the style instructions.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_TTS_MODELS = [m for m in [os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts-2025-03-20").strip(), "gpt-4o-mini-tts"] if m]
OPENAI_TTS_LANGS = {x.strip() for x in os.getenv("WOL_OPENAI_TTS_LANGS", "ar").split(",") if x.strip()}
OPENAI_TTS_VOICE = os.getenv("WOL_OPENAI_TTS_VOICE", "coral")
LEBANESE_STYLE = os.getenv("WOL_LEBANESE_STYLE", (
    "Speak like a friendly young woman from Beirut, in everyday spoken Lebanese Arabic - never formal "
    "news Arabic. Lebanese people mix languages: pronounce French words (ça va, merci, bonjour, attention) "
    "with a natural French accent and English words (hi, ok, laptop, stop) naturally, exactly as written, "
    "in the same flowing sentence, like 'hi kifak, ça va?'. Warm, relaxed, clear, medium pace, short natural pauses. "
    "If a word mixes Latin letters and digits (Lebanese Arabizi, like 7abibi or 2albe), the digits are LETTERS "
    "(2 = glottal stop, 3 = ع, 5 = خ, 7 = ح, 9 = ق): never read them as numbers."))
OTHER_STYLE = "Speak warmly and clearly, like a helpful friend, at a calm medium pace."
RATE = os.getenv("WOL_VOICE_RATE", "-3%")    # 3.5: between the old +6% (too fast) and -10% (too slow)
PITCH = os.getenv("WOL_VOICE_PITCH", "+0%")
STYLED = {"en-US-JennyNeural": "chat", "en-US-AriaNeural": "chat"}  # voices with a conversational style
# BCP-47 tags the phone uses for its built-in voice when Azure isn't available
PHONE_LANG = {"ar": "ar-SA", "en": "en-US", "fr": "fr-FR", "es": "es-ES"}


class Speaker:
    def __init__(self) -> None:
        self.key = os.getenv("AZURE_SPEECH_KEY", "").strip()
        self.region = os.getenv("AZURE_SPEECH_REGION", "uaenorth").strip().lower().replace(" ", "")
        self.status = "testing Azure…" if self.key else "not configured: phone voice will be used"
        self.last_error: str | None = None
        self._cache: dict[tuple[str, str], bytes] = {}
        self._lock = threading.Lock()
        # 3.6: gpt-4o-mini-tts (optional)
        self.oa_endpoint = os.getenv("AZURE_OPENAI_TTS_ENDPOINT", os.getenv("AZURE_OPENAI_ENDPOINT", "")).strip()
        self.oa_key = os.getenv("AZURE_OPENAI_TTS_API_KEY", os.getenv("AZURE_OPENAI_API_KEY", "")).strip()
        self.oa_status = "not configured (Layla is used)" if not (OPENAI_TTS_DEPLOYMENT or OPENAI_API_KEY) \
            else "not tested yet"
        self._oa_model_i = 0
        self._oa_no_instructions = False
        self._oa_fails = 0
        self._oa_pause_until = 0.0         # 3.7.1: circuit breaker after a timeout
        self.last_engine = ""

    def available(self) -> bool:
        from .offline import offline
        if offline.on:
            return False        # 3.10 offline mode: the phone's own voice (cached sentences still come from disk)
        return bool(self.key) or self._openai_ready()

    def _openai_ready(self) -> bool:
        return bool(OPENAI_API_KEY) or bool(OPENAI_TTS_DEPLOYMENT and self.oa_endpoint and self.oa_key)

    def voice_name(self) -> str:
        if OPENAI_API_KEY:
            return f"OpenAI {OPENAI_TTS_MODELS[min(self._oa_model_i, len(OPENAI_TTS_MODELS) - 1)]}"
        return f"Azure {OPENAI_TTS_DEPLOYMENT}"

    def summary(self) -> dict:
        # (available() keeps trying after an error: a Wi-Fi hiccup shouldn't mute Yanwa for the session)
        return {"azure": self.status, "lebanese_voice": (f"{self.voice_name()}: {self.oa_status}")
                if self._openai_ready() else "Layla (Azure)"}

    def check(self) -> None:
        """Start-up test: one tiny phrase. Puts Azure's exact error on the dashboard if it fails."""
        if not self.key:
            return
        try:
            self.synthesize("OK", "en")
        except Exception:
            pass  # status already holds Azure's reason
        print(f"[voice] Azure text-to-speech: {self.status}", flush=True)

    def synthesize(self, text: str, lang: str, cache: bool = False) -> bytes:
        """-> MP3 bytes. Raises with a readable reason (the caller falls back to the phone voice)."""
        if cache and (lang, text) in self._cache:
            self.last_engine = "cache"
            return self._cache[(lang, text)]
        from .usage import usage
        fallback = False
        if lang in OPENAI_TTS_LANGS and self._openai_ready() and not usage.over_budget():
            if time.time() < self._oa_pause_until:
                fallback = True        # 3.7.1: OpenAI was unreachable a moment ago: don't wait 8 s again
            else:
                try:
                    audio = self._openai_tts(text, lang)
                    usage.add("gpt-4o-mini-tts", chars=len(text))
                    self._oa_fails = 0
                    self.last_engine = "openai"
                    if cache:
                        with self._lock:
                            self._cache[(lang, text)] = audio
                    return audio
                except Exception as e:
                    fallback = True
                    self._oa_fails += 1
                    pause = 60 if self._oa_fails < 3 else 180
                    self._oa_pause_until = time.time() + pause
                    print(f"[voice] gpt-4o-mini-tts failed ({e}); Layla for the next {pause} s", flush=True)
        if not self.key:
            raise RuntimeError("Azure Speech not configured")
        usage.add("azure-tts", chars=len(text))     # free tier: 0.5 M characters/month, counted
        locale, voice = VOICES.get(lang, VOICES["en"])
        # 3.4: slower, with short pauses between sentences - it sounded rushed and robotic.
        # Jenny (English) also gets her "chat" speaking style, which sounds like a person talking.
        body = escape(text)
        body = re.sub(r"([.!?؟،,])\s+", lambda m: m.group(1) + ("<break time='250ms'/>" if m.group(1) in ".!?؟" else
                                                                  "<break time='120ms'/>"), body)
        inner = f"<prosody rate='{RATE}' pitch='{PITCH}'>{body}</prosody>"
        if voice in STYLED:
            inner = f"<mstts:express-as style='{STYLED[voice]}'>{inner}</mstts:express-as>"
        ssml = (f"<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' "
                f"xmlns:mstts='https://www.w3.org/2001/mstts' xml:lang='{locale}'>"
                f"<voice name='{voice}'>{inner}</voice></speak>")
        req = urllib.request.Request(
            f"https://{self.region}.tts.speech.microsoft.com/cognitiveservices/v1",
            data=ssml.encode("utf-8"), method="POST",
            headers={"Ocp-Apim-Subscription-Key": self.key,
                     "Content-Type": "application/ssml+xml",
                     # smaller than 24 kHz/48 kbps: arrives and starts playing sooner; still clear speech
                     "X-Microsoft-OutputFormat": "audio-16khz-32kbitrate-mono-mp3",
                     "User-Agent": "world-out-loud"})
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                audio = r.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:160].strip()
            hint = {401: "wrong AZURE_SPEECH_KEY, or the key belongs to another region than AZURE_SPEECH_REGION",
                    403: "key not allowed (resource disabled or quota used up)",
                    429: "too many requests on the free tier: wait a minute",
                    400: f"Azure rejected the request (voice {voice} unavailable?)"}.get(e.code, body or "")
            self.last_error = f"HTTP {e.code}: {hint}"
            self.status = f"error: {self.last_error}"
            raise RuntimeError(self.last_error) from None
        except (urllib.error.URLError, TimeoutError) as e:
            self.last_error = (f"cannot reach {self.region}.tts.speech.microsoft.com "
                               f"({getattr(e, 'reason', e)}) - check AZURE_SPEECH_REGION / internet")
            self.status = f"error: {self.last_error}"
            raise RuntimeError(self.last_error) from None
        if not audio:
            raise RuntimeError("Azure returned empty audio")
        self.last_error = None
        if not self.status.startswith("ready"):
            self.status = f"ready (Azure, {self.region})"
        # 3.7.1: a Layla stand-in (OpenAI was slow) is NOT kept: next time the Lebanese voice is tried again
        if cache and not fallback:
            with self._lock:
                self._cache[(lang, text)] = audio
        self.last_engine = "azure-fallback" if fallback else "azure"
        return audio

    # ------------------------------------------------------------------ 3.6: gpt-4o-mini-tts
    def _openai_tts(self, text: str, lang: str) -> bytes:
        if OPENAI_API_KEY:
            return self._openai_direct(text, lang)
        import json
        body = {"model": OPENAI_TTS_DEPLOYMENT, "input": text, "voice": OPENAI_TTS_VOICE, "response_format": "mp3"}
        if not self._oa_no_instructions:
            body["instructions"] = LEBANESE_STYLE if lang == "ar" else OTHER_STYLE
        base = self.oa_endpoint.rstrip("/")
        for suffix in ("/openai/v1", "/openai/v1/"):
            if base.endswith(suffix.rstrip("/")):
                base = base[: -len(suffix.rstrip("/"))]
        urls = [f"{base}/openai/deployments/{OPENAI_TTS_DEPLOYMENT}/audio/speech?api-version=2025-03-01-preview",
                f"{base}/openai/v1/audio/speech"]
        last = None
        # with the accent instructions on both URL styles first; without them only as a last resort
        plan = [(u, True) for u in urls] + [(u, False) for u in urls] if not self._oa_no_instructions \
            else [(u, False) for u in urls]
        skip: set[str] = set()
        for url, with_instr in plan:
            if url in skip:
                continue
            b = dict(body)
            if not with_instr:
                b.pop("instructions", None)
            req = urllib.request.Request(url, data=json.dumps(b).encode(), method="POST",
                                         headers={"api-key": self.oa_key, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=min(15.0, 6.0 + len(text) / 40)) as r:
                    audio = r.read()
                if not with_instr and "instructions" in body:
                    self._oa_no_instructions = True
                    self.oa_status = "ready (WITHOUT accent instructions: this API version refuses them)"
                elif not self.oa_status.startswith("ready"):
                    self.oa_status = "ready (Lebanese style instructions on)"
                return audio
            except urllib.error.HTTPError as e:
                detail = " ".join(e.read().decode("utf-8", "replace").split())[:200]
                last = RuntimeError(f"HTTP {e.code}: {detail}")
                if e.code == 400 and "instruction" in detail.lower():
                    continue                    # try the other URL, then without instructions
                if e.code in (404, 400):
                    skip.add(url)               # this URL style doesn't exist here
                    continue
                self.oa_status = f"error: {last}"
                raise last from None
            except (urllib.error.URLError, TimeoutError) as e:
                last = RuntimeError(f"cannot reach {base} ({getattr(e, 'reason', e)})")
                self.oa_status = f"error: {last}"
                raise last from None
        self.oa_status = f"error: {last}"
        raise last or RuntimeError("gpt-4o-mini-tts failed")

    def check_openai(self) -> None:
        if not self._openai_ready():
            return
        try:
            self._openai_tts("هلا! كيفك، ça va؟", "ar")
        except Exception:
            pass
        print(f"[voice] Lebanese voice (gpt-4o-mini-tts): {self.oa_status}", flush=True)

    def _openai_direct(self, text: str, lang: str) -> bytes:
        """3.6.1: api.openai.com/v1/audio/speech (Bearer key). Tries the 2025-03-20 snapshot, then the alias."""
        import json
        last = None
        while self._oa_model_i < len(OPENAI_TTS_MODELS):
            model = OPENAI_TTS_MODELS[self._oa_model_i]
            for with_instr in ([True, False] if not self._oa_no_instructions else [False]):
                body = {"model": model, "input": text, "voice": OPENAI_TTS_VOICE, "response_format": "mp3"}
                if with_instr:
                    body["instructions"] = LEBANESE_STYLE if lang == "ar" else OTHER_STYLE
                req = urllib.request.Request("https://api.openai.com/v1/audio/speech", data=json.dumps(body).encode(),
                                             method="POST", headers={"Authorization": f"Bearer {OPENAI_API_KEY}",
                                                                     "Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=min(15.0, 6.0 + len(text) / 40)) as r:
                        audio = r.read()
                    if not with_instr:
                        self._oa_no_instructions = True
                    self.oa_status = "ready" + (" (Lebanese style instructions on)" if with_instr else
                                                " (WITHOUT style instructions: refused)")
                    return audio
                except urllib.error.HTTPError as e:
                    detail = " ".join(e.read().decode("utf-8", "replace").split())[:200]
                    last = RuntimeError(f"HTTP {e.code}: {detail}")
                    hint = {401: "wrong OPENAI_API_KEY", 429: "no credit left on platform.openai.com, or too many "
                            "requests (check Billing)", 403: "this key/project isn't allowed to use the model"}
                    if e.code == 400 and "instruction" in detail.lower() and with_instr:
                        continue                         # same model, without instructions
                    if e.code in (400, 404) and "model" in detail.lower():
                        break                            # this snapshot is gone: try the next model name
                    self.oa_status = f"error: HTTP {e.code} - {hint.get(e.code, detail)}"
                    raise RuntimeError(self.oa_status) from None
                except (urllib.error.URLError, TimeoutError) as e:
                    self.oa_status = f"error: cannot reach api.openai.com ({getattr(e, 'reason', e)})"
                    raise RuntimeError(self.oa_status) from None
            self._oa_model_i += 1
        self.oa_status = f"error: {last}"
        raise last or RuntimeError("OpenAI voice failed")
