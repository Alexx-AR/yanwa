"""Checks every cloud service Yanwa uses, and prints ONLY the results (never a key).

Run from the server folder:   .venv\\Scripts\\python.exe -m app.check_keys
(or scripts\\check-keys.ps1). Takes ~10 s.

1. Azure voice (text-to-speech): a Lebanese sentence with ar-LB-LaylaNeural, an English one with Jenny.
2. Azure listening (speech-to-text, ar-LB): the Lebanese audio from step 1 is sent back to be
   transcribed - a "loopback" test that proves the key, the region and Lebanese recognition work.
3. Bedrock: a one-word reply from the answer model.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import time


def load_env() -> None:
    from . import config  # noqa: F401  (reads the project's .env, exactly like the server does)


def show(ok: bool, name: str, detail: str) -> None:
    mark = "OK  " if ok else "FAIL"
    print(f"  [{mark}] {name}: {detail}", flush=True)


def main() -> int:
    load_env()
    from .tts import Speaker
    from .azure_stt import AzureSTT

    print("\nYanwa - checking cloud services (keys are never printed)\n")
    key = os.getenv("AZURE_SPEECH_KEY", "").strip()
    region = os.getenv("AZURE_SPEECH_REGION", "")
    print(f"  Azure key present: {'yes' if key else 'NO'} ({len(key)} characters; a real key has 32 or 84)")
    print(f"  Azure region as written: '{region}'")

    sp = Speaker()
    print(f"  Azure region used: '{sp.region}'\n")
    failures = 0
    audio_ar = None
    for lang, text in (("ar", "مرحبا، أنا يانوا. شو بدّك تعرف؟"), ("en", "Hello, I am Yanwa.")):
        t0 = time.perf_counter()
        try:
            audio = sp.synthesize(text, lang)
            show(True, f"voice {lang}", f"{len(audio) // 1024} KB of speech in {round((time.perf_counter() - t0) * 1000)} ms")
            if lang == "ar":
                audio_ar = audio
        except Exception as e:
            failures += 1
            show(False, f"voice {lang}", str(e))

    stt = AzureSTT()
    if audio_ar is not None:
        try:
            import av
            import io
            import numpy as np
            c = av.open(io.BytesIO(audio_ar))
            rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
            pcm = np.concatenate([f.to_ndarray().reshape(-1) for fr in c.decode(audio=0) for f in rs.resample(fr)])
            t0 = time.perf_counter()
            r = stt.recognize(pcm.astype(np.float32) / 32768.0, "ar-LB")
            show(bool(r and r["text"]), "listening ar-LB", f"heard '{r['text']}' (confidence {r['confidence']:.2f}) "
                 f"in {round((time.perf_counter() - t0) * 1000)} ms" if r else "nothing recognised")
        except Exception as e:
            failures += 1
            show(False, "listening ar-LB", str(e))
    else:
        show(False, "listening ar-LB", "skipped (voice failed, same key and region)")

    if os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_DEPLOYMENT"):
        try:
            from .brain import Brain

            class _N:
                available = False
            b = Brain(_N(), None, None)
            dep = os.getenv("AZURE_OPENAI_DEPLOYMENT")
            t0 = time.perf_counter()
            raw = b._aoai_call(dep, 'Translate to Lebanese Arabic in Arabizi (WhatsApp style) and reply as JSON '
                                    '{"answer": "..."}: "Hi, how are you? Where are you going later?"', [],
                               max_tokens=60 if not dep.startswith("gpt-5") else 400)
            show(True, f"Azure OpenAI ({dep})", f"{round((time.perf_counter() - t0) * 1000)} ms - {raw.strip()[:90]}")
            print(f"         endpoint used: {b.aoai_endpoint}")
        except Exception as e:
            failures += 1
            show(False, f"Azure OpenAI ({os.getenv('AZURE_OPENAI_DEPLOYMENT')})", str(e)[:200])
    else:
        print("  [ -- ] Azure OpenAI: not configured (optional - see README Part 3.5)")

    try:
        from .brain import Brain

        class _Nothing:  # the check doesn't need the database or the vision models
            available = False

        b = Brain(_Nothing(), None, None)
        if not any(k == "bedrock" for k, _ in b.chain):
            show(False, "Bedrock", "BEDROCK_API_KEY missing in .env (answers will use the offline model)")
            failures += 1
        else:
            b.check("bedrock")
            ok = b.status.startswith("ready")
            failures += 0 if ok else 1
            show(ok, "Bedrock", b.status)
    except Exception as e:
        failures += 1
        show(False, "Bedrock", str(e))

    # 3.6: the steerable Lebanese voice (optional)
    if sp._openai_ready():
        try:
            audio = sp._openai_tts("Hi! كيفك، ça va؟ أنا Yanwa.", "ar")
            out = Path(__file__).resolve().parents[2] / "data" / "lebanese-voice-test.mp3"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(audio)
            show(True, f"Lebanese voice ({sp.voice_name()})", f"{sp.oa_status} - listen to {out}")
        except Exception as e:
            failures += 1
            show(False, f"Lebanese voice ({sp.voice_name()})", str(e)[:220])
    else:
        print("  [ -- ] Lebanese voice (OpenAI): not configured (optional - Layla is used; see README Part 3.6)")

    from .usage import usage
    u = usage.summary()
    print(f"\n  Credit used by Yanwa (estimate): ${u['today_usd']:.3f} today (limit ${u['daily_limit_usd']:.2f}), "
          f"${u['total_usd']:.2f} in total")

    print("\nAll good." if not failures else
          "\nFix the FAIL lines: usually the key is from another resource/region, or has a space or quote around it.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
