"""Part 3.1 - speech-to-text in its OWN PROCESS.

Why a separate process: Python runs one thread's Python code at a time (the GIL). Whisper's
token-by-token decoding is Python-heavy, so in the same process it kept pausing the video reader
-> the stream stuttered. A separate process has its own interpreter and lock, so video and speech
no longer compete. Audio goes in and text comes out through multiprocessing queues.

Language: Whisper scores our four languages (en, ar, fr, es). If the top two are close (e.g.
Lebanese Arabic vs English - Lebanese mixes in English and French words), we transcribe BOTH ways
and keep the version Whisper is more confident in (higher average log-probability per token).
That fixed "fik tehke ma3e lebnene?" being written as "Víktá haki na de beneden" in English.
The average log-probability is also how we detect "I didn't understand" (too low = ask to repeat).

Must not import the rest of the app: on Windows a child process re-imports this module from scratch.
"""
from __future__ import annotations

import os
import time

SR = 16000
# 3.7: German and Russian added (the professor speaks both). They are only accepted when Whisper is quite
# sure (STRICT), so Lebanese mixed with English isn't suddenly "heard" as Russian. WOL_LANGS removes some.
LANGS = tuple(l for l in os.getenv("WOL_LANGS", "en,ar,fr,es,de,ru").replace(" ", "").split(",")
              if l in ("en", "ar", "fr", "es", "de", "ru")) or ("en", "ar", "fr", "es")
STRICT = {"de": 0.8, "ru": 0.8}   # 3.7.1: counting "1, 2, 3" was heard as German at 0.6
AMBIGUOUS = 0.20  # second language at least this likely -> try both
# Things Whisper "hears" in silence or noise (it was trained on subtitles): never treat as speech.
HALLUCINATIONS = {"thank you.", "thanks for watching!", "thank you for watching.", "you", "bye.",
                  "شكرا", "شكراً", "اشتركوا في القناة", "sous-titrage st' 501", "merci.", "gracias.",
                  "sous-titres réalisés par la communauté d'amara.org",
                  "sous-titrage société radio-canada", "sous-titrage société radio-canada.", "sous-titrage st'501", "subtítulos realizados por la comunidad de amara.org"}


def run(in_q, out_q, model_id: str, cache_dir: str, fake: bool, fake_text: str) -> None:
    if fake:
        out_q.put(("status", "ready (fake)"))
        while True:
            item = in_q.get()
            if item is None:
                return
            uid, _pcm = item
            lang = "ar" if any("\u0600" <= ch <= "\u06ff" for ch in fake_text) else "en"
            out_q.put(("result", uid, fake_text, lang, -0.2, 5.0, {lang: 0.9}, None))
    try:
        import numpy as np
        import torch

        torch.set_num_threads(2)  # leave the CPU cores to the video decoder and the browser
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        out_q.put(("status", "loading"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        proc = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype, cache_dir=cache_dir).to(device).eval()
        gc = model.generation_config
        lang_ids = {l: gc.lang_to_id[f"<|{l}|>"] for l in LANGS}
        prompt = proc.get_prompt_ids("Yanwa", return_tensors="pt").to(device)
        start = torch.tensor([[gc.decoder_start_token_id]], device=device)
    except Exception as e:
        out_q.put(("status", "error: " + str(e).splitlines()[0][:200]))
        return

    transcribe_id = gc.task_to_id["transcribe"]
    no_ts_id = gc.no_timestamps_token_id
    preferred = os.getenv("WOL_PREFERRED_LANG", "ar").strip().lower()

    def decode(feats, lang: str) -> tuple[str, float]:
        """-> (text, average log-probability per token). Same generate() call as Part 3; then ONE
        teacher-forced pass scores exactly the tokens written (robust across transformers versions)."""
        seq = model.generate(feats, language=lang, task="transcribe", prompt_ids=prompt, max_new_tokens=160)
        text = proc.batch_decode(seq, skip_special_tokens=True)[0].strip()
        text_ids = [t for t in seq[0].tolist() if t < gc.eos_token_id]  # plain text tokens only
        if not text_ids:
            return "", -9.0
        prefix = [gc.decoder_start_token_id, lang_ids[lang], transcribe_id, no_ts_id]
        ids = prefix + text_ids + [gc.eos_token_id]
        logits = model(input_features=feats, decoder_input_ids=torch.tensor([ids], device=device)).logits[0]
        lp = torch.log_softmax(logits[len(prefix) - 1:-1].float(), -1)
        target = torch.tensor(ids[len(prefix):], device=device)
        return text, float(lp.gather(1, target[:, None]).mean())

    def transcribe(pcm) -> tuple[str, str, float, dict]:
        with torch.inference_mode():
            feats = proc(pcm, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype)
            logits = model(input_features=feats, decoder_input_ids=start).logits[0, -1]
            l4 = torch.stack([logits[lang_ids[l]] for l in LANGS]).float()
            probs = torch.softmax(l4, 0).tolist()
            ranked = sorted(zip(LANGS, probs), key=lambda x: -x[1])
            allowed = [(l, p) for l, p in ranked if p >= STRICT.get(l, 0.0)] or ranked[:1]
            candidates = [allowed[0][0]] + [l for l, p in allowed[1:2] if p >= AMBIGUOUS]
            # the user's main language (Lebanese by default) is always tried when it's at all plausible:
            # Lebanese mixes in English/French words, so Whisper's first guess is often English
            if preferred in LANGS and preferred not in candidates and dict(ranked).get(preferred, 0) >= 0.10:
                candidates.append(preferred)
            best = ("", ranked[0][0], -99.0)
            for lang in candidates:
                text, lp = decode(feats, lang)
                score = lp  # 3.3: no bonus any more - it made English "Yanwa" come out in Arabic letters
                if score > best[2]:
                    best = (text, lang, score)
            text, lang, lp = best
            probs = {l: round(p, 3) for l, p in ranked}
            if text.strip().lower() in HALLUCINATIONS:
                return "", lang, -9.0, probs
            return text, lang, lp, probs

    # 3.5: voice lock - a speaker-verification model turns each utterance into a "voiceprint" (512 numbers).
    # Utterances whose voiceprint is far from the owner's are other people talking (coffee shop).
    sv = None
    if os.getenv("WOL_VOICE_LOCK", "1") != "0":
        try:
            from transformers import AutoFeatureExtractor, WavLMForXVector
            sv_id = os.getenv("WOL_SV_MODEL", "microsoft/wavlm-base-plus-sv")
            sv_fe = AutoFeatureExtractor.from_pretrained(sv_id, cache_dir=cache_dir)
            sv_model = WavLMForXVector.from_pretrained(sv_id, cache_dir=cache_dir).to(device).eval()
            sv = (sv_fe, sv_model)
        except Exception as e:
            out_q.put(("status_sv", "error: " + str(e).splitlines()[0][:160]))

    def voiceprint(pcm) -> list | None:
        if sv is None or len(pcm) < SR * 0.7:
            return None
        fe, m = sv
        with torch.inference_mode():
            inp = fe(pcm, sampling_rate=SR, return_tensors="pt").to(device)
            emb = m(**inp).embeddings[0].float()
            emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb.cpu().tolist()

    try:
        transcribe(np.zeros(SR, np.float32))  # warm-up
        out_q.put(("status", f"ready ({device})"))
        out_q.put(("status_sv", "ready" if sv is not None else "off"))
    except Exception as e:
        out_q.put(("status", "error: " + str(e).splitlines()[0][:200]))
        return
    while True:
        item = in_q.get()
        if item is None:
            return
        uid, pcm = item
        t0 = time.perf_counter()
        try:
            text, lang, lp, probs = transcribe(pcm)
            try:
                vp = voiceprint(pcm)
            except Exception:
                vp = None
            out_q.put(("result", uid, text, lang, lp, (time.perf_counter() - t0) * 1000, probs, vp))
        except Exception as e:
            out_q.put(("error", uid, str(e).splitlines()[0][:200]))


if __name__ == "__main__":  # pragma: no cover
    print("This module runs inside the AI server as a child process.", os.getpid())
