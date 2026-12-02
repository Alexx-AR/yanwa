"""Part 2b.2 - a one-sentence description of every kept frame, written locally on the GPU.

Why a separate worker (not inside the enricher):
  OCR + objects + meaning take ~1 s per frame and must never fall behind. A description is a
  "nice to have" index on top, so it runs in its own thread, NEWEST FRAME FIRST: when frames
  arrive faster than it can describe them, it describes what you're looking at now and skips
  older frames (they are counted as "skipped" and filled in later when it is idle).

Models (chosen with WOL_DESCRIBER in .env):
  ollama    Qwen3.5-0.8B (Alibaba, 2026, Apache-2.0) served by OLLAMA. Default.
            An instruction-following vision-language model: we ASK for exactly what a blind user
            needs (obstacles, readable text, free-form object names) and Ollama forces the answer
            into a JSON shape, so it always parses.
            Why Ollama and not Python/transformers: Qwen3.5 uses a new layer type (Gated DeltaNet)
            whose fast GPU kernels (flash-linear-attention, causal-conv1d) don't install on Windows,
            so transformers falls back to slow reference code (measured: ~2.5 s per frame).
            Ollama's engine has its own optimised kernels for the same model.
  qwen-hf   The same Qwen3.5-0.8B through transformers (kept only for the benchmark).
  florence  Florence-2-base (Microsoft, 2024, MIT). A 0.23B captioner: fast, but generic and it
            invents details. Automatic fallback when Ollama isn't running.
  off       No descriptions.
Run scripts\\benchmark-describers.ps1 to measure both on your own frames.
"""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.request
import threading
import time
from collections import deque
from typing import Callable

import cv2
import numpy as np

from . import config
from .db import Database

QWEN_ID = "Qwen/Qwen3.5-0.8B"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("WOL_DESCRIBER_OLLAMA_MODEL", "qwen3.5:0.8b")
FLORENCE_ID = "florence-community/Florence-2-base"
MAX_SIDE = 448          # smaller image = fewer vision tokens = faster; enough for a scene sentence
MAX_NEW_TOKENS = 72

OLLAMA_PROMPT = (
    "Fill in the JSON for this photo. It will help a blind person remember what was around them, "
    "but never mention the camera, the photo or the blind person in your answer.\n"
    "description: ONE sentence, at most 25 words, saying what is in front of the camera: the main "
    "objects, any obstacles, and any readable text in quotes. If the photo is blurry or dark, say so "
    "instead of guessing. For people say 'a person' and never guess who they are.\n"
    "Start directly with what is there (e.g. 'A wooden door ...', not 'This photo shows ...').\n"
    "objects: up to 8 short names of things you can actually see, most important first."
)
OLLAMA_SCHEMA = {
    "type": "object",
    "properties": {"description": {"type": "string"},
                   "objects": {"type": "array", "items": {"type": "string"}, "maxItems": 8}},
    "required": ["description", "objects"],
}

PROMPT = (
    "You are the memory of a camera worn by a blind person. Look at this photo and answer in English, "
    "in exactly two lines.\n"
    "Line 1: one sentence of at most 25 words saying what is in front of the camera: the main objects, "
    "obstacles, and any readable text (quote it). If there are people, say 'a person' and never guess who.\n"
    "Line 2: 'Objects:' followed by up to 8 short object names, comma-separated, most important first."
)


def _parse(text: str) -> tuple[str, list[str]]:
    """'<caption>\\nObjects: a, b, c' -> ('<caption>', ['a', 'b', 'c'])."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # in case thinking mode slips in
    caption, tags = text, []
    m = re.search(r"objects?\s*['\"]?\s*:\s*['\"]?(.+)", text, flags=re.I | re.S)
    if m:
        caption = text[: m.start()].strip()
        tags = _clean_tags(re.split(r"[,\n]", m.group(1)))
    caption = re.sub(r"line\s*2\s*:?\s*['\"]?\s*$", "", caption, flags=re.I).strip()  # echo of our format
    caption = re.sub(r"^(line\s*1\s*:\s*)", "", caption, flags=re.I).strip().strip('"\'')
    caption = " ".join(caption.split())
    return caption[:300], tags


def _clean_tags(items) -> list[str]:
    tags = []
    for t in items:
        t = str(t).strip(" .;:-*'\"").lower()
        t = re.sub(r"^(and|a|an|the)\s+", "", t)
        if 1 < len(t) <= 40:
            tags.append(t)
    return list(dict.fromkeys(tags))[:8]


def _ollama(path: str, payload: dict | None = None, timeout: float = 60) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(OLLAMA_URL + path, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if payload is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _shrink(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img_bgr = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img_bgr


class Describer:
    """Loads one description model and turns an image into (caption, tags)."""

    def __init__(self) -> None:
        self.choice = os.getenv("WOL_DESCRIBER", "ollama").strip().lower()
        if self.choice == "qwen":  # name used in version 2b.2
            self.choice = "ollama"
        self.fake = os.getenv("WOL_FAKE_MODELS") == "1"
        self.model_name = ""
        self.status = "off" if self.choice == "off" else "waiting"
        self.load_seconds = 0.0
        self.ready = threading.Event()
        self._lock = threading.Lock()
        self._model = None
        self._proc = None
        self._kind = ""
        self._device = "cpu"

    # ---------------------------------------------------------------- loading
    def load(self) -> None:
        if self.choice == "off":
            self.ready.set()
            return
        if self.fake:
            self._kind, self.model_name, self.status = "fake", "fake describer", "ready (fake)"
            self.ready.set()
            return
        order = {"florence": ["florence"], "qwen-hf": ["qwen-hf"]}.get(self.choice, ["ollama", "florence"])
        errors = []
        for kind in order:
            self.status = f"loading {kind}"
            t0 = time.time()
            try:
                from .loadlock import loading
                with loading():  # one model load at a time (see loadlock.py)
                    self._load(kind)
                self.load_seconds = round(time.time() - t0, 1)
                self.status = f"ready ({self._device})"
                print(f"[describer] {self.model_name} ready on {self._device} in {self.load_seconds} s", flush=True)
                break
            except Exception as e:
                errors.append(f"{kind}: {str(e).splitlines()[0][:160]}")
                print(f"[describer] {kind} failed to load: {e}", flush=True)
                self._model = self._proc = None
        else:
            self.status = "error: " + " | ".join(errors)
        self.ready.set()

    def _load(self, kind: str) -> None:
        if kind == "ollama":
            return self._load_ollama()
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        cache = str(config.MODELS_DIR / "hf")
        model_id = QWEN_ID if kind == "qwen-hf" else FLORENCE_ID
        self._proc = AutoProcessor.from_pretrained(model_id, cache_dir=cache)
        self._model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, cache_dir=cache)
        self._model.to(self._device).eval()
        self._kind = kind
        self.model_name = model_id.split("/")[-1] + (" (transformers)" if kind == "qwen-hf" else "")
        self.describe(np.full((64, 64, 3), 128, np.uint8))  # warm-up: first call is always slow

    def _load_ollama(self) -> None:
        try:
            tags = _ollama("/api/tags", timeout=5)
        except Exception:
            raise RuntimeError("Ollama is not running - open the Ollama app (it lives in the taskbar tray)")
        names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
        if OLLAMA_MODEL not in names:
            self.status = f"downloading {OLLAMA_MODEL} (~1 GB, first time only)"
            print(f"[describer] pulling {OLLAMA_MODEL} through Ollama...", flush=True)
            _ollama("/api/pull", {"model": OLLAMA_MODEL, "stream": False}, timeout=3600)
        self._kind, self.model_name, self._device = "ollama", f"{OLLAMA_MODEL} (Ollama)", "ollama"
        self.describe(np.full((64, 64, 3), 128, np.uint8))  # loads the model into GPU memory

    def gpu_memory_gb(self) -> float:
        """GPU memory used by the Ollama model (it runs in Ollama's own process)."""
        try:
            for m in _ollama("/api/ps", timeout=5).get("models", []):
                if m.get("name") == OLLAMA_MODEL or m.get("model") == OLLAMA_MODEL:
                    return round(m.get("size_vram", 0) / 2**30, 2)
        except Exception:
            pass
        return 0.0

    # ---------------------------------------------------------------- inference
    def available(self) -> bool:
        return self._kind != "" and self.status.startswith("ready")

    def describe(self, img_bgr: np.ndarray) -> tuple[str, list[str]]:
        if self._kind == "fake":
            red = img_bgr[..., 2].mean() > img_bgr[..., 0].mean() + 30
            return ("A red sign reading \"EXIT\" on a wall above a door.", ["exit sign", "door", "wall"]) if red \
                else ("A desk with a laptop and a keyboard.", ["laptop", "keyboard", "desk"])
        if self._kind == "ollama":
            ok, jpg = cv2.imencode(".jpg", _shrink(img_bgr), [cv2.IMWRITE_JPEG_QUALITY, 85])
            with self._lock:
                r = _ollama("/api/chat", {
                    "model": OLLAMA_MODEL, "stream": False, "think": False, "keep_alive": "60m",
                    "format": OLLAMA_SCHEMA,           # constrained decoding: always valid JSON
                    "options": {"temperature": 0, "num_predict": 120, "num_ctx": 4096},
                    "messages": [{"role": "user", "content": OLLAMA_PROMPT,
                                  "images": [base64.b64encode(jpg.tobytes()).decode()]}],
                }, timeout=120)
            content = r.get("message", {}).get("content", "")
            try:
                data = json.loads(content)
                caption = " ".join(str(data.get("description", "")).split())[:300]
                return caption, _clean_tags(data.get("objects", []))
            except json.JSONDecodeError:
                return _parse(content)
        import torch
        from PIL import Image

        image = Image.fromarray(cv2.cvtColor(_shrink(img_bgr), cv2.COLOR_BGR2RGB))
        with self._lock, torch.inference_mode():
            if self._kind == "qwen-hf":
                messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                         {"type": "text", "text": PROMPT}]}]
                kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
                try:  # no hidden "thinking" before the answer: speed matters
                    inputs = self._proc.apply_chat_template(messages, enable_thinking=False, **kw)
                except (TypeError, ValueError):
                    inputs = self._proc.apply_chat_template(messages, **kw)
                inputs = inputs.to(self._device)
                out = self._model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                text = self._proc.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
                return _parse(text)
            # Florence-2: a task token instead of an instruction; no object list of its own.
            # The short caption + greedy decoding: ~3x faster than <DETAILED_CAPTION> with 3 beams,
            # and the benchmark showed the detailed mode inventing things ("smoke billowing out").
            task = "<CAPTION>"
            inputs = self._proc(text=task, images=image, return_tensors="pt").to(self._device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self._model.dtype)
            out = self._model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False)
            raw = self._proc.batch_decode(out, skip_special_tokens=False)[0]
            parsed = self._proc.post_process_generation(raw, task=task, image_size=image.size)
            caption = " ".join(str(parsed.get(task, "")).replace("<pad>", "").split())
            return caption[:300], []


class DescriberWorker(threading.Thread):
    """Describes kept frames, newest first, without ever blocking the rest of the pipeline."""

    def __init__(self, db: Database, describer: Describer, after: threading.Event | None = None,
                 capacity: int = 20):
        super().__init__(daemon=True, name="describer")
        self._after = after  # load only after OCR/objects/meaning are ready: they matter more
        self.db = db
        self.d = describer
        self._stack: deque[tuple[int, np.ndarray | None]] = deque()
        self._capacity = capacity
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._ms: deque[float] = deque(maxlen=30)
        self.done = 0
        self.skipped = 0
        self.last: dict | None = None
        self.listeners: list[Callable[[int, dict], None]] = []
        self.paused = threading.Event()  # set while Yanwa answers a question: the GPU is theirs

    def submit(self, frame_id: int | None, img: np.ndarray | None) -> None:
        if frame_id is None or self.d.choice == "off":
            return
        with self._cond:
            self._stack.append((frame_id, img))
            while len(self._stack) > self._capacity:  # too far behind: forget the oldest request
                self._stack.popleft()
                self.skipped += 1
            self._cond.notify()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify()

    def summary(self) -> dict:
        avg = round(sum(self._ms) / len(self._ms), 1) if self._ms else 0.0
        return {"model": self.d.model_name, "status": self.d.status, "paused": self.paused.is_set(), "done": self.done, "queue": len(self._stack),
                "skipped": self.skipped, "avg_ms": avg, "last": self.last}

    def run(self) -> None:
        if self._after is not None:
            self._after.wait()
        self.d.load()
        if not self.d.available():
            return
        while not self._stop.is_set():
            with self._cond:
                if not self._stack:
                    self._cond.wait(timeout=5)
                item = self._stack.pop() if self._stack else None  # newest first
            if item is None:
                self._fill_gaps()  # idle: describe older frames that were skipped
                continue
            try:
                self._process(*item)
            except Exception as e:
                print(f"[describer] frame {item[0]}: {e}", flush=True)

    def _fill_gaps(self) -> None:
        if not self.db.available:
            return
        for row in self.db.frames_to_describe(limit=5):
            self.submit(row["id"], None)

    def _process(self, frame_id: int, img: np.ndarray | None) -> None:
        while self.paused.is_set() and not self._stop.is_set():
            time.sleep(0.05)
        if img is None:
            row = self.db.get_frame(frame_id)
            if not row or row.get("described_at") is not None:
                return
            path = config.FRAMES_DIR / row["image_path"]
            if not path.exists():
                return
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return
        t0 = time.perf_counter()
        caption, tags = self.d.describe(img)
        ms = (time.perf_counter() - t0) * 1000
        self._ms.append(ms)
        self.db.update_description(frame_id, caption, tags, self.d.model_name, round(ms, 1))
        self.done += 1
        self.last = {"id": frame_id, "caption": caption, "tags": tags, "ms": round(ms, 1)}
        for fn in self.listeners:
            try:
                fn(frame_id, self.last)
            except Exception as e:
                print(f"[describer] listener failed: {e}", flush=True)
