"""Benchmark: Qwen3.5-0.8B (through Ollama) vs Florence-2-base on YOUR stored frames.
Add "all" to also time Qwen3.5 through Python/transformers (slow on Windows, see describer.py).

Run with the AI server STOPPED (so nothing else uses the GPU):
    powershell -ExecutionPolicy Bypass -File .\\scripts\\benchmark-describers.ps1
Prints speed per model and both descriptions side by side, and saves a CSV in
data\\benchmarks\\ for the test-results deliverable (you judge which description is right).
"""
from __future__ import annotations

import csv
import os
import statistics
import sys
import time
from datetime import datetime

import cv2
import numpy as np

from . import config
from .describer import Describer

N = next((int(a) for a in sys.argv[1:] if a.isdigit()), 20)
KINDS = ("ollama", "florence", "qwen-hf") if "all" in sys.argv[1:] else ("ollama", "florence")


def newest_frames(n: int) -> list:
    files = [p for p in config.FRAMES_DIR.rglob("*.jpg") if not p.stem.endswith(("_t", "_o"))]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)[:n]


def main() -> None:
    frames = newest_frames(N)
    if not frames:
        print("No stored frames found in", config.FRAMES_DIR, "- stream for a minute first.")
        return
    images = [cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR) for p in frames]
    print(f"Benchmarking on the {len(images)} newest frames\n")
    results: dict[str, list] = {}
    summary = {}
    for kind in KINDS:
        os.environ["WOL_DESCRIBER"] = kind
        d = Describer()
        t0 = time.time()
        d.load()
        if not d.available():
            print(f"{kind}: could not load ({d.status})\n")
            continue
        try:
            import torch
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            torch = None
        times, outs = [], []
        for img in images:
            t = time.perf_counter()
            caption, tags = d.describe(img)
            times.append((time.perf_counter() - t) * 1000)
            outs.append((caption, tags))
        if kind == "ollama":
            vram = d.gpu_memory_gb()  # Ollama runs the model in its own process
        else:
            vram = torch.cuda.max_memory_allocated() / 2**30 if torch and torch.cuda.is_available() else 0
        results[d.model_name] = outs
        summary[d.model_name] = (statistics.mean(times), statistics.median(times), max(times), vram,
                                 round(time.time() - t0, 1))
        print(f"{d.model_name}: mean {statistics.mean(times):.0f} ms | median {statistics.median(times):.0f} ms"
              f" | max {max(times):.0f} ms | peak GPU memory {vram:.2f} GB")
        del d
        if torch and torch.cuda.is_available():
            torch.cuda.empty_cache()

    names = list(results)
    out_dir = config.DATA_DIR / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"describers-{datetime.now():%Y%m%d-%H%M}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: opens cleanly in Excel
        w = csv.writer(f)
        w.writerow(["frame"] + [f"{n} description" for n in names] + [f"{n} objects" for n in names])
        for i, p in enumerate(frames):
            w.writerow([p.name] + [results[n][i][0] for n in names] + [", ".join(results[n][i][1]) for n in names])
        w.writerow([])
        w.writerow(["model", "mean ms", "median ms", "max ms", "peak GPU GB"])
        for n, (mean, med, mx, vram, _) in summary.items():
            w.writerow([n, round(mean), round(med), round(mx), round(vram, 2)])
    print()
    for i, p in enumerate(frames[:5]):
        print(p.name)
        for n in names:
            print(f"  {n:22s} {results[n][i][0]}")
    print(f"\nAll {len(frames)} rows saved to {out}")


if __name__ == "__main__":
    main()
