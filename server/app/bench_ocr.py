"""3.7 benchmark: EasyOCR (what Yanwa uses) vs PaddleOCR vs Tesseract, on YOUR stored frames.

For the test results / the professor's question "why not Tesseract?":
  - Tesseract (HP 1985 -> Google, open source): a classic OCR engine with an LSTM line reader since v4.
    Built for DOCUMENTS - scanned pages, straight lines, clean background. Fast on a CPU.
  - EasyOCR: two neural networks - CRAFT finds text anywhere in a photo, a CRNN reads each piece.
    Built for SCENE TEXT (signs, labels, screens), runs on the GPU, reads Arabic + Latin.
  - PaddleOCR (Baidu, PP-OCR): the same detect + recognise idea, very optimised; usually the fastest
    and most accurate on scene text, has Arabic.
The script runs whichever are installed and prints a table (time per image, characters found, text).
Install the optional ones first if you want them in the table:
    .venv\\Scripts\\pip install paddleocr paddlepaddle          (PaddleOCR, CPU version)
    winget install UB-Mannheim.TesseractOCR ; .venv\\Scripts\\pip install pytesseract   (Tesseract)
Run:  powershell -ExecutionPolicy Bypass -File .\\scripts\\benchmark-ocr.ps1   [number of frames, default 20]
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import cv2

from . import config


def frames_with_text(n: int) -> list[Path]:
    """Newest stored frames that the pipeline found text in (falls back to newest frames)."""
    try:
        from .db import Database
        db = Database()
        rows = db.recent_frames_with_text(n) if hasattr(db, "recent_frames_with_text") else []
        paths = [config.DATA_DIR / r for r in rows]
        if paths:
            return paths
    except Exception:
        pass
    files = sorted(config.FRAMES_DIR.rglob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p for p in files if not p.name.endswith("_t.jpg")][:n]


def run_easyocr():
    import easyocr
    store = config.MODELS_DIR / "easyocr"
    lat = easyocr.Reader(["en", "fr", "es"], model_storage_directory=str(store), verbose=False)
    ar = easyocr.Reader(["ar"], model_storage_directory=str(store), verbose=False)
    return lambda img: " ".join(t for _, t, c in lat.readtext(img) + ar.readtext(img) if c > 0.3)


def run_paddle():
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(lang="en")

    def read(img):
        out = ocr.ocr(img)
        texts = []
        for page in out or []:
            if isinstance(page, dict):                       # PaddleOCR 3.x
                texts += page.get("rec_texts", [])
            else:                                            # PaddleOCR 2.x
                texts += [line[1][0] for line in page or []]
        return " ".join(texts)
    return read


def run_tesseract():
    import pytesseract
    for exe in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if Path(exe).exists():
            pytesseract.pytesseract.tesseract_cmd = exe
    langs = "eng+ara" if "ara" in pytesseract.get_languages() else "eng"
    return lambda img: " ".join(pytesseract.image_to_string(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), lang=langs).split())


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    images = frames_with_text(n)
    if not images:
        print("No stored frames yet: stream with the phone for a minute (show some signs), then run again.")
        return
    engines = {}
    for name, make in (("EasyOCR", run_easyocr), ("PaddleOCR", run_paddle), ("Tesseract", run_tesseract)):
        try:
            t0 = time.perf_counter()
            engines[name] = make()
            print(f"{name}: loaded in {time.perf_counter() - t0:.1f} s")
        except Exception as e:
            print(f"{name}: not available ({str(e).splitlines()[0][:100]})")
    rows = []
    totals = {k: [0.0, 0] for k in engines}
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        row = {"frame": p.name}
        for name, read in engines.items():
            t0 = time.perf_counter()
            try:
                text = read(img)
            except Exception as e:
                text = f"(error: {e})"
            ms = (time.perf_counter() - t0) * 1000
            totals[name][0] += ms
            totals[name][1] += len(text)
            row[f"{name} ms"] = round(ms)
            row[f"{name} text"] = text[:120]
        rows.append(row)
    out = config.DATA_DIR / "ocr_benchmark.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'engine':<10} {'avg ms/image':>13} {'characters found':>17}")
    for name, (ms, chars) in totals.items():
        print(f"{name:<10} {ms / max(1, len(rows)):>13.0f} {chars:>17}")
    print(f"\nDetails per frame: {out}")


if __name__ == "__main__":
    main()
