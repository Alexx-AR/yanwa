"""3.9 - Test results (brief, deliverables): "Speed, search quality, answer accuracy and feedback".

1. SPEED - measured on every real question (stored with the Q&A): speech-to-text, search, model, first spoken
   sentence, voice, total; plus the image pipeline (OCR / objects / embedding per kept frame), the live map,
   depth and the video stream. Reported as median and 90th percentile (p90 = "9 times out of 10 faster than").

2. SEARCH QUALITY - an automatic, repeatable test on the frames in the database:
   - Queries = objects that really appear in the stored frames (found by the detector or the describer),
     asked in English, French and Arabic.
   - Three methods: LITERAL (SQL on OCR text / labels / descriptions), MEANING (CLIP vectors, pgvector),
     HYBRID (the two fused with Reciprocal Rank Fusion = what the Search tab uses).
   - Ground truth: the top 5 results of every method are POOLED (the TREC method) and an independent judge
     (the vision-language model gpt-4.1-mini, at low image detail) answers "does this picture show a <x>?".
   - Precision@5 = relevant in the top 5 / 5;  MRR = 1 / rank of the first relevant result;
     Recall@5 (pooled) = relevant found in the top 5 / all relevant found by any method (max 5).
   - Cost: ~25 low-detail images per query word, about $0.01 for the whole test.

3. ANSWER ACCURACY + FEEDBACK - every answer on the Yanwa · Q&A tab gets 👍 correct / 👎 wrong. From that:
   accuracy, accuracy when Yanwa was confident vs when it said "I'm not sure" (is "I'm not sure" used at the
   right moments?), and per language. Feedback is also appended to data/test-results/feedback.jsonl (text only,
   no pictures or audio) so it survives the 24 h Q&A clean-up.
"""
from __future__ import annotations

import base64
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from . import config

RESULTS_DIR = config.DATA_DIR / "test-results"

# concept -> how it is asked in each language
TRANSLATE = {
    "laptop": {"fr": "ordinateur portable", "ar": "لابتوب"},
    "door": {"fr": "porte", "ar": "باب"},
    "chair": {"fr": "chaise", "ar": "كرسي"},
    "table": {"fr": "table", "ar": "طاولة"},
    "desk": {"fr": "bureau", "ar": "مكتب"},
    "bed": {"fr": "lit", "ar": "سرير"},
    "couch": {"fr": "canapé", "ar": "كنبة"},
    "person": {"fr": "personne", "ar": "شخص"},
    "bottle": {"fr": "bouteille", "ar": "قنينة"},
    "cup": {"fr": "tasse", "ar": "فنجان"},
    "window": {"fr": "fenêtre", "ar": "شباك"},
    "book": {"fr": "livre", "ar": "كتاب"},
    "keyboard": {"fr": "clavier", "ar": "كيبورد"},
    "potted plant": {"fr": "plante", "ar": "نبتة"},
    "trash can": {"fr": "poubelle", "ar": "سلة مهملات"},
    "cabinet": {"fr": "armoire", "ar": "خزانة"},
    "television": {"fr": "télévision", "ar": "تلفزيون"},
    "cell phone": {"fr": "téléphone", "ar": "تلفون"},
    "computer monitor": {"fr": "écran", "ar": "شاشة"},
    "shelf": {"fr": "étagère", "ar": "رف"},
    "sign": {"fr": "panneau", "ar": "لافتة"},
    "refrigerator": {"fr": "frigo", "ar": "براد"},
    "sink": {"fr": "évier", "ar": "مجلى"},
    "car": {"fr": "voiture", "ar": "سيارة"},
    "tree": {"fr": "arbre", "ar": "شجرة"},
    "stairs": {"fr": "escalier", "ar": "درج"},
    "box": {"fr": "boîte", "ar": "علبة"},
    "backpack": {"fr": "sac à dos", "ar": "شنطة ضهر"},
    "pillow": {"fr": "oreiller", "ar": "مخدة"},
    "clock": {"fr": "horloge", "ar": "ساعة حيط"},
}


def _pct(values: list[float], q: float) -> float | None:
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    k = min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))
    return round(v[k], 1)


def _stat(values: list[float]) -> dict:
    v = [float(x) for x in values if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "median": round(statistics.median(v), 1), "p90": _pct(v, 0.9),
            "min": round(min(v), 1), "max": round(max(v), 1)}


# ------------------------------------------------------------------ 1. speed
def speed(db, assistant, enricher, selector, reader) -> dict:
    rows = db.list_qa(500) if db.available else []
    asked = [r for r in rows if (r.get("model") or "") not in ("caretaker message",)]
    t = lambda k: [(r.get("timings") or {}).get(k) for r in asked]   # noqa: E731
    by_model: dict[str, list] = {}
    for r in asked:
        by_model.setdefault(r.get("model") or "?", []).append((r.get("timings") or {}).get("total_ms"))
    lm = assistant.livemap
    st = reader.get_status() if reader else None
    if st is not None and not isinstance(st, dict):
        st = st.to_dict() if hasattr(st, "to_dict") else vars(st)
    return {
        "questions": len(asked),
        "answer": {"speech_to_text_ms": _stat(t("speech_to_text_ms")), "model_ms": _stat(t("model_ms")),
                   "first_sentence_ms": _stat(t("first_sentence_ms")), "voice_ms": _stat(t("voice_ms")),
                   "total_ms": _stat(t("total_ms"))},
        "by_model_total_ms": {m: _stat(v) for m, v in by_model.items()},
        "image_pipeline_avg_ms": enricher.summary().get("avg_ms") if enricher else {},
        "frame_selection": {"analysis_fps": selector.summary().get("analysis_fps"),
                            "process_ms": selector.summary().get("process_ms")} if selector else {},
        "live_map": {"detector_ms": round(getattr(lm, "ms", 0.0), 1),
                     "depth_ms": round(getattr(getattr(lm, "depth", None), "ms", 0.0) or 0.0, 1),
                     "segmentation_ms": round(getattr(getattr(lm, "seg", None), "ms", 0.0) or 0.0, 1)},
        "stream": {"fps": st.get("fps"), "behind_ms": st.get("behind_ms"),
                   "skipped_to_catch_up": st.get("skipped_to_catch_up")} if st else {},
    }


# ------------------------------------------------------------------ 3. answers + feedback
def record_feedback(row: dict, value: int, note: str = "") -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    keep = {k: row.get(k) for k in ("id", "question", "lang", "answer", "confidence", "not_sure", "model", "source")}
    keep["timings"] = row.get("timings") or {}
    keep["asked_at"] = row["asked_at"].timestamp() if hasattr(row.get("asked_at"), "timestamp") else row.get("asked_at")
    keep.update(feedback=value, note=note[:300], at=time.time())
    with open(RESULTS_DIR / "feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(keep, ensure_ascii=False, default=str) + "\n")


def _feedback_rows() -> list[dict]:
    p = RESULTS_DIR / "feedback.jsonl"
    if not p.exists():
        return []
    latest: dict = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        latest[(r.get("id"), r.get("question"))] = r      # the last rating of an answer wins
    return list(latest.values())


def answers() -> dict:
    rows = [r for r in _feedback_rows() if r.get("feedback") in (1, -1, 0)]
    def acc(rs):
        good = sum(1 for r in rs if r["feedback"] == 1)
        part = sum(1 for r in rs if r["feedback"] == 0)
        n = len(rs)
        return {"n": n, "correct": good, "partly": part, "wrong": n - good - part,
                "accuracy": round((good + 0.5 * part) / n, 3) if n else None}
    sure = [r for r in rows if not r.get("not_sure")]
    unsure = [r for r in rows if r.get("not_sure")]
    by_lang: dict[str, list] = {}
    for r in rows:
        by_lang.setdefault(r.get("lang") or "?", []).append(r)
    bins = {"0.0-0.45 (says 'not sure')": [], "0.45-0.7": [], "0.7-0.85": [], "0.85-1.0": []}
    for r in rows:
        c = float(r.get("confidence") or 0)
        k = ("0.0-0.45 (says 'not sure')" if c < 0.45 else "0.45-0.7" if c < 0.7 else "0.7-0.85" if c < 0.85
             else "0.85-1.0")
        bins[k].append(r)
    return {"all": acc(rows), "when_confident": acc(sure), "when_not_sure": acc(unsure),
            "by_language": {k: acc(v) for k, v in by_lang.items()},
            "by_confidence": {k: acc(v) for k, v in bins.items()},
            "notes": [r.get("note") for r in rows if r.get("note")][-10:]}


# ------------------------------------------------------------------ 2. search quality
def _judge(brain, concept: str, items: list[tuple[int, bytes]]) -> set[int]:
    """Ask the vision model which of these pictures show the concept. -> ids judged relevant."""
    if brain.fake or not getattr(brain, "aoai_key", None):
        raise RuntimeError("the judge needs the Azure OpenAI model (AZURE_OPENAI_* in .env)")
    dep = os.getenv("AZURE_OPENAI_DEPLOYMENT", "").strip()
    parts = [{"type": "text", "text": (
        f"Here are {len(items)} pictures, numbered 1 to {len(items)}. Which ones clearly show a {concept} "
        f"(even partly visible)? Reply with json: {{\"yes\": [numbers]}}.")}]
    for i, (_, jpeg) in enumerate(items, 1):
        parts.append({"type": "text", "text": f"Picture {i}:"})
        parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode(),
                                                         "detail": "low"}})
    body = {"model": dep, "temperature": 0, "max_completion_tokens": 100, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": "You judge pictures for a search test. Reply with json only."},
                         {"role": "user", "content": parts}]}
    last = None
    for url in (f"{brain.aoai_endpoint}/openai/v1/chat/completions",
                f"{brain.aoai_endpoint}/openai/deployments/{dep}/chat/completions?api-version=2024-10-21"):
        b = dict(body)
        if "deployments" in url:
            b.pop("model")
            b["max_tokens"] = b.pop("max_completion_tokens")
        req = urllib.request.Request(url, data=json.dumps(b).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "api-key": brain.aoai_key})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.loads(r.read().decode())
            u = out.get("usage") or {}
            from .usage import usage
            usage.add("azure-openai", model=dep, **{"in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0)})
            yes = json.loads(out["choices"][0]["message"]["content"]).get("yes", [])
            return {items[int(n) - 1][0] for n in yes if str(n).isdigit() and 1 <= int(n) <= len(items)}
        except urllib.error.HTTPError as e:
            last = RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}")
            if e.code in (400, 404):
                continue
            raise last from None
    raise last or RuntimeError("judge failed")


def _thumb_jpeg(row: dict) -> bytes | None:
    import cv2
    img = cv2.imread(str(config.FRAMES_DIR / row["image_path"]))
    if img is None:
        return None
    h, w = img.shape[:2]
    s = 512 / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


def pick_concepts(db, max_concepts: int = 8) -> list[str]:
    """Objects that really appear in the stored frames (detector labels + describer tags), not everywhere."""
    rows = db._run("SELECT objects, caption_tags FROM frames", fetch="all") or []
    n = len(rows)
    counts: dict[str, int] = {}
    for r in rows:
        seen = {o.get("label") for o in (r.get("objects") or []) if float(o.get("conf", 0)) >= 0.3}
        seen |= {str(t).lower() for t in (r.get("caption_tags") or [])}
        for c in seen:
            if c in TRANSLATE:
                counts[c] = counts.get(c, 0) + 1
    good = [c for c, k in sorted(counts.items(), key=lambda kv: -kv[1]) if k >= 2 and k <= max(2, 0.7 * n)]
    return good[:max_concepts]


def search_quality(db, hub, brain, concepts: list[str] | None = None, langs=("en", "fr", "ar"), k: int = 5,
                   progress=lambda msg: None) -> dict:
    from . import search
    concepts = concepts or pick_concepts(db)
    if not concepts:
        raise RuntimeError("not enough stored frames with recognisable objects yet - stream for a few minutes first")
    per_query = []
    for ci, concept in enumerate(concepts, 1):
        progress(f"{ci}/{len(concepts)} {concept}")
        runs = {}
        pool: dict[int, dict] = {}
        for lang in langs:
            q = concept if lang == "en" else TRANSLATE[concept][lang]
            t = time.perf_counter()
            lit = db.search_text(q, k)
            t_lit = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            vec = hub.embed_text(q)
            mean = db.search_embedding(vec, k) if vec is not None else []
            t_mean = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            hyb = search.text_search(db, hub, q, k)["results"]
            t_hyb = (time.perf_counter() - t) * 1000
            runs[lang] = {"query": q, "literal": ([r["id"] for r in lit], t_lit),
                          "meaning": ([r["id"] for r in mean], t_mean),
                          "hybrid": ([r["id"] for r in hyb], t_hyb)}
            for r in lit + mean:
                pool.setdefault(r["id"], r)
            for r in hyb:
                pool.setdefault(r["id"], None)
        # fetch rows we only have as json (hybrid) and make thumbnails
        items = []
        for fid, row in pool.items():
            row = row or db.get_frame(fid)
            jpg = _thumb_jpeg(row) if row else None
            if jpg:
                items.append((fid, jpg))
        relevant: set[int] = set()
        for i in range(0, len(items), 8):
            relevant |= _judge(brain, concept, items[i:i + 8])
        for lang, run in runs.items():
            for method in ("literal", "meaning", "hybrid"):
                ids, ms = run[method]
                top = ids[:k]
                hits = [i for i in top if i in relevant]
                first = next((r + 1 for r, i in enumerate(top) if i in relevant), None)
                per_query.append({"concept": concept, "lang": lang, "query": run["query"], "method": method,
                                  "returned": len(top), "relevant_in_top": len(hits),
                                  "p_at_k": round(len(hits) / k, 3), "mrr": round(1 / first, 3) if first else 0.0,
                                  "recall_pooled": round(len(hits) / min(k, len(relevant)), 3) if relevant else None,
                                  "ms": round(ms, 1), "pool_relevant": len(relevant)})
    summary: dict = {}
    for method in ("literal", "meaning", "hybrid"):
        for lang in langs:
            rs = [r for r in per_query if r["method"] == method and r["lang"] == lang]
            rec = [r["recall_pooled"] for r in rs if r["recall_pooled"] is not None]
            summary.setdefault(method, {})[lang] = {
                "p_at_5": round(statistics.mean(r["p_at_k"] for r in rs), 3) if rs else None,
                "mrr": round(statistics.mean(r["mrr"] for r in rs), 3) if rs else None,
                "recall_pooled": round(statistics.mean(rec), 3) if rec else None,
                "median_ms": round(statistics.median(r["ms"] for r in rs), 1) if rs else None}
    out = {"at": time.time(), "concepts": concepts, "k": k, "summary": summary, "per_query": per_query,
           "frames_in_db": (db._run("SELECT count(*) AS n FROM frames", fetch="one") or {}).get("n")}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    (RESULTS_DIR / f"search-eval-{stamp}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RESULTS_DIR / "search-eval-latest.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def latest_search() -> dict | None:
    p = RESULTS_DIR / "search-eval-latest.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


# ------------------------------------------------------------------ report
def report_md(sp: dict, sq: dict | None, ans: dict) -> str:
    L = [f"# Yanwa — test results ({datetime.now():%Y-%m-%d %H:%M})", ""]
    L += ["## 1. Speed", f"Measured on {sp.get('questions', 0)} real questions (median / 90th percentile, ms).", "",
          "| Step | median | p90 | n |", "|---|---|---|---|"]
    names = {"speech_to_text_ms": "Speech → text", "model_ms": "Vision-language model",
             "first_sentence_ms": "First sentence heard", "voice_ms": "Voice (text → speech)", "total_ms": "Total"}
    for k, label in names.items():
        s = sp["answer"].get(k, {})
        L.append(f"| {label} | {s.get('median', '–')} | {s.get('p90', '–')} | {s.get('n', 0)} |")
    if sp.get("by_model_total_ms"):
        L += ["", "| Answered by | median total | p90 | n |", "|---|---|---|---|"]
        for m, s in sp["by_model_total_ms"].items():
            L.append(f"| {m} | {s.get('median', '–')} | {s.get('p90', '–')} | {s.get('n', 0)} |")
    ip = sp.get("image_pipeline_avg_ms") or {}
    L += ["", "| Image pipeline (per kept frame) | average ms |", "|---|---|"]
    for k, v in ip.items():
        L.append(f"| {k} | {v} |")
    lm = sp.get("live_map") or {}
    L += [f"| live detector | {lm.get('detector_ms')} |", f"| depth (Depth Anything V2) | {lm.get('depth_ms')} |",
          f"| segmentation (SegFormer-B0) | {lm.get('segmentation_ms')} |"]
    st = sp.get("stream") or {}
    if st:
        L += ["", f"Video stream: {st.get('fps')} fps received, {st.get('behind_ms')} ms behind the phone's clock."]
    L += ["", "## 2. Search quality"]
    if sq:
        L += [f"{len(sq['concepts'])} objects found in the {sq.get('frames_in_db')} stored frames "
              f"({', '.join(sq['concepts'])}), asked in English, French and Arabic. Ground truth: the top-5 results "
              "of all methods pooled and judged by gpt-4.1-mini (\"does this picture show a …?\").", "",
              "| Method | Language | Precision@5 | MRR | Recall@5 (pooled) | median ms |", "|---|---|---|---|---|---|"]
        for method, by_lang in sq["summary"].items():
            for lang, s in by_lang.items():
                L.append(f"| {method} | {lang} | {s['p_at_5']} | {s['mrr']} | {s['recall_pooled']} | {s['median_ms']} |")
        L += ["", "Literal search only finds words that were READ or detected (so French/Arabic queries mostly fail); "
              "CLIP finds the same frames from any language; the hybrid (RRF) keeps the best of both."]
    else:
        L += ["Not run yet: Tests tab → \"Run search test\"."]
    L += ["", "## 3. Answer accuracy and feedback"]
    a = ans.get("all", {})
    if a.get("n"):
        L += [f"{a['n']} answers rated on the dashboard: {a['correct']} correct, {a['partly']} partly, {a['wrong']} wrong "
              f"→ accuracy {round(100 * (a['accuracy'] or 0))} %.", "",
              "| Group | n | accuracy |", "|---|---|---|",
              f"| Confident answers | {ans['when_confident']['n']} | {ans['when_confident']['accuracy']} |",
              f"| \"I'm not sure\" answers | {ans['when_not_sure']['n']} | {ans['when_not_sure']['accuracy']} |"]
        for lang, s in ans["by_language"].items():
            L.append(f"| Language: {lang} | {s['n']} | {s['accuracy']} |")
        L += ["", "| Confidence | n | accuracy |", "|---|---|---|"]
        for k, s in ans["by_confidence"].items():
            L.append(f"| {k} | {s['n']} | {s['accuracy']} |")
        if ans.get("notes"):
            L += ["", "Feedback notes:"] + [f"- {n}" for n in ans["notes"]]
    else:
        L += ["No answers rated yet: Yanwa · Q&A tab → 👍 / 👎 under each answer."]
    return "\n".join(L) + "\n"
