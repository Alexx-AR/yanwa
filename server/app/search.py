"""Searching the multimedia database.

Text query ("exit sign", "مخرج", "porte rouge") combines two signals:
  * literal  — the words appear in text the camera READ (OCR) or in a detected object label
  * meaning  — CLIP: the query's vector is close to the frame's image vector, in any language
They are merged with Reciprocal Rank Fusion (score = sum of 1 / (60 + rank)), a standard way
to combine ranked lists without having to calibrate their very different scores.

Photo query (upload or "find similar") runs two CBIR methods side by side, for comparison:
  * colour histogram — classic content-based retrieval (QBIC, Ch. 1 / Ch. 3): same colours
  * AI embedding     — CLIP vectors: same *things*, even with different colours / lighting
"""
from __future__ import annotations

import time

import numpy as np

from . import imaging
from .db import Database
from .models import ModelHub
from .serialize import frame_json

RRF_K = 60
# A CLIP similarity on its own means little (an unrelated frame can still score 0.17). What
# matters is whether a frame STANDS OUT for this query compared to all the others:
#   keep  score >= max(MIN_SIMILARITY, mean + STAND_OUT * std)        (a z-score test)
MIN_SIMILARITY = 0.20
STAND_OUT = 2.0
RELATIVE_CUTOFF = 0.85  # and stay close to the best match


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def text_search(db: Database, hub: ModelHub, q: str, limit: int = 24) -> dict:
    q = q.strip()
    timings: dict[str, float] = {}
    t = time.perf_counter()
    literal = db.search_text(q, 50)
    timings["literal_sql"] = _ms(t)

    semantic: list[dict] = []
    threshold = None
    if hub.is_ready("embedder"):
        t = time.perf_counter()
        vec = hub.embed_text(q)
        timings["encode_query"] = _ms(t)
        t = time.perf_counter()
        semantic = db.search_embedding(vec, 50)
        timings["vector_sql"] = _ms(t)
        # Vector search always returns *something*; keep only matches close to the best one,
        # so an unrelated query doesn't fill the page with random frames.
        if semantic:
            mean, sd, n = db.similarity_stats(vec)
            best = float(semantic[0]["score"])
            cutoff = max(MIN_SIMILARITY, best * RELATIVE_CUTOFF)
            if n >= 10:  # with few frames there is no meaningful "background" yet
                cutoff = max(cutoff, mean + STAND_OUT * sd)
            semantic = [r for r in semantic if float(r["score"]) >= cutoff]
            threshold = {"cutoff": round(cutoff, 3), "background_mean": round(mean, 3),
                         "background_sd": round(sd, 3), "best": round(best, 3)}

    t = time.perf_counter()
    fused: dict[int, dict] = {}
    for rank, row in enumerate(literal):
        item = fused.setdefault(row["id"], {"row": row, "score": 0.0, "match": []})
        item["score"] += 1 / (RRF_K + rank)
        item["match"].append("text")
    for rank, row in enumerate(semantic):
        item = fused.setdefault(row["id"], {"row": row, "score": 0.0, "match": []})
        item["score"] += 1 / (RRF_K + rank)
        item["match"].append("meaning")
        item["similarity"] = round(float(row["score"]), 4)
    ranked = sorted(fused.values(), key=lambda x: -x["score"])[:limit]
    timings["fusion"] = _ms(t)

    results = []
    for item in ranked:
        f = frame_json(item["row"])
        f["match"] = item["match"]
        f["rank_score"] = round(item["score"], 5)
        if "similarity" in item:
            f["similarity"] = item["similarity"]
        results.append(f)
    return {"query": q, "results": results, "timings_ms": timings,
            "semantic_available": hub.is_ready("embedder"), "threshold": threshold,
            "counts": {"literal": len(literal), "semantic": len(semantic)}}


def _image_queries(db: Database, hist: np.ndarray | None, emb: np.ndarray | None,
                   exclude_id: int | None, limit: int) -> dict:
    out: dict = {"histogram": [], "embedding": [], "timings_ms": {}}
    if hist is not None:
        t = time.perf_counter()
        out["histogram"] = [frame_json(r) for r in db.search_histogram(hist, limit, exclude_id)]
        out["timings_ms"]["histogram_sql"] = _ms(t)
    if emb is not None:
        t = time.perf_counter()
        out["embedding"] = [frame_json(r) for r in db.search_embedding(emb, limit, exclude_id)]
        out["timings_ms"]["embedding_sql"] = _ms(t)
    return out


def image_search(db: Database, hub: ModelHub, img_bgr: np.ndarray, limit: int = 12) -> dict:
    t = time.perf_counter()
    hist = imaging.hsv_histogram(imaging.small_copy(img_bgr))
    t_hist = _ms(t)
    t = time.perf_counter()
    emb = hub.embed_image(img_bgr)
    t_emb = _ms(t)
    out = _image_queries(db, hist, emb, None, limit)
    out["timings_ms"].update({"histogram_compute": t_hist, "embedding_compute": t_emb})
    out["semantic_available"] = emb is not None
    return out


def similar_to_frame(db: Database, frame_id: int, limit: int = 12) -> dict | None:
    desc = db.descriptors(frame_id)
    if desc is None:
        return None
    out = _image_queries(db, desc["hist"], desc["embedding"], frame_id, limit)
    out["semantic_available"] = desc["embedding"] is not None
    return out
