"""Multimedia database: frame metadata, text, objects, vectors and time in PostgreSQL.

Images themselves are JPEG files on disk (data/frames/...); the database stores
their paths plus everything we know about them. This is the classic multimedia-DB
split: large binary objects in a file store, searchable descriptors in the DB.

pgvector adds a `vector` column type so the same database can rank frames by
similarity (colour histograms now, AI embeddings in Part 2b) — no separate vector DB.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from . import config

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS unaccent;  -- accent-insensitive text search: "acces" finds "Accès"

CREATE TABLE IF NOT EXISTS sessions (
    id          BIGSERIAL PRIMARY KEY,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    ended_at    TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS frames (
    id             BIGSERIAL PRIMARY KEY,
    session_id     BIGINT REFERENCES sessions(id) ON DELETE SET NULL,
    captured_at    TIMESTAMPTZ NOT NULL,
    image_path     TEXT NOT NULL,           -- enhanced + privacy-blurred frame (what the AI uses)
    thumb_path     TEXT NOT NULL,
    original_path  TEXT,                    -- before enhancement (still face-blurred), if enhanced
    width          INT,
    height         INT,
    sharpness      REAL,
    brightness     REAL,
    contrast       REAL,
    noise          REAL,
    novelty        REAL,
    keep_reason    TEXT,
    enhancements   TEXT[] NOT NULL DEFAULT '{}',
    faces_blurred  INT NOT NULL DEFAULT 0,
    -- Part 2b: text and objects
    ocr_text       TEXT,
    ocr_conf       REAL,
    objects        JSONB NOT NULL DEFAULT '[]',
    -- Part 4: where the frame was taken
    lat            DOUBLE PRECISION,
    lon            DOUBLE PRECISION,
    heading        REAL,
    -- descriptors for similarity search
    hist           vector(96),              -- HSV colour histogram (Ch. 3), 32 bins x 3 channels
    embedding      vector(512),             -- AI image embedding (Part 2b)
    pinned         BOOLEAN NOT NULL DEFAULT FALSE  -- kept past retention (evidence for an answer)
);

CREATE INDEX IF NOT EXISTS frames_time_idx ON frames (captured_at DESC);
CREATE INDEX IF NOT EXISTS frames_session_idx ON frames (session_id);

-- Part 2b: understanding results
ALTER TABLE frames ADD COLUMN IF NOT EXISTS ocr_items JSONB NOT NULL DEFAULT '[]';   -- text + boxes
ALTER TABLE frames ADD COLUMN IF NOT EXISTS enriched_at TIMESTAMPTZ;                 -- when models ran
-- Part 2b.2: a sentence describing the frame, written by a small local vision-language model
ALTER TABLE frames ADD COLUMN IF NOT EXISTS caption TEXT;
ALTER TABLE frames ADD COLUMN IF NOT EXISTS caption_tags JSONB NOT NULL DEFAULT '[]';  -- free-form object names
ALTER TABLE frames ADD COLUMN IF NOT EXISTS caption_model TEXT;
ALTER TABLE frames ADD COLUMN IF NOT EXISTS caption_ms REAL;
ALTER TABLE frames ADD COLUMN IF NOT EXISTS described_at TIMESTAMPTZ;
-- Part 3: every question asked and how it was answered (text only: no audio is ever stored)
CREATE TABLE IF NOT EXISTS qa (
    id              BIGSERIAL PRIMARY KEY,
    asked_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    source          TEXT,                 -- wake word | tap | typed
    question        TEXT NOT NULL,
    lang            TEXT,
    answer          TEXT,
    confidence      REAL,
    not_sure        BOOLEAN NOT NULL DEFAULT false,
    safety_filtered BOOLEAN NOT NULL DEFAULT false,
    model           TEXT,
    focus_x         REAL,
    evidence        JSONB NOT NULL DEFAULT '[]',   -- which frames were shown to the model
    timings         JSONB NOT NULL DEFAULT '{}',   -- speech-to-text / search / model / voice (ms)
    error           TEXT,
    has_audio       BOOLEAN NOT NULL DEFAULT false,
    has_live        BOOLEAN NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS qa_time_idx ON qa (asked_at DESC);
-- 3.9: answer accuracy for the test results (1 correct, 0 partly, -1 wrong)
ALTER TABLE qa ADD COLUMN IF NOT EXISTS feedback SMALLINT;
ALTER TABLE qa ADD COLUMN IF NOT EXISTS feedback_note TEXT;
-- Approximate nearest-neighbour index (HNSW graph) for "search by meaning"
CREATE INDEX IF NOT EXISTS frames_embedding_idx ON frames USING hnsw (embedding vector_cosine_ops);
"""


def as_array(v) -> np.ndarray | None:
    """pgvector returns its own Vector type in newer versions; normalise to numpy."""
    if v is None:
        return None
    if hasattr(v, "to_numpy"):
        return v.to_numpy().astype(np.float32)
    return np.asarray(v, dtype=np.float32)


class Database:
    """Thread-safe access with a connection pool. If PostgreSQL is down, the server keeps
    streaming and retries in the background; `available` tells callers whether to store."""

    def __init__(self, url: str):
        self.url = url
        self.pool: ConnectionPool | None = None
        self.available = False
        self.error = ""
        self._lock = threading.Lock()

    # ---- connection -----------------------------------------------------
    def connect(self) -> bool:
        with self._lock:
            if self.available:
                return True
            try:
                with psycopg.connect(self.url, connect_timeout=3, autocommit=True) as conn:
                    conn.execute(SCHEMA)
                self.pool = ConnectionPool(
                    self.url, min_size=1, max_size=6, open=True,
                    configure=lambda c: register_vector(c),
                    kwargs={"connect_timeout": 3, "autocommit": True, "row_factory": dict_row},
                )
                self.available, self.error = True, ""
            except Exception as e:  # database not started yet
                lines = [l.strip() for l in str(e).strip().splitlines() if l.strip()]
                msg = (lines[0].replace("connection failed: ", "")[:240]) if lines else type(e).__name__
                if msg != self.error:
                    print(f"[db] cannot connect to {self._safe_url()}: {msg}", flush=True)
                self.available, self.error = False, msg
            if self.available:
                print(f"[db] connected to {self._safe_url()}", flush=True)
            return self.available

    def _safe_url(self) -> str:
        return self.url.split("@")[-1]  # host:port/db, without the password

    def keep_connecting(self) -> None:
        """Background thread: retry every 5 s until the database is reachable."""
        def loop():
            while not self.connect():
                time.sleep(5)
        threading.Thread(target=loop, daemon=True, name="db-connect").start()

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool = None
        self.available = False

    def _run(self, sql: str, params: Any = None, fetch: str | None = None):
        if not self.available or self.pool is None:
            return None
        try:
            with self.pool.connection() as conn:
                cur = conn.execute(sql, params)
                if fetch == "one":
                    return cur.fetchone()
                if fetch == "all":
                    return cur.fetchall()
                return None
        except psycopg.OperationalError as e:
            self.available, self.error = False, str(e).splitlines()[0][:200]
            self.keep_connecting()
            return None

    # ---- sessions -------------------------------------------------------
    def start_session(self) -> int | None:
        row = self._run("INSERT INTO sessions DEFAULT VALUES RETURNING id", fetch="one")
        return row["id"] if row else None

    def end_session(self, session_id: int | None) -> None:
        if session_id:
            self._run("UPDATE sessions SET ended_at = now() WHERE id = %s", (session_id,))

    # ---- frames ---------------------------------------------------------
    def insert_frame(self, f: dict) -> int | None:
        row = self._run(
            """INSERT INTO frames (session_id, captured_at, image_path, thumb_path, original_path,
                   width, height, sharpness, brightness, contrast, noise, novelty, keep_reason,
                   enhancements, faces_blurred, hist, heading)
               VALUES (%(session_id)s, %(captured_at)s, %(image_path)s, %(thumb_path)s, %(original_path)s,
                   %(width)s, %(height)s, %(sharpness)s, %(brightness)s, %(contrast)s, %(noise)s,
                   %(novelty)s, %(keep_reason)s, %(enhancements)s, %(faces_blurred)s, %(hist)s, %(heading)s)
               RETURNING id""",
            {"heading": None, **f, "hist": np.asarray(f["hist"], dtype=np.float32)},
            fetch="one",
        )
        return row["id"] if row else None

    _COLUMNS = """id, session_id, captured_at, image_path, thumb_path, original_path, width, height,
                  sharpness, brightness, contrast, noise, novelty, keep_reason, enhancements,
                  faces_blurred, ocr_text, ocr_conf, ocr_items, objects, lat, lon, heading, pinned,
                  enriched_at, caption, caption_tags, caption_model, caption_ms, described_at"""

    def list_frames(self, limit: int = 60, before_id: int | None = None) -> list[dict]:
        if before_id:
            rows = self._run(f"SELECT {self._COLUMNS} FROM frames WHERE id < %s ORDER BY id DESC LIMIT %s",
                             (before_id, limit), fetch="all")
        else:
            rows = self._run(f"SELECT {self._COLUMNS} FROM frames ORDER BY id DESC LIMIT %s",
                             (limit,), fetch="all")
        return rows or []

    def get_frame(self, frame_id: int) -> dict | None:
        return self._run(f"SELECT {self._COLUMNS} FROM frames WHERE id = %s", (frame_id,), fetch="one")

    # ---- Part 2b: understanding ------------------------------------------
    def update_enrichment(self, frame_id: int, ocr_text: str | None, ocr_conf: float | None,
                          ocr_items: list, objects: list, embedding) -> None:
        from psycopg.types.json import Jsonb
        self._run(
            """UPDATE frames SET ocr_text = %s, ocr_conf = %s, ocr_items = %s, objects = %s,
                   embedding = %s, enriched_at = now() WHERE id = %s""",
            (ocr_text, ocr_conf, Jsonb(ocr_items), Jsonb(objects),
             None if embedding is None else np.asarray(embedding, dtype=np.float32), frame_id),
        )

    def frames_to_enrich(self, limit: int = 200) -> list[dict]:
        """Frames stored while the models were still loading (or before Part 2b)."""
        return self._run("SELECT id, image_path FROM frames WHERE enriched_at IS NULL ORDER BY id DESC LIMIT %s",
                         (limit,), fetch="all") or []

    def update_description(self, frame_id: int, caption: str, tags: list, model: str, ms: float) -> None:
        from psycopg.types.json import Jsonb
        self._run(
            """UPDATE frames SET caption = %s, caption_tags = %s, caption_model = %s, caption_ms = %s,
                   described_at = now() WHERE id = %s""",
            (caption or None, Jsonb(tags), model, ms, frame_id),
        )

    def frames_to_describe(self, limit: int = 5) -> list[dict]:
        """Newest frames that were skipped while the describer was busy."""
        return self._run("SELECT id FROM frames WHERE described_at IS NULL ORDER BY id DESC LIMIT %s",
                         (limit,), fetch="all") or []

    # ---------------------------------------------------------------- Part 3: Q&A history
    def insert_qa(self, row: dict) -> int | None:
        from psycopg.types.json import Jsonb
        r = self._run(
            """INSERT INTO qa (source, question, lang, answer, confidence, not_sure, safety_filtered, model,
                               focus_x, evidence, timings, error, has_audio, has_live)
               VALUES (%(source)s, %(question)s, %(lang)s, %(answer)s, %(confidence)s, %(not_sure)s,
                       %(safety_filtered)s, %(model)s, %(focus_x)s, %(evidence)s, %(timings)s, %(error)s,
                       %(has_audio)s, %(has_live)s) RETURNING id""",
            {**row, "evidence": Jsonb(row.get("evidence", [])), "timings": Jsonb(row.get("timings", {}))},
            fetch="one")
        return r["id"] if r else None

    def update_qa(self, qa_id: int, **fields) -> None:
        from psycopg.types.json import Jsonb
        if not fields:
            return
        sets = ", ".join(f"{k} = %({k})s" for k in fields)
        vals = {k: (Jsonb(v) if isinstance(v, (dict, list)) else v) for k, v in fields.items()}
        self._run(f"UPDATE qa SET {sets} WHERE id = %(qa_id)s", {**vals, "qa_id": qa_id})

    def list_qa(self, limit: int = 50) -> list[dict]:
        return self._run("SELECT * FROM qa ORDER BY id DESC LIMIT %s", (limit,), fetch="all") or []

    def delete_old_qa(self, minutes: int) -> list[int]:
        rows = self._run("DELETE FROM qa WHERE asked_at < now() - make_interval(mins => %s) RETURNING id",
                         (minutes,), fetch="all") or []
        return [r["id"] for r in rows]

    def descriptors(self, frame_id: int) -> dict | None:
        row = self._run("SELECT hist, embedding FROM frames WHERE id = %s", (frame_id,), fetch="one")
        if row is None:
            return None
        return {"hist": as_array(row["hist"]), "embedding": as_array(row["embedding"])}

    def search_text(self, q: str, limit: int = 50) -> list[dict]:
        """Matches in what was READ (OCR) or DETECTED (object labels). The whole query or any
        of its words (3+ letters) may match; frames matching more words rank higher."""
        words = [w for w in q.split() if len(w) >= 3]
        pats = [f"%{q}%"] + [f"%{w}%" for w in words]
        return self._run(
            f"""WITH m AS (
                  SELECT f.*, (
                    SELECT count(*) FROM unnest(%(pats)s::text[]) p
                    WHERE unaccent(f.ocr_text) ILIKE unaccent(p)
                       OR unaccent(f.caption) ILIKE unaccent(p)
                       OR EXISTS (SELECT 1 FROM jsonb_array_elements(f.objects) o WHERE o->>'label' ILIKE p)
                       OR EXISTS (SELECT 1 FROM jsonb_array_elements_text(f.caption_tags) t
                                  WHERE unaccent(t) ILIKE unaccent(p))
                  ) AS hits
                  FROM frames f)
                SELECT {self._COLUMNS}, hits FROM m WHERE hits > 0
                ORDER BY hits DESC, captured_at DESC LIMIT %(limit)s""",
            {"pats": pats, "limit": limit}, fetch="all") or []

    def frames_with_text_near(self, label: str, limit: int = 4) -> list[dict]:
        """3.4: newest frames that READ some text AND show the object asked about ("what's written on
        the door?"): the sign is usually on the outside of the door, which the latest view (from
        inside) doesn't show."""
        pat = f"%{label}%"
        return self._run(
            f"""SELECT {self._COLUMNS} FROM frames f
                WHERE coalesce(f.ocr_text, '') <> ''
                  AND (EXISTS (SELECT 1 FROM jsonb_array_elements(f.objects) o WHERE o->>'label' ILIKE %(p)s)
                       OR f.caption ILIKE %(p)s
                       OR EXISTS (SELECT 1 FROM jsonb_array_elements_text(f.caption_tags) t WHERE t ILIKE %(p)s))
                ORDER BY f.captured_at DESC LIMIT %(n)s""",
            {"p": pat, "n": limit}, fetch="all") or []

    def search_embedding(self, vec, limit: int = 50, exclude_id: int | None = None) -> list[dict]:
        """Nearest frames by meaning: cosine distance between CLIP vectors (pgvector <=>)."""
        v = as_array(vec)
        return self._run(
            f"""SELECT {self._COLUMNS}, 1 - (embedding <=> %(v)s) AS score FROM frames
                WHERE embedding IS NOT NULL AND id <> %(ex)s
                ORDER BY embedding <=> %(v)s LIMIT %(limit)s""",
            {"v": v, "ex": exclude_id or -1, "limit": limit}, fetch="all") or []

    def similarity_stats(self, vec) -> tuple[float, float, int]:
        """Mean and spread of a query's similarity to EVERY stored frame - the "background level"
        a real match has to stand out from."""
        row = self._run(
            """SELECT avg(1 - (embedding <=> %(v)s)) AS mean, stddev_pop(1 - (embedding <=> %(v)s)) AS sd,
                      count(*) AS n FROM frames WHERE embedding IS NOT NULL""",
            {"v": as_array(vec)}, fetch="one")
        if not row or not row["n"]:
            return 0.0, 0.0, 0
        return float(row["mean"] or 0), float(row["sd"] or 0), int(row["n"])

    def search_histogram(self, hist, limit: int = 50, exclude_id: int | None = None) -> list[dict]:
        """Nearest frames by colour distribution (QBIC-style CBIR, Ch. 1 & 3): Euclidean distance
        between 96-bin HSV histograms (pgvector <->). Smaller distance = more similar colours."""
        h = as_array(hist)
        return self._run(
            f"""SELECT {self._COLUMNS}, hist <-> %(h)s AS distance FROM frames
                WHERE hist IS NOT NULL AND id <> %(ex)s
                ORDER BY hist <-> %(h)s LIMIT %(limit)s""",
            {"h": h, "ex": exclude_id or -1, "limit": limit}, fetch="all") or []

    def delete_expired(self, minutes: int) -> list[dict]:
        """Privacy retention: delete old, unpinned frames; returns their file paths."""
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=minutes)
        rows = self._run(
            """DELETE FROM frames WHERE captured_at < %s AND NOT pinned
               RETURNING image_path, thumb_path, original_path""",
            (cutoff,), fetch="all",
        )
        return rows or []

    def delete_recent(self, minutes: float) -> list[dict]:
        """3.9 privacy: "Yanwa, forget the last 5 minutes" - delete the frames of the last N minutes, pinned too."""
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=minutes)
        rows = self._run("DELETE FROM frames WHERE captured_at >= %s RETURNING image_path, thumb_path, original_path",
                         (cutoff,), fetch="all")
        self._run("DELETE FROM qa WHERE asked_at >= %s", (cutoff,))
        return rows or []

    def stats(self) -> dict:
        row = self._run(
            """SELECT count(*) AS frames,
                      count(*) FILTER (WHERE cardinality(enhancements) > 0) AS enhanced,
                      count(*) FILTER (WHERE enriched_at IS NOT NULL) AS enriched,
                      count(*) FILTER (WHERE ocr_text IS NOT NULL AND ocr_text <> '') AS with_text,
                      count(*) FILTER (WHERE described_at IS NOT NULL) AS described,
                      coalesce(sum(faces_blurred), 0) AS faces_blurred,
                      min(captured_at) AS oldest,
                      pg_database_size(current_database()) AS db_bytes
               FROM frames""",
            fetch="one",
        )
        if not row:
            return {}
        out = dict(row)
        out["oldest"] = out["oldest"].timestamp() if out["oldest"] else None
        return out
