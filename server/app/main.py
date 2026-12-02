"""Yanwa - AI server.

Part 1: stream intake + live status.  Part 2a: frame selection, enhancement, privacy, storage.
Part 2b: understanding (OCR, objects, meaning vectors, descriptions) and search.
Part 3: Yanwa - voice questions (wake word / tap / typed), answers from the camera's frames, voice replies.
Run:  .venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # 3.2: leave CPU cores for video decoding and the browser

from . import logtee

_log = logtee.start()
if _log:
    print(f"[server] log file: {_log}", flush=True)

import asyncio
import random
import re
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles

from . import config
from . import search
from .assistant import Assistant, PhoneHub, run_answer_retention
from .brain import Brain
from .compass import compass
from .trail import trail
from .db import Database
from .describer import Describer, DescriberWorker
from .enricher import Enricher
from .frame_selector import FrameSelector, run_retention
from .models import ModelHub
from .serialize import frame_json
from .stream_reader import StreamReader
from .tts import Speaker
from .voice import SpeechRecognizer, VoiceListener

config.FRAMES_DIR.mkdir(parents=True, exist_ok=True)

db = Database(config.DATABASE_URL)
reader = StreamReader(config.RTSP_URL)
selector = FrameSelector(db)
hub = ModelHub()
enricher = Enricher(db, hub)
describer = DescriberWorker(db, Describer(), after=hub.ready)


def _on_stored(frame_id, img) -> None:
    enricher.submit(frame_id, img)   # OCR + objects + meaning (must keep up)
    describer.submit(frame_id, img)  # one-sentence description (newest first, may skip)


listener = VoiceListener(SpeechRecognizer())
phone = PhoneHub()
assistant = Assistant(db, reader, listener, Brain(db, hub, selector.faces), Speaker(), describer, phone)

selector.on_stored = _on_stored
enricher.listeners.append(selector.annotate)
enricher.listeners.append(assistant.banter.on_frame)   # 3.9: football banter looks at every kept frame
describer.listeners.append(selector.annotate)
reader.on_frame = selector.submit
reader.on_connect = selector.on_connect
reader.on_disconnect = selector.on_disconnect
reader.on_audio = listener.feed
_stop = threading.Event()

# Which way is "up". The phone's motion sensor reports how the phone is held
# (sensor) and how Safari has rotated its screen (screen). Frames are rotated by
# the sum so the scene is upright. "motion" says whether the sensor is delivering data.
orientation = {"sensor": 0, "screen": 0, "motion": "off"}


def apply_orientation() -> None:
    reader.rotation = (orientation["sensor"] + orientation["screen"]) % 360


@asynccontextmanager
async def lifespan(app: FastAPI):
    phone.loop = asyncio.get_running_loop()
    db.keep_connecting()
    hub.load_in_background()
    enricher.start()
    describer.start()
    selector.start()
    reader.start()
    listener.start()
    assistant.start()
    threading.Thread(target=run_answer_retention, daemon=True, name="answer-retention",
                     args=(db, config.RETENTION_MINUTES, config.QA_RETENTION_MINUTES, _stop)).start()
    threading.Thread(target=run_retention, args=(db, config.FRAMES_DIR, config.RETENTION_MINUTES, _stop),
                     daemon=True, name="retention").start()
    yield
    _stop.set()
    reader.stop()
    selector.stop()
    enricher.stop()
    describer.stop()
    listener.stop()
    assistant.livemap.stop()
    db.close()


app = FastAPI(title="Yanwa - AI server", lifespan=lifespan)
# Stored frames are served as files: /media/<day>/<name>.jpg
app.mount("/media", StaticFiles(directory=config.FRAMES_DIR), name="media")

_db_stats = {"value": {}, "at": 0.0}


def db_stats() -> dict:
    """Database totals, refreshed at most every 3 s (several dashboards may poll)."""
    if time.time() - _db_stats["at"] > 3:
        _db_stats["value"] = db.stats() if db.available else {}
        _db_stats["at"] = time.time()
    return _db_stats["value"]


def _models_summary() -> dict:
    m = hub.summary()
    if describer.d.choice != "off":
        m = {**m, "status": {**m["status"], "describer": describer.d.status}}
    return m


def full_status() -> dict:
    return {
        "stream": reader.get_status(),
        "orientation": orientation,
        "pipeline": selector.summary(),
        "models": _models_summary(),
        "enricher": enricher.summary(),
        "describer": describer.summary(),
        "voice": assistant.summary(),
        "db": {**db_stats(), "available": db.available, "error": db.error,
               "retention_minutes": config.RETENTION_MINUTES},
    }


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "rtsp_url": config.RTSP_URL, **full_status()}


@app.get("/api/snapshot.jpg")
def snapshot() -> Response:
    """The latest frame exactly as the AI server sees it (already upright)."""
    jpg = reader.snapshot_jpeg()
    if jpg is None:
        return JSONResponse({"error": "no frame yet"}, status_code=404)
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/frames")
def list_frames(limit: int = 60, before: int | None = None) -> dict:
    """Stored frames, newest first. `before` = id for paging back in time."""
    rows = db.list_frames(min(max(limit, 1), 200), before)
    return {"frames": [frame_json(r) for r in rows], "db_available": db.available,
            "retention_minutes": config.RETENTION_MINUTES, "now": datetime.now(timezone.utc).timestamp()}


@app.get("/api/frames/{frame_id}")
def get_frame(frame_id: int) -> dict:
    row = db.get_frame(frame_id)
    if not row:
        raise HTTPException(404, "frame not found (it may have been deleted by the retention policy)")
    return frame_json(row)


@app.get("/api/frames/{frame_id}/similar")
def similar(frame_id: int) -> dict:
    """Frames that look like this one — colour histogram vs AI embedding, side by side."""
    out = search.similar_to_frame(db, frame_id)
    if out is None:
        raise HTTPException(404, "frame not found")
    return out


@app.get("/api/search")
def search_text(q: str, limit: int = 24) -> dict:
    """Search what the camera saw, in any language (text read + objects + meaning)."""
    if not q.strip():
        raise HTTPException(400, "empty query")
    return search.text_search(db, hub, q, min(max(limit, 1), 60))


@app.post("/api/search/image")
async def search_image(file: UploadFile = File(...)) -> dict:
    """Search by photo: find stored frames that look like the uploaded picture."""
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "not an image")
    return await asyncio.to_thread(search.image_search, db, hub, img)


# ---------------------------------------------------------------- Part 3: Yanwa
class AskBody(BaseModel):
    text: str
    lang: str | None = None


@app.post("/api/ask")
async def ask(body: AskBody) -> dict:
    """Type a question on the dashboard (handy for demos and for the test results)."""
    if not body.text.strip():
        raise HTTPException(400, "empty question")
    out = await asyncio.to_thread(assistant.ask, body.text.strip(), body.lang, "typed")
    if "error" in out and out.get("answer") is None:
        raise HTTPException(409, out["error"])
    return out


# ---------------------------------------------------------------- 3.7: caretaker + contacts
class CaretakerBody(BaseModel):
    text: str
    lang: str | None = None
    sender: str = ""


@app.post("/api/caretaker/say")
async def caretaker_say(body: CaretakerBody) -> dict:
    """A message typed on the dashboard, read out on the phone in the language it was written in."""
    if not body.text.strip():
        raise HTTPException(400, "empty message")
    return await asyncio.to_thread(assistant.caretaker_say, body.text, body.lang, body.sender)


class TalkBody(BaseModel):
    on: bool


@app.post("/api/caretaker/talk")
def caretaker_talk(body: TalkBody) -> dict:
    assistant.caretaker_talk(body.on)
    return {"ok": True}


class ContactBody(BaseModel):
    name: str
    number: str
    aliases: str = ""


@app.get("/api/faces")
def list_faces() -> dict:
    from .faces import facebook
    return facebook.summary()


@app.delete("/api/faces/{name}")
def delete_face(name: str) -> dict:
    from .faces import facebook
    return {"removed": facebook.forget(name)}


@app.get("/api/contacts")
def list_contacts() -> dict:
    from .contacts import contacts
    return {"contacts": contacts.items}


@app.post("/api/contacts")
def add_contact(body: ContactBody) -> dict:
    from .contacts import contacts
    try:
        return {"contact": contacts.add(body.name, body.number, body.aliases)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/contacts/{name}")
def delete_contact(name: str) -> dict:
    from .contacts import contacts
    return {"removed": contacts.remove(name)}


@app.get("/api/qa")
def qa_history(limit: int = 30) -> dict:
    """Questions and answers, newest first (text only - no audio is stored)."""
    if db.available:
        rows = db.list_qa(min(max(limit, 1), 100))
        items = []
        for r in rows:
            key = str(r["id"])
            items.append({**r, "asked_at": r["asked_at"].timestamp(), "key": key,
                          "audio_url": f"/api/answers/{key}.mp3" if (config.ANSWERS_DIR / f"{key}.mp3").exists() else None,
                          "live_url": f"/api/answers/{key}/live.jpg" if (config.ANSWERS_DIR / f"{key}_live.jpg").exists() else None})
        return {"items": items, "db_available": True}
    return {"items": assistant.history[:limit], "db_available": False}


@app.get("/api/answers/{key}.mp3")
def answer_audio(key: str) -> FileResponse:
    path = config.ANSWERS_DIR / f"{key}.mp3"
    # 3.7.1: keys are "123", "t123", "p<hash>" (first sentence), "c123" (caretaker) - the old digits-only
    # check refused the new ones, the phone then fell back to its robotic built-in voice
    if not re.fullmatch(r"[a-z0-9]{1,40}", key) or not path.exists():
        raise HTTPException(404, "answer audio not found (deleted after 30 minutes)")
    return FileResponse(path, media_type="audio/mpeg")


@app.get("/api/cues/{key}.mp3")
def cue_audio(key: str) -> FileResponse:
    """Short fixed phrases ("turn left", "sorry, say it again"), made once and reused."""
    path = config.ANSWERS_DIR / f"cue_{key}.mp3"
    if not re.fullmatch(r"[a-z0-9_]{2,40}", key) or not path.exists():
        raise HTTPException(404, "cue not found")
    return FileResponse(path, media_type="audio/mpeg")


PHRASES = {
    "camera_on": {"en": "Camera on. Say Yanwa, or tap the screen, to ask a question.",
                  "ar": "الكاميرا شغّالة. قول Yanwa أو دقّ عالشاشة لتسأل.",
                  "fr": "Caméra allumée. Dis Yanwa, ou touche l'écran, pour poser une question.",
                  "es": "Cámara encendida. Di Yanwa o toca la pantalla para preguntar.",
                  "de": "Kamera an. Sag Yanwa oder tippe auf den Bildschirm, um etwas zu fragen.",
                  "ru": "Камера включена. Скажи Янва или нажми на экран, чтобы спросить."},
    "connection_lost": {"en": "Connection lost.", "ar": "انقطع الاتصال.", "fr": "Connexion perdue.",
                        "es": "Conexión perdida.", "de": "Verbindung verloren.", "ru": "Связь потеряна."},
    "stream_failed": {"en": "Could not start the camera.", "ar": "ما قدرت شغّل الكاميرا.",
                      "fr": "Impossible de démarrer la caméra.", "es": "No pude iniciar la cámara.",
                      "de": "Die Kamera konnte nicht starten.", "ru": "Не удалось включить камеру."},
    # 3.8.2 (Alex): the goodbye, with a little beat played by the phone underneath
    "stopped": {"en": "Stopped. But don't forget... you'll never walk alone!",
                "ar": "وقّفت. بس ما تنسى إنّو... you'll never walk alone!",
                "fr": "J'ai arrêté. Mais n'oublie pas... you'll never walk alone!",
                "es": "Me detuve. Pero no lo olvides... you'll never walk alone!",
                "de": "Gestoppt. Aber vergiss nicht... you'll never walk alone!",
                "ru": "Остановлено. Но не забывай... you'll never walk alone!"},
}


@app.get("/api/phrase/{name}.mp3")
def phrase_audio(name: str) -> FileResponse:
    """3.7.1: the phone's own sentences ("Camera on...") in Yanwa's real voice and language, made once."""
    if name not in PHRASES:
        raise HTTPException(404, "unknown phrase")
    lang = os.getenv("WOL_PREFERRED_LANG", "en").strip().lower()
    lang = lang if lang in PHRASES[name] else "en"
    import hashlib
    tag = hashlib.sha1(PHRASES[name][lang].encode()).hexdigest()[:6]   # 3.8.2: new text -> new file
    path = config.ANSWERS_DIR / f"phrase_{name}_{lang}_{tag}.mp3"
    if not path.exists():
        if not assistant.speaker.available():
            raise HTTPException(503, "no voice configured")
        path.write_bytes(assistant.speaker.synthesize(PHRASES[name][lang], lang, cache=True))
    return FileResponse(path, media_type="audio/mpeg")


def _seg_overlay(frame, seg) -> bytes:
    """Each segmentation class in its colour over the picture, with the names of the biggest regions.
    Walkable floor green, doors orange, stairs red."""
    import cv2
    import numpy as np
    h, w = frame.shape[:2]
    rng = np.random.default_rng(7)
    palette = rng.integers(40, 255, size=(256, 3), dtype=np.uint8)
    segm = assistant.livemap.seg
    for ids, col in ((segm.walkable, (60, 200, 60)), (segm.door, (255, 160, 0)), (segm.stairs, (0, 0, 255))):
        palette[ids] = col
    colour = palette[np.clip(seg, 0, 255)]
    colour = cv2.resize(colour, (w, h), interpolation=cv2.INTER_NEAREST)
    out = cv2.addWeighted(frame, 0.45, colour, 0.55, 0)
    counts = np.bincount(seg.ravel(), minlength=len(segm.names))
    for cid in np.argsort(counts)[::-1][:8]:
        if counts[cid] < seg.size * 0.015:
            break
        ys, xs = np.nonzero(seg == cid)
        cx, cy = int(xs.mean() / seg.shape[1] * w), int(ys.mean() / seg.shape[0] * h)
        name = segm.names[cid] if cid < len(segm.names) else str(cid)
        cv2.putText(out, name, (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(out, name, (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes()


# ---------------------------------------------------------------- 3.9: test results (brief deliverable)
class FeedbackBody(BaseModel):
    value: int            # 1 correct, 0 partly, -1 wrong
    note: str = ""


@app.post("/api/qa/{qa_id}/feedback")
def qa_feedback(qa_id: int, body: FeedbackBody) -> dict:
    """👍 / 👎 under an answer on the Yanwa · Q&A tab -> answer accuracy in the test results."""
    from . import evaluate
    if body.value not in (1, 0, -1):
        raise HTTPException(400, "value must be 1, 0 or -1")
    row = None
    if db.available:
        row = db._run("SELECT * FROM qa WHERE id = %s", (qa_id,), fetch="one")
    if not row:
        raise HTTPException(404, "answer not found")
    db._run("UPDATE qa SET feedback = %s, feedback_note = %s WHERE id = %s", (body.value, body.note[:300], qa_id))
    evaluate.record_feedback(row, body.value, body.note)
    return {"ok": True}


_eval_state: dict = {"running": False, "progress": "", "error": None}


@app.post("/api/tests/search")
def run_search_test() -> dict:
    """Runs the search-quality test in the background (about 1 minute, ~$0.01)."""
    from . import evaluate
    if _eval_state["running"]:
        return {"started": False, **_eval_state}

    def job():
        _eval_state.update(running=True, error=None, progress="starting")
        try:
            evaluate.search_quality(db, hub, assistant.brain,
                                    progress=lambda m: _eval_state.update(progress=m))
            _eval_state["progress"] = "done"
            print("[tests] search-quality test finished", flush=True)
        except Exception as e:
            _eval_state["error"] = str(e)
            print(f"[tests] search-quality test failed: {e}", flush=True)
        finally:
            _eval_state["running"] = False
    threading.Thread(target=job, daemon=True).start()
    return {"started": True}


@app.post("/api/sos/{action}")
def sos_action(action: str) -> dict:
    """3.11 caretaker: ack ("I'm on it" -> Yanwa tells the person), resolve (banner off), test (presentation)."""
    if action == "ack":
        return {"ok": assistant.sos.ack()}
    if action == "resolve":
        assistant.sos.resolve()
        return {"ok": True}
    if action == "test":
        assistant.sos.alert("test from the dashboard")
        return {"ok": True}
    if action == "test-fall":
        assistant.sos.fall_detected()
        return {"ok": True}
    raise HTTPException(400, "action must be ack, resolve, test or test-fall")


class ModesBody(BaseModel):
    offline: bool | None = None
    live: bool | None = None


@app.post("/api/modes")
def set_modes(body: ModesBody) -> dict:
    """3.10.1: offline mode / live AI mode from the dashboard too (the same as saying it)."""
    from .offline import offline
    if body.offline is not None and body.offline != offline.on:
        offline.set(body.offline)
    if body.live is not None and body.live != assistant.live_mode.on:
        assistant.live_mode.set(body.live)
    return {"offline": offline.on, "live": assistant.live_mode.on}


@app.post("/api/banter/{club}")
def banter_now(club: str) -> dict:
    """3.9: presentation button - say a football joke now (club = lfc | mufc)."""
    if club not in ("lfc", "mufc"):
        raise HTTPException(400, "club must be lfc or mufc")
    return {"said": assistant.banter.speak(club, item=random.choice(["football jersey", "scarf", "banner", "flag"]))}


@app.get("/api/tests")
def test_results() -> dict:
    from . import evaluate
    return {"speed": evaluate.speed(db, assistant, enricher, selector, reader),
            "search": evaluate.latest_search(), "answers": evaluate.answers(), "search_job": _eval_state}


@app.get("/api/tests/report.md")
def test_report() -> Response:
    """The test results as a Markdown file (for the README / the slides)."""
    from . import evaluate
    md = evaluate.report_md(evaluate.speed(db, assistant, enricher, selector, reader), evaluate.latest_search(),
                            evaluate.answers())
    evaluate.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (evaluate.RESULTS_DIR / "test-results.md").write_text(md, encoding="utf-8")
    return Response(md, media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="test-results.md"'})


@app.get("/api/logs")
def server_log(request: Request, lines: int = 400, grep: str = "") -> Response:
    """3.8: the end of this run's server log, readable in a browser ON THE LAPTOP ONLY (the phone and other
    devices get 403). For debugging: https://localhost:5173/api/logs?lines=600&grep=guide"""
    fwd = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    who = fwd or (request.client.host if request.client else "")
    if who not in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost"):
        raise HTTPException(403, "the server log can only be opened on the laptop itself")
    if not _log:
        raise HTTPException(404, "no log file for this run")
    try:
        text = open(_log, encoding="utf-8", errors="replace").read().splitlines()
    except OSError as e:
        raise HTTPException(404, f"log not readable: {e}")
    if grep:
        text = [ln for ln in text if grep.lower() in ln.lower()]
    lines = max(10, min(lines, 5000))
    return Response("\n".join(text[-lines:]), media_type="text/plain; charset=utf-8",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/segmentation.jpg")
def segmentation_view() -> Response:
    """3.7.1: what segmentation sees right now, over the live picture (Live tab)."""
    lm = assistant.livemap
    ld = lm.last_depth
    live = assistant.reader.latest_frame()
    if ld is None or ld[2] is None or live is None:
        raise HTTPException(404, "no segmentation yet (phone streaming? model loaded?)")
    return Response(_seg_overlay(live[0], ld[2]), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


_seg_cache: dict[int, bytes] = {}
_obj_cache: dict[int, bytes] = {}


@app.get("/api/frames/{frame_id}/outlines.jpg")
def frame_outlines(frame_id: int) -> Response:
    """3.8.2: the EXACT outline of each detected object (instance segmentation: MobileSAM prompted with the
    detector's box), coloured, with its name - instead of a rectangle that also contains the background."""
    import cv2
    from .segment import masks_for_boxes
    if frame_id in _obj_cache:
        return Response(_obj_cache[frame_id], media_type="image/jpeg")
    row = db.get_frame(frame_id)
    if not row:
        raise HTTPException(404, "frame not found (it may have been deleted by the retention policy)")
    frame = cv2.imread(str(config.FRAMES_DIR / row["image_path"]))
    if frame is None:
        raise HTTPException(404, "image file missing")
    objs = [o for o in (row.get("objects") or []) if o.get("box")][:12]
    masks = masks_for_boxes(assistant.livemap.masker, frame, [o["box"] for o in objs])
    if objs and all(m is None for m in masks):
        raise HTTPException(503, "outline model (MobileSAM) not available")
    out = frame.copy()
    palette = [(66, 135, 245), (245, 66, 96), (66, 245, 135), (245, 194, 66), (178, 66, 245), (66, 230, 245),
               (245, 132, 66), (155, 245, 66), (245, 66, 210), (66, 90, 245), (200, 200, 200), (120, 60, 30)]
    order = sorted(range(len(objs)), key=lambda i: -(masks[i].sum() if masks[i] is not None else 0))
    for i in order:                    # big objects first, small ones drawn on top
        m = masks[i]
        if m is None:
            continue
        col = np.array(palette[i % len(palette)], np.uint8)
        out[m] = (out[m] * 0.5 + col * 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, tuple(int(c) for c in col), 3)
    for i in order:
        m = masks[i]
        if m is None:
            continue
        ys, xs = np.nonzero(m)
        o = objs[i]
        name = f"{o['label']} {round(100 * float(o.get('conf', 0)))}%"
        cx, cy = int(xs.mean()), int(ys.mean())
        cv2.putText(out, name, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(out, name, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    jpg = buf.tobytes()
    if len(_obj_cache) > 200:
        _obj_cache.clear()
    _obj_cache[frame_id] = jpg
    return Response(jpg, media_type="image/jpeg")


@app.get("/api/frames/{frame_id}/segmentation.jpg")
def frame_segmentation(frame_id: int) -> Response:
    """3.8: segmentation of a STORED frame (Timeline): every pixel labelled (floor, wall, bed, door...),
    instead of the detector's boxes around a few objects. Computed on demand, kept in memory."""
    import cv2
    if frame_id in _seg_cache:
        return Response(_seg_cache[frame_id], media_type="image/jpeg")
    row = db.get_frame(frame_id)
    if not row:
        raise HTTPException(404, "frame not found (it may have been deleted by the retention policy)")
    segm = assistant.livemap.seg
    if not segm.ready():
        raise HTTPException(503, "segmentation model not loaded")
    frame = cv2.imread(str(config.FRAMES_DIR / row["image_path"]))
    if frame is None:
        raise HTTPException(404, "image file missing")
    seg = segm.segment(frame, frame.shape[:2])
    if seg is None:
        raise HTTPException(503, "segmentation failed")
    jpg = _seg_overlay(frame, seg)
    if len(_seg_cache) > 200:
        _seg_cache.clear()
    _seg_cache[frame_id] = jpg
    return Response(jpg, media_type="image/jpeg")


@app.get("/api/answers/{key}/live.jpg")
def answer_live(key: str) -> FileResponse:
    path = config.ANSWERS_DIR / f"{key}_live.jpg"
    if not re.fullmatch(r"[a-z0-9]{1,40}", key) or not path.exists():
        raise HTTPException(404, "image not found (deleted after 30 minutes)")
    return FileResponse(path, media_type="image/jpeg")


@app.websocket("/ws/status")
async def ws_status(ws: WebSocket) -> None:
    """Pushes live status twice a second to the dashboard and phone."""
    await ws.accept()
    try:
        while True:
            status = await asyncio.to_thread(full_status)
            await ws.send_json({"type": "status", **status}, mode="text")
            await asyncio.sleep(0.5)
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.websocket("/ws/phone")
async def ws_phone(ws: WebSocket) -> None:
    """Both ways with the phone.
    Phone -> server: orientation, heading (compass, gyro-stabilised), gps, step, "listen" (tap), playback_start / playback_done,
                     torch_caps / torch_state.
    Server -> phone: voice_state, question (what was heard), answer (text + audio URL + stereo pan),
                     say (short cue), guide (beacon ping), stop, torch (on/off)."""
    await ws.accept()
    phone.sockets.add(ws)
    await ws.send_json({"type": "voice_state", "state": listener.state})
    try:
        while True:
            msg = await ws.receive_json()
            kind = msg.get("type")
            if kind == "listen":
                listener.arm("tap")
                continue
            if kind == "stop_talk":            # 3.7: double-tap on the phone = "stop"
                assistant.stop_talking(assistant.last_lang)
                continue
            if kind == "playback_start":
                assistant.playback_started()
                continue
            if kind == "playback_done":
                assistant.playback_finished()
                continue
            if kind == "heading":
                try:
                    compass.update(float(msg["deg"]), msg.get("acc"), msg.get("pitch"))
                except (KeyError, TypeError, ValueError):
                    pass
                continue
            if kind == "gps":
                try:
                    from .route import gps
                    gps.update(float(msg["lat"]), float(msg["lon"]), float(msg.get("acc", 50)))
                except (KeyError, TypeError, ValueError):
                    pass
                continue
            if kind == "torch_caps":
                assistant.torch_supported = bool(msg.get("supported"))
                continue
            if kind == "torch_result":
                assistant.torch_reply(msg)
                continue
            if kind == "fall":                  # 3.11: the phone's accelerometer saw a fall
                assistant.sos.fall_detected()
                continue
            if kind == "step":
                try:
                    trail.on_step(int(msg.get("n", 0)))
                except (TypeError, ValueError):
                    pass
                continue
            if kind == "orientation":
                orientation["sensor"] = int(msg.get("sensor", 0)) % 360
                orientation["screen"] = int(msg.get("screen", 0)) % 360
                orientation["motion"] = str(msg.get("motion", "active"))
                apply_orientation()
                print(f"[phone] orientation: motion={orientation['motion']} "
                      f"sensor={orientation['sensor']} screen={orientation['screen']} "
                      f"-> rotate {reader.rotation} deg", flush=True)
    except (WebSocketDisconnect, RuntimeError, ValueError):
        pass
    finally:
        phone.sockets.discard(ws)
        orientation["motion"] = "off"
        if not phone.sockets:
            assistant.guide.stop_guiding()  # the phone left: no guidance continues into the next session
            assistant.playback_finished()   # 3.7.3: and Yanwa is no longer "talking" (no "done" will come)
