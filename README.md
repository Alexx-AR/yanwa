# Yanwa — a voice assistant with eyes

**Course project · Multimedia Database & Image Processing · Université Antonine · Fall 2026–2027**
**Author:** Alex Abou Rjeily

An iPhone streams live video to a laptop. The laptop keeps the useful frames, cleans them up, reads the
text, recognises objects, measures distances and stores everything in a **multimedia database**.
A blind or low-vision person asks questions out loud — in **Lebanese Arabic, English, French, Spanish,
German or Russian** — and hears a short, honest answer. It warns about obstacles without being asked,
remembers where things were, and can guide the person back to them.

> Yanwa is a helper, not a replacement for a white cane or a guide dog. It **never says something is
> "safe"**, and it says **"I'm not sure"** when the evidence is weak.

![Yanwa dashboard, Live tab](docs/dashboard-live.png)

---

## Contents
1. [What it does](#1-what-it-does)
2. [Architecture](#2-architecture)
3. [Technologies and why they were chosen](#3-technologies-and-why-they-were-chosen)
4. [Image processing pipeline](#4-image-processing-pipeline)
5. [The multimedia database and search](#5-the-multimedia-database-and-search)
6. [Answers: honesty and safety](#6-answers-honesty-and-safety)
7. [Privacy](#7-privacy)
8. [Test results](#8-test-results)
9. [Run it (Windows)](#9-run-it-windows)
10. [Voice commands](#10-voice-commands)
11. [Project layout](#11-project-layout)
12. [Troubleshooting](#12-troubleshooting)
13. [Limitations and future work](#13-limitations-and-future-work)
14. [The name](#14-the-name)

---

## 1. What it does

| Area | Feature |
|---|---|
| **See** | Live video from the phone, about 30 fps, delay under a second |
| **Keep** | Only sharp, new frames are stored; dark, noisy, washed-out or soft frames are enhanced first; faces are pixelated |
| **Understand** | Text (OCR), objects (open vocabulary), a meaning vector per frame, a one-line description, depth in metres, segmentation |
| **Remember** | PostgreSQL + pgvector: search by words in any language, by meaning, or by photo (colour histogram vs CLIP) |
| **Answer** | Voice questions in 6 languages, live picture + memories, a confidence score, "I'm not sure" below 0.45 |
| **Keep safe** | Obstacle, stairs and closed-door warnings while walking, unasked; "take me back to …" guidance |
| **Daily life** | Read a whole page, count money, name colours, check the lights, check an outfit, "tell me when you see bus 15", saved places, calls to contacts |
| **Emergency** | "Help!" or a detected fall → "Are you OK?" → alarm on the caretaker dashboard with location and video |
| **Caretaker** | Dashboard with live video, timeline, search, conversations, messages read aloud, push-to-talk, test results |
| **Offline** | If the cloud is unavailable, a local model answers |

---

## 2. Architecture

One live stream feeds three jobs: **remember**, **answer** and **keep safe**.

```mermaid
flowchart LR
  P["iPhone · Safari web app<br/>camera · mic · compass · GPS · motion"] -- "WebRTC (WHIP)" --> M["MediaMTX<br/>media server"]
  P -- "WebSocket (sensors, voice replies)" --> S
  M -- "RTSP" --> S["Python AI server<br/>FastAPI · PyAV · CUDA"]
  M -- "WebRTC (WHEP)" --> D["Dashboard<br/>React + Vite"]
  S --> R["Remember<br/>select · enhance · blur faces · OCR · objects · CLIP · describe"]
  R --> DB[("PostgreSQL + pgvector<br/>frames · text · vectors · Q&A")]
  S --> A["Answer<br/>VAD · Whisper / Azure ar-LB · vision-language model · TTS"]
  S --> K["Keep safe<br/>depth · segmentation · warnings · guidance"]
  DB --> A
  S -- "REST + WebSocket" --> D
```

1. **Phone** — a web page in Safari sends camera + microphone over WebRTC, and compass, steps, GPS and motion over a WebSocket.
2. **MediaMTX** — receives WebRTC (WHIP), serves RTSP to Python and WebRTC (WHEP) to the dashboard.
3. **AI server** — decodes the stream with PyAV and runs three jobs in parallel on the GPU.
4. **Database** — every kept frame with its metadata, text, objects, colour histogram and CLIP vector.
5. **Dashboard** — what the caretaker (and the professor) sees.

---

## 3. Technologies and why they were chosen

| Layer | Technology | Why this one | Alternatives considered |
|---|---|---|---|
| Phone app | Web app in Safari (React 19 + TypeScript + Vite) | WebRTC built in; no Mac or Apple developer account needed | React Native / Expo (Expo Go has no WebRTC), native Swift (needs a Mac) |
| Streaming | **WebRTC** with **WHIP / WHEP** | Real-time (under 1 s), audio + video, adaptive bitrate | RTMP (not in browsers), HLS (3–10 s delay), MJPEG (no audio) |
| Media server | **MediaMTX** | One small program: WebRTC in, RTSP + WebRTC out | Janus (complex), Wowza (paid) |
| Decoding | **PyAV** (FFmpeg) | Video + audio from one stream, handles resolution changes | OpenCV VideoCapture (no audio, fixed size) |
| Server | **FastAPI** + WebSockets | Async, fast, Python AI ecosystem | Flask (synchronous), Node.js (second language) |
| Image processing | **OpenCV** + NumPy | Laplacian, histograms, CLAHE, bilateral, NL-means, unsharp mask | — |
| Faces (privacy) | **YuNet** | Small, accurate, side faces | Haar cascades (misses, false positives), MTCNN (slower) |
| Text | **EasyOCR** | Scene text, Arabic + Latin, GPU | Tesseract (scanned documents), PaddleOCR (install conflicts) — benchmark included |
| Objects | **YOLO-World v2-s** | Open vocabulary: door, stairs, exit sign, banknote, any word | YOLOv8 COCO (80 fixed classes), DETR (slow) |
| Meaning | **Multilingual CLIP** (XLM-R ViT-B/32) | Same 512-d space for images and text in 100+ languages | OpenAI CLIP (English only) |
| Descriptions | **Qwen3.5-0.8B** via Ollama | A one-line caption per frame, free, local | Florence-2 (benchmark included) |
| Depth | **Depth Anything V2 Metric Indoor Small** | Distance in metres from one camera | MiDaS (relative depth only), LiDAR (Pro iPhones only) |
| Segmentation | **SegFormer-B0 (ADE20K)** + **MobileSAM** | Scene per pixel (floor, door, stairs) + exact object outline | DeepLabV3 (heavier), SAM ViT-H (~60× bigger) |
| Database | **PostgreSQL 17 + pgvector** (HNSW, cosine) | SQL + vectors in one query, one system | MongoDB (weak vectors), FAISS (no database), Pinecone (paid service) |
| Search | **Reciprocal Rank Fusion** (k = 60) | Fuses literal + meaning rankings without score tuning | Weighted sum (needs tuning per query) |
| Voice detection | **Silero VAD** | Neural, ignores fans and noise | Energy threshold |
| Speech to text | **Whisper large-v3-turbo** (local) + **Azure Speech ar-LB** | Multilingual and private; Azure for Lebanese Arabic | Cloud-only STT |
| Answers | **gpt-4.1-mini** (Azure OpenAI) → **Amazon Nova** (Bedrock) → **Qwen3-VL 8B** (Ollama) | Fast, cheap, good Lebanese; always a fallback | GPT-4o (slower, pricier), Gemini free tier (trains on data) |
| Voice | **gpt-4o-mini-tts** + **Azure neural voices** | Natural Lebanese style; cached fixed sentences | Azure only (robotic in Lebanese) |
| Faces (consent) | **YuNet + SFace** | 128-number face vector, laptop only, after consent | — |
| Infrastructure | **Docker** (database), **CUDA** on an RTX 4080 laptop GPU | One-command database; all local models together (~6 GB VRAM) | — |

---

## 4. Image processing pipeline

About 3 frames per second are examined; most are thrown away.

| Step | Method | Purpose |
|---|---|---|
| Sharpness | Variance of the **Laplacian** | Keep the sharpest frame of each burst |
| Novelty | **dHash** (Hamming ≥ 12) and **HSV histogram** (Bhattacharyya) | Keep only frames that show something new |
| Diagnosis | Mean / std of brightness, noise estimate, sharpness | Decide which fix (if any) is needed |
| Dark | **CLAHE** on the L channel of LAB + **gamma** | Brighten without shifting colours |
| Noisy | **Bilateral filter**; very dark → **fast NL-means** | Remove noise, keep edges |
| Washed out | Percentile **contrast stretch** | Restore contrast |
| Soft | **Unsharp mask** (never on noisy frames) | Sharpen edges |
| Privacy | **YuNet** faces → strong **pixelation** | Before storage and before any cloud call |
| Colour names | **MobileSAM** mask → **k-means (k = 3) in LAB** → HSV naming | "dark blue, with some white" |
| Lights | HSV value mean / 95th percentile + bright colourless blobs | "the lights look on" |
| Closed doors | Median **depth** inside the door box vs its frame + segmentation vote | flat = closed, ≥ 0.8 m deeper = open |

The original (face-blurred) frame is kept next to the enhanced one, so the Timeline shows before / after.

---

## 5. The multimedia database and search

**Tables:** `sessions`, `frames`, `qa`.

`frames` holds, for each kept frame: time, file paths (enhanced, original, thumbnail), quality metrics
(sharpness, brightness, contrast, noise, novelty), enhancements applied, faces blurred, OCR text + boxes,
objects (JSONB), description, GPS + heading, a **96-bin HSV histogram** `vector(96)` and a **CLIP
embedding** `vector(512)` with an **HNSW** index (`vector_cosine_ops`).

`qa` holds every question (text only — never audio), the answer, language, confidence, "not sure" flag,
safety filter flag, model, evidence frames, timings and the user's ✓ / ≈ / ✗ rating.

**Search by words** (any language):
1. **Literal** — SQL on OCR text, object labels and descriptions.
2. **Meaning** — the query is encoded by CLIP's text encoder and compared to frame vectors (pgvector, HNSW).
3. **Hybrid** — both rankings fused with **Reciprocal Rank Fusion**: score = Σ 1 / (60 + rank).

**Search by photo** — two methods side by side: the **colour histogram** (classic content-based retrieval,
like IBM QBIC) and **CLIP** (semantic). The difference between them is part of the demo.

Frames are deleted after **30 minutes** (rows, files and vectors), except frames used as evidence for an answer.

---

## 6. Answers: honesty and safety

- The answer model gets the **live frame**, the **memory frames** chosen by search, and **measured notes**
  (live object map, door state, colours, distances), and returns JSON: answer, confidence, spoken text.
- **Confidence caps** come from measurements, not from the model: dark picture ≤ 0.4, blurry ≤ 0.5,
  reflection ≤ 0.5, memory only ≤ 0.75. Below **0.45** the answer starts with "I'm not sure".
- A filter in 6 languages removes any claim that something is **"safe"**.
- The first sentence is spoken while the rest is still being generated (streaming).
- Only speech **addressed to Yanwa** (its name, a tap or "help") is answered; other conversations are ignored.
- A **credit meter** counts every cloud call; above the daily limit, Yanwa switches to free local models.

---

## 7. Privacy

- **No audio is ever stored.** Only the text of questions addressed to Yanwa.
- **Faces are pixelated** before a frame is stored and before any cloud call.
- **No recognition of strangers.** A face is remembered only after that person says a consent sentence on
  camera; it is stored as 128 numbers on the laptop and deleted on request ("forget Rami's face").
- Frames are deleted after 30 minutes; **"forget the last 5 minutes"** deletes on demand.
- API keys live in `.env`, which is never committed.

---

## 8. Test results

The dashboard's **Results** tab produces them, and `GET /api/tests/report.md` exports them.

- **Speed** — measured on every real question: speech-to-text, search, model, first spoken sentence,
  total; plus OCR / detection / embedding per frame. Reported as median and 90th percentile.
- **Search quality** — automatic, repeatable test: queries are objects really present in the stored frames,
  asked in English, French and Arabic; three methods (literal, meaning, hybrid); ground truth by **pooling**
  the top 5 of every method (TREC method), judged by an independent vision-language model; reports
  **Precision@5**, **MRR** and pooled **Recall@5**.
- **Answer accuracy** — every answer is rated ✓ / ≈ / ✗ on the Conversations tab; accuracy overall, per
  language, and when confident vs "not sure".

| Measure | Result |
|---|---|
| First spoken sentence (median) | _fill in from the Results tab_ |
| Full answer (median / p90) | _fill in_ |
| Search Precision@5 — literal / meaning / hybrid | _fill in_ |
| Answer accuracy (rated answers) | _fill in_ |

---

## 9. Run it (Windows)

**Prerequisites:** Windows 11, NVIDIA GPU with a recent driver, Python 3.12, Node.js 22, Git,
**Docker Desktop** (running), [Ollama](https://ollama.com).

### 1. Get the code
```powershell
git clone https://github.com/<your-username>/yanwa.git
cd yanwa
```

### 2. One-time setup (~15 minutes, ~3 GB)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
ollama pull qwen3.5:0.8b
ollama pull qwen3-vl:8b
```
Downloads MediaMTX and the face model, creates the Python environment (PyTorch with CUDA and the AI
models) and installs the web packages. It ends by checking that PyTorch sees the GPU.

### 3. Keys
```powershell
copy .env.example .env
notepad .env
```
Fill in the keys you have (Azure Speech, Azure OpenAI, OpenAI, Bedrock — all optional: without them
Yanwa uses the local models). Check them with:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\check-keys.ps1
```
It never prints the keys. **Never commit `.env`.**

### 4. Firewall (once, PowerShell as Administrator)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\firewall.ps1
```

### 5. Start
Put the laptop and the iPhone on the same Wi-Fi or hotspot, then:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start-all.ps1
```
Three windows open (MediaMTX, AI server, web app) and the script prints the addresses:
- **Dashboard (laptop):** `https://localhost:5173/dashboard`
- **Phone (Safari):** `https://<laptop-ip>:5173/phone`

The certificate is self-made for local use: accept the warning once on each device. On the phone, tap,
allow camera, microphone and motion, and the dashboard turns **LIVE**.

### Look inside the database
```powershell
docker exec -it wol-db psql -U wol -d wol
```
```sql
\d frames
SELECT id, to_char(captured_at,'HH24:MI:SS'), keep_reason, enhancements, ocr_text FROM frames ORDER BY id DESC LIMIT 10;
SELECT b.id, round((1 - (a.embedding <=> b.embedding))::numeric, 3) AS similarity
FROM frames a, frames b WHERE a.id = 42 AND b.id <> a.id ORDER BY a.embedding <=> b.embedding LIMIT 5;
```
Or use DBeaver: PostgreSQL, host `127.0.0.1`, port **5433**, database / user / password `wol`.

---

## 10. Voice commands

Say **"Yanwa, …"** or tap the screen, then speak. Double-tap or say **"stop"** to interrupt.

| Say | What happens |
|---|---|
| "What's in front of me?" | Describes the live view |
| "Where did I leave my keys?" | Searches the memory, says where and when |
| "Read this" / "continue" | Reads a whole page, 70 words at a time |
| "How much money is this?" | Each banknote and the total |
| "What colour is this?" | Measured colour of the object in the centre |
| "Are the lights on?" | Measured brightness and lamps |
| "Does my outfit match?" | Colours, stains, mismatches |
| "Take me back to the laptop" | Guidance back to an object or a door you walked through |
| "Save this place as parking" / "take me to parking" | Saved places |
| "Tell me when you see bus 15" | Watch mode (text, objects, consented faces) |
| "Live mode on / off" | Short updates when the scene really changes |
| "Remember my friend's face" | Consent flow; "forget Rami's face" deletes it |
| "Call Mom" | Calls a contact (one tap needed on iOS) |
| "Help!" | Emergency alert to the caretaker |
| "Offline mode on / off" | Local models only |
| "Forget the last 5 minutes" | Deletes frames, questions and memory of that period |
| "Warnings off / on", "jokes off / on" | Obstacle warnings, football jokes |

---

## 11. Project layout

```
yanwa/
├─ scripts/              setup, firewall, start, key check, benchmarks (PowerShell)
├─ server/app/           Python AI server
│  ├─ main.py              REST + WebSocket API
│  ├─ stream_reader.py     live stream (PyAV), never falls behind
│  ├─ frame_selector.py    which frames to keep, enhance, blur, store
│  ├─ imaging.py           image processing (metrics, enhancement, faces)
│  ├─ models.py            OCR, YOLO-World, CLIP on the GPU
│  ├─ enricher.py          OCR + objects + embedding for each kept frame
│  ├─ describer.py         one-line description per frame
│  ├─ search.py            literal + meaning + RRF; photo search (histogram / CLIP)
│  ├─ db.py                PostgreSQL + pgvector
│  ├─ depth.py             distances in metres
│  ├─ segment.py           SegFormer (scene) + MobileSAM (object outlines)
│  ├─ colour.py            colour names from k-means in LAB
│  ├─ door_state.py        open / closed door from depth + segmentation
│  ├─ voice.py             voice detection, wake word, stop
│  ├─ stt_worker.py        Whisper in its own process
│  ├─ azure_stt.py         Lebanese speech-to-text
│  ├─ voicelock.py         optional: answer only the owner's voice
│  ├─ brain.py             answer models, confidence caps, never "safe"
│  ├─ tts.py               voices + cached sentences
│  ├─ assistant.py         the conversation and every voice command
│  ├─ intents.py           commands answered instantly on the laptop
│  ├─ safety.py            obstacle warnings while walking
│  ├─ livemap.py           where each object was last seen
│  ├─ guide.py, route.py   guidance back (homing, doors, GPS)
│  ├─ trail.py, compass.py steps, heading, path
│  ├─ places.py            saved places
│  ├─ watch.py             "tell me when you see…"
│  ├─ liveai.py            live description mode
│  ├─ homecheck.py         lights check
│  ├─ sos.py               emergency and fall alerts
│  ├─ faces.py             consented faces (YuNet + SFace)
│  ├─ contacts.py          calls
│  ├─ banter.py            football jokes
│  ├─ offline.py           offline mode
│  ├─ usage.py             credit meter
│  ├─ evaluate.py          test results (speed, P@5 / MRR, accuracy)
│  └─ config.py            settings from .env
├─ web/src/              phone page + dashboard (React + TypeScript)
├─ docs/                 screenshots, development log
├─ docker-compose.yml    PostgreSQL + pgvector
└─ .env.example          copy to .env (never committed)
```

The full history of how each part was built is in [docs/development-log.md](docs/development-log.md).

---

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| The phone can't open the page | Same Wi-Fi/hotspot? Laptop IP from `ipconfig`? `firewall.ps1` run? |
| "The streaming server isn't running" | The MediaMTX window was closed — run `start-all.ps1` again |
| Dashboard "Database" dot is red | Start Docker Desktop, wait for *running*, then `start-all.ps1`; `docker ps` must list `wol-db` |
| "AI models · cpu" | PyTorch doesn't see the GPU: update the NVIDIA driver and run `setup.ps1` again |
| No sound on the iPhone | Tap the screen once (iOS rule), check the silent switch and volume |
| Answers come from the local model | A cloud key is missing or expired: run `check-keys.ps1` |
| Yanwa never reacts to its name | Tap the screen instead; the AI server window prints every transcript |
| Search finds nothing | Only frames from the last 30 minutes that are already analysed are searchable |
| Logs | Every run is logged in `server\logs\` |

---

## 13. Limitations and future work

- **Glass and mirrors** fool depth (it sees through or into them) and the camera (reflections).
- **Step counting drifts** over long distances; that's why the camera finishes every guidance.
- **Voice lock** is unreliable when many people talk; it's optional.
- **iOS rules:** sound and calls need a tap; no vibration from a web page.
- **Next:** LiDAR or an ultrasonic sensor for glass; barcode + label reading for medicine and food;
  pedestrian-light reading (still never saying "safe to cross"); a native app for haptics.

---

## 14. The name

**Yanwa** = **Y**ou'll **N**ever **W**alk **A**lone.
Nobody who can't see should have to walk alone.
