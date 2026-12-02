# Yanwa — development log (part by part)

> The main README is at the repository root. This file keeps the history of every part, as it was built.

Course project for **Multimedia Database & Image Processing** (Université Antonine, Fall 2026–2027).

A phone camera streams live video to a laptop. The laptop keeps the useful frames, reads text,
spots objects and stores everything in a multimedia database. The user asks a question out loud
and hears a short, honest answer — in English, Lebanese Arabic, French or Spanish.

> This is a helper, not a replacement for a white cane or guide dog. The assistant never says
> something is "safe", and it says "I'm not sure" when the evidence is weak.

---

## Status

| Part | What | State |
|---|---|---|
| **1** | Live streaming: iPhone → laptop → AI server → dashboard | ✅ |
| **2a** | Frame selection, enhancement (dark/blurry/noisy fixes), face blurring, database, auto-delete, Timeline | ✅ |
| **2b** | OCR (reading text), object detection, meaning embeddings, search by text / by photo, frame descriptions | ✅ |
| **3** | **Yanwa**: wake word / tap, speech-to-text, evidence frames, answers (Bedrock → Ollama), "I'm not sure", never "safe", Lebanese voice, sound cues, directional voice | ✅ |
| **3.1** | Real conversation (queue, follow-ups, "stop"), live-first answers, compass turns, **guide-me mode**, instant time/date/light, Lebanese fixes, smooth stream, voice diagnostics | ✅ |
| **3.2** | Lebanese listening with **Azure ar-LB**, talk any time during a conversation, **live object map**, **step counter + walk-back guidance**, flashlight that reports back, catch-up when the stream lags, key checker, log files | ✅ |
| **3.3** | **Safe guidance**: distances in metres (depth model), obstacle stops and detours, shortest walked route, asks you to show it the way; listens while talking ("stop" works), right answer language, Lebanese wording, "found it" | ✅ |
| **3.4** | Guidance by **instructions** ("Turn right, then walk about 4 steps"), quiet while you do them; "stop guiding me" works; slower, more natural voice; reading questions find the sign on the other side of the door; Lebanese example conversations | ✅ |
| **3.5** | Guide-dog style updates while walking, no more "hold the phone up" loop; **voice lock** for noisy places; calling "Yanwa" interrupts it; **Lebanese in Arabizi** on screen + Lebanese voice; optional **Azure OpenAI** model; voice speed in the middle | ✅ |
| **3.7.1** | Fixes from the coffee-shop test: questions **only when addressed** (name/tap/after "stop"); warnings **only while really walking**, never over your questions, instant fixed sentences; **silent stop** + listening; "Yanwa, question" waits its turn; answers after "stop" dropped; robotic-voice bug (first sentence/caretaker audio links refused) fixed; phone sentences in Yanwa's voice; Whisper "ya ya ya…" ignored; general questions answered; Arabizi digits never read as numbers; "remember my face" for yourself; segmentation preview | ✅ this version |
| **3.7** | **Always-on obstacle warnings** while walking; **segmentation** (SegFormer walkable floor/doors/stairs, SAM object outline); **first sentence spoken early**; **double-tap = stop**; **Caretaker tab** (messages read aloud, push-to-talk, contacts); **"Yanwa, call Mom"**; **German + Russian**; **faces of consenting people**; OCR benchmark | ✅ |
| **3.6** | Guidance rebuilt: **landmark by landmark with the camera** (doors you walked through, found by turning slowly until Yanwa says "stop"), **gyro-stabilised compass**, **GPS outdoors**, conservative obstacle warnings (no cane); **Lebanese voice that mixes Arabic/French/English**; both transcripts to the AI; **credit meter + daily limit** | ✅ |
| 4 | Proactive warnings, football easter egg | |
| 5 | Dashboard timeline/search/Q&A log, test results, slides | |

---

## Architecture (Part 1)

```
 iPhone (Safari web app)                     Laptop (Windows, RTX 4080)
 ┌──────────────────────┐   WebRTC (WHIP)   ┌───────────────────────────────┐
 │ camera + microphone  │ ────────────────▶ │ MediaMTX  (streaming server)   │
 │ /phone page          │   UDP 8189        │   ├─ RTSP  :8554 ─▶ AI server  │
 └──────────────────────┘                   │   └─ WebRTC (WHEP) ─▶ dashboard│
            ▲                               │                               │
            │ HTTPS + WebSocket (5173)      │ AI server (Python, FastAPI,    │
            └────────────────────────────── │  PyAV + OpenCV) :8000          │
                                            │ Web app (Vite + React) :5173   │
                                            └───────────────────────────────┘
```

| Component | Technology | Why |
|---|---|---|
| Phone client | Web app in Safari (React + TypeScript) | Real WebRTC with no Mac and no paid Apple account. Expo Go can't load the native WebRTC module. |
| Streaming server | MediaMTX | One small program covers all three protocols in the brief: WebRTC in, RTSP out to the AI, WebRTC/HLS out to the dashboard. |
| AI server | Python, FastAPI, PyAV (FFmpeg) + OpenCV | The computer-vision / AI ecosystem is Python-first; the GPU runs models locally for free. PyAV decodes the stream because OpenCV's VideoCapture freezes the first frame's resolution, which breaks with WebRTC's adaptive bitrate. |
| Signaling | WHIP / WHEP (one HTTP POST each) | Standard WebRTC signaling; no custom signaling server to write. |
| Security | HTTPS on port 5173 | iPhone Safari only gives camera/mic access to secure pages. |

The AI server already measures **frame rate, sharpness (variance of the Laplacian), brightness and
contrast** on the live stream — the first building blocks of frame selection in Part 2.

**Upright frames.** The phone page stays in portrait, so a phone held sideways sends sideways video.
The phone's motion sensor reports which way gravity points; the server rotates every frame by
0/90/180/270° so the scene (and any text, which matters for OCR) is upright.

**Smoothness.** The phone sends 720p at up to 60 fps (~6 Mbps max). The encoder is told to keep
resolution and drop frame rate first on a weak network, because reading signs needs detail more
than smooth motion.

---

## Part 2a — which frames are kept, and what happens to them

```
60 fps stream ─▶ sample 5/s ─▶ sharpest per 1 s burst ─▶ new scene? ─▶ enhance ─▶ blur faces ─▶ store
                                 (Laplacian variance)     dHash +       only what     YuNet CNN      JPEG on disk +
                                                          HSV histogram  it needs     detector       row in PostgreSQL
```

| Step | Method | Course link |
|---|---|---|
| Sharpness | Variance of the Laplacian (edge energy) | Ch. 5 edge detection |
| New scene? | Difference hash (64-bit) + HSV colour histogram, Bhattacharyya distance; skip scenes already kept in the last 2 min; keep one "heartbeat" frame every 15 s | Ch. 3 colour histograms |
| Noisy | Bilateral filter (edge-preserving, unlike a mean filter) | Ch. 4 noise & filtering |
| Dark | CLAHE on the L channel (LAB) + automatic gamma | Ch. 2 colour spaces, Ch. 3 histograms |
| Washed out | Histogram stretching on the 1st–99th percentile | Ch. 3 lab (stretching) |
| Soft | Unsharp mask | Ch. 4 filtering |
| Privacy | Face *detection* (YuNet) → pixelation before saving. No recognition, ever. | Ground rules |
| Storage | Images as files, metadata + 96-number colour histogram (pgvector) in PostgreSQL | Ch. 1 multimedia DB |
| Retention | Frames older than 30 min are deleted (rows + files) every minute | Ground rules |

The dashboard has two tabs: **Live** (stream, AI view, memory filmstrip, decisions) and
**Timeline** (every stored frame with before/after, measurements and a deletion countdown).

---

## Part 2b — understanding each kept frame, and searching the memory

```
kept frame ─▶ OCR (EasyOCR: Arabic, English, French, Spanish) ─▶ objects (YOLO-World) ─▶ meaning vector (multilingual CLIP) ─▶ DB
                 text + boxes                        door, stairs, exit sign…   512 numbers                       pgvector HNSW
```

Each model runs on the GPU in a background worker, so analysis never slows the live stream.

| Piece | Choice | Why (vs. alternatives) |
|---|---|---|
| OCR | **EasyOCR**: Latin model (`latin_g2`: English, French, Spanish with all accents) + Arabic model, both reading the same text boxes; the script that fits wins | Free, local, on the GPU. Asking EasyOCR for Arabic + English together would use only its old Arabic model for everything (English misread, digits written as ٥ ٨). Tesseract is weaker on Arabic photos; cloud OCR costs money and sends images out. Search ignores accents (PostgreSQL `unaccent`): "acces" finds "Accès". |
| Objects | **YOLO-World v2 (s)** | *Open-vocabulary*: we choose the words (door, stairs, exit sign, banknote, football scarf…) instead of being stuck with COCO's 80 classes. Real-time on the laptop GPU. |
| Meaning | **Multilingual CLIP** (`xlm-roberta-base-ViT-B-32`) | Puts images **and text in 100+ languages** in the same 512-number space, so "مخرج", "sortie", "salida" and "exit" all find the same frame. |
| Vector index | **pgvector HNSW** (cosine) | Same database as the metadata: one query, one backup, no extra service (vs. FAISS / Pinecone). |
| Text search | Literal match on OCR text + object labels, **fused** with meaning search using **Reciprocal Rank Fusion** (k = 60) | Exact words are precise; meaning catches synonyms and other languages. RRF needs no score tuning. |
| Photo search | **Colour histogram** (96-bin HSV, L2) **vs. CLIP embedding**, shown side by side with timings | The classic CBIR method from Ch. 3 (QBIC-style) against the modern one: histograms find the same *colours*, embeddings find the same *things*. |

The dashboard gets a **Search** tab, frame details show the text read, the objects with
confidence and their boxes drawn on the image, plus **Find similar frames**.

> First start after installing downloads the model weights (~1 GB) — the **AI models** pill turns green when they're loaded.

### Part 2b.2 — a one-sentence description of every kept frame

A small vision-language model writes what each kept frame shows, plus free-form object names (not limited
to the detector's word list), e.g. *"A Christmas tree stands in the background, flanked by two armchairs and
a round table"* → `christmas tree, armchairs, round table`. Descriptions appear on the Live filmstrip, the
Timeline, search results and frame details, and text search matches them.

**Model: Qwen3.5-0.8B, run by Ollama** (Florence-2-base as automatic fallback). Measured on the HP Omen,
20 frames:

| | Qwen3.5-0.8B via transformers | Florence-2-base | **Qwen3.5-0.8B via Ollama** (chosen) |
|---|---|---|---|
| Mean time per frame | 2,545 ms | 493 ms (detailed, 3 beams) → **160 ms** (short, greedy) | **305 ms** (454 ms live, sharing the GPU; 0 frames skipped) |
| GPU memory | 1.69 GB | 0.61 GB | 0.53 GB (100% on GPU) |
| Quality (20 frames, Nov 22) | Accurate, says when a frame is blurry | Invents things, some dangerous: "a fire is burning", "smoke coming out", a "fire hydrant" that was a planter | Accurate, says when a frame is dim or blurry, reads text ("CORE") |

Why Ollama: Qwen3.5 uses a new layer type (Gated DeltaNet). Its fast GPU kernels (`flash-linear-attention`,
`causal-conv1d`) don't install on Windows, so the Python library falls back to slow reference code — that
is the 2.5 s. Ollama's engine ships its own optimised kernels for the same model, and Ollama also forces
the answer into a JSON shape, so it always parses. Florence-2 now uses its short caption with greedy
decoding (faster, invents less) and only runs when Ollama isn't available.

It runs in its own worker, **newest frame first**: if frames arrive faster than it can describe them, it
describes what's in front of you now and fills in skipped frames when idle. Choose in `.env`:
`WOL_DESCRIBER=ollama` · `florence` · `off`. **Ollama must be running** (taskbar tray icon); the model
(`qwen3.5:0.8b`, ~1 GB) downloads automatically the first time.

**Compare the models on your own frames** (close window *2 - AI server* first):
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\benchmark-describers.ps1        # Ollama-Qwen vs Florence
powershell -ExecutionPolicy Bypass -File .\scripts\benchmark-describers.ps1 all    # + Qwen through Python
```
Results are saved side by side in `data\benchmarks\describers-<date>.csv` (open in Excel, mark which
description is right → test results).

## Part 3 — Yanwa, the voice

**Yanwa** = **Y**ou'll **N**ever **W**alk **A**lone: a camera that sees for you means you never walk alone.
Say *"Yanwa, what's in front of me?"* (or *"Yanwa"*, wait for the chime, then ask), or tap anywhere on
the phone screen. Works in English, Lebanese Arabic, French and Spanish, and answers in the language you used.

```
phone mic ─(Opus, same WebRTC stream)─▶ 16 kHz audio ─▶ Silero VAD (is someone speaking?)
   ─▶ one utterance ─▶ Whisper large-v3-turbo (language: en/ar/fr/es only) ─▶ starts with "Yanwa"? / tapped?
   ─▶ evidence: LIVE frame (faces pixelated) + up to 3 memories from the search engine (+ text, objects, descriptions)
   ─▶ Pixtral Large (Bedrock EU) → Nova 2 Lite → Qwen3-VL 8B (Ollama, offline)   ← first that answers
   ─▶ JSON {answer, confidence, used images, focus_x} ─▶ honesty rules ─▶ Azure neural voice (ar-LB, en, fr, es)
   ─▶ phone plays it, panned left/right toward the thing (headphones) ─▶ "done" ─▶ listening again
```

| Piece | Choice | Why (vs. alternatives) |
|---|---|---|
| Audio path | Phone mic inside the **same WebRTC stream** (Opus) → PyAV → 16 kHz mono | No second connection or app; echo cancellation on the phone. |
| Speech detection | **Silero VAD** (ONNX, CPU, ~0.1 ms per 32 ms chunk) | Whisper only runs when someone speaks; tiny, accurate, no GPU. Energy thresholds fail in noisy rooms. |
| Speech-to-text | **Whisper large-v3-turbo** (transformers, GPU, fp16) | Multilingual incl. Arabic dialects, free, local. Language detection restricted to our 4 languages (Lebanese is never taken for Persian/Urdu). "Yanwa" given as a spelling hint. |
| Wake word | **Name found in the transcript** (first words, fuzzy for Latin spellings, exact Arabic spellings) + **tap anywhere** | No per-word training (Porcupine/openWakeWord need a model per name and language). Arabic exact-only because "يا نور" is one letter away. |
| Evidence | Live frame + memories from the **Part 2b search** (text read, objects, descriptions, CLIP meaning) | "Answer only from what the camera saw": the model gets the frames, not just the question. |
| Answer model | **Pixtral Large** → **Nova 2 Lite** → **Qwen3-VL 8B** | Pixtral was the only one answering in real Lebanese dialect *and* reading the arrow in our test. The chain keeps the demo alive offline. |
| "I'm not sure" | Model rates how well the images support its answer; **< 0.45 → starts with "I'm not sure"**; capped when there's no image | Brief requirement; threshold to tune on the test set. |
| Never "safe" | Prompt rule **+ a filter** that removes any clause claiming safety (all 4 languages) and adds "I can't promise it's safe, please check" | A prompt alone is not a guarantee; the filter is. |
| Voice | **Azure AI Speech** neural voices: `ar-LB-LaylaNeural`, `en-US-JennyNeural`, `fr-FR-DeniseNeural`, `es-ES-ElviraNeural` | Only free option with a real Lebanese accent. Fallback: the phone's own voice. |
| Sound cues | Rising chime = listening, soft tick = thinking, falling = error (Web Audio, no files) | Faster than words for a blind user. |
| Directional voice | The model gives the thing's position in the live image → **stereo pan** of the answer (−1 left … +1 right) | With headphones, "the door" comes from where the door is. |
| Busy GPU | While Yanwa answers, the describer **pauses**; the microphone is ignored while it speaks | Fast answers; Yanwa never hears itself. |

**Privacy:** audio is never stored. Speech that doesn't start with "Yanwa" is transcribed only to look for
the name and then discarded (counted as "not for Yanwa", never shown). Faces are pixelated in the live frame
*before* it is sent to Bedrock. The live frame and answer audio are deleted after 30 minutes; question/answer
text after `QA_RETENTION_MINUTES` (24 h).

**Dashboard → "Yanwa · Q&A" tab:** assistant state, speech meter, typed questions (same pipeline without
speech-to-text), and every Q&A with language, confidence, "not sure" / "safety rule" badges, the live frame and
memory frames shown to the model, and timings (speech→text, find frames, AI answer, voice, total).

**Keys (in `.env`, never in chat):** `BEDROCK_API_KEY` (long-term keys expire after 30 days — make a new one if
answers fall back to Ollama), `AZURE_SPEECH_KEY` + `AZURE_SPEECH_REGION=uaenorth`.

### Part 3.1 — conversation, live accuracy, guide-me

What testing showed, and what changed:

| Problem seen in testing | Cause | Fix |
|---|---|---|
| Stream got choppy once Yanwa was added | Whisper's token-by-token loop is Python code; it held Python's global lock (GIL) and paused the video thread | **Whisper runs in its own process** (`stt_worker.py`), audio goes in and text comes out through queues |
| Yanwa didn't talk (text only) | Azure errors were only logged; iOS mutes Web Audio after the mic starts | Azure is **tested at start-up** and its exact error shows on the dashboard (wrong key/region…); the phone re-unlocks audio after the camera starts and falls back: Web Audio → `<audio>` → the phone's own voice |
| One question at a time; deaf while thinking | A lock + mic ignored while busy | **Queue**: keeps listening while thinking, answers in order; mic ignored *only* while Yanwa's voice plays; **7 s follow-up window** without the name; **"stop" / "اسكت" / "arrête" / "para"** silences it |
| "3 fingers" when 4 were up; "it was on your left 12 s ago" | Two "most recent" frames (seconds old) were sent as extra memories | **Live view always wins**; memories < 6 s old are dropped; at most 2 memories |
| "Turn around and go slightly left" was wrong | The model guessed turns from pictures | Phone **compass** (heading) saved with every frame → the turn is **computed**: "about 90° to your right" |
| Where is it *now*? | Memories are old by definition | **Guide-me mode**: a 2nd YOLO-World with one word ("laptop") checks ~6×/s, a **beeping beacon** panned to its side (higher pitch when centred) + cues "a bit to your left", "straight ahead", "you're close"; out of view → compass "turn right / turn around"; stops after 60 s or on "stop" |
| "adde el se3a hl2" → a clock it imagined, in formal Arabic | The camera can't know the time; prompt too weak on dialect | **Time, date, light answered on the laptop** in 0 ms (Lebanese: "الساعة هلّق تلاتة وربع"); Lebanese examples in the prompt; "not formal Arabic" |
| "fik tehke ma3e lebnene?" heard as "Víktá haki na de beneden" | Whisper picked English, then wrote Lebanese sounds as English | When two languages are close, **both are transcribed** and the more confident one wins (avg log-probability); Lebanese (`WOL_PREFERRED_LANG`) always tried; too unsure → "Sorry, can you say it again?" |
| Chime, then the question was lost | The chime itself was heard as speech; the 8 s window closed mid-sentence | 0.35 s after the chime is ignored; the window stays open while you're talking; noise only → keeps listening |
| "TV straight ahead, reflected in the glass" at 80 % | No rule about mirrors; self-rated confidence | Prompt rule: reflections are usually *behind* you; **confidence caps** measured by the laptop: dark ≤ 40 %, blurry ≤ 50 %, reflection ≤ 50 %, memory-only ≤ 75 %, never above 95 % |
| Dark rooms | — | **Flashlight**: "turn on the light" / "ضوّي" / button on the phone (iOS 17+ Safari, detected automatically); dark live view → Yanwa says so and suggests the light |

### Part 3.2 — Lebanese listening, a real back-and-forth, and walking you back

| What testing showed | Fix |
|---|---|
| Doesn't understand Lebanese | Whisper is weak on the dialect. Speech meant for Yanwa that may be Arabic now also goes to **Azure speech-to-text, locale ar-LB** (Arabic, Lebanon), on the same free Azure resource as the voice, in parallel with Whisper; the more confident one wins. Other people's speech never leaves the laptop. |
| Robotic voice | That is the phone's own fallback voice: the Azure voice is failing. Run **`scripts\check-keys.ps1`**: it tests the voice, Lebanese listening (it speaks a Lebanese sentence and listens to it again) and Bedrock, and prints OK/FAIL with the reason, never the keys. |
| A 2nd question while thinking was ignored | During a conversation (while thinking, and 20 s after Yanwa speaks) **everything you say is for Yanwa**: no name needed. A 2nd question gets a short "got it" tick, the phone shows "1 more after this", and it is answered right after. |
| Chime, then nothing | Saying the name reset the speech detector from another thread, cutting off the question that had just started. Removed. Every decision is now printed in window 2 (`[voice] heard (ar, azure ar-LB, 640 ms) -> question: …`) and saved in `server\logs\`. |
| Flashlight didn't turn on | iOS doesn't always *advertise* the torch, so we only tried when it did. Now the phone always tries, reports what happened, and Yanwa says the real result. Window 2 prints `[phone] flashlight on: OK/FAILED (…)`. |
| Stream delay | If the server falls behind the phone for a moment, frames queued up and everything got older. It now measures the delay (**AI delay** on the Live tab) and skips frames until it has caught up; speech recognition is limited to 2 CPU cores. |
| "Laptop last seen 10 minutes ago" (it was 1 minute ago) | Stored frames skip views already stored in the last 2 min, so they are a poor tracker. New **live object map**: the detector runs ~3×/s on the newest frame and remembers, per object, when and where it was last seen, which way the phone faced, and where you stood. |
| "Turn around and go back where you were" | **Walk-back guidance.** The phone counts steps (accelerometer) and the compass gives each step's direction, so the laptop knows the path you walked (pedestrian dead reckoning). "Take me back to the laptop" then **retraces that path backwards**: "turn around", "walk ahead, about 4 steps", "turn left", "stop", "the laptop should be in front of you now", then beeps and "straight ahead / you're very close" once the camera sees it. "Where is the plant?" answers instantly from the map with a real direction. |
| Why not GPS? | Indoors GPS is off by 5-50 m, more than a whole flat. Steps + compass are accurate to about a metre over a few metres, and the camera confirms at the end. GPS will be used outdoors in Part 4 ("save this place"). |

### Part 3.3 — safe guidance and a better listener

| What testing showed | Fix |
|---|---|
| Asked in English, answered in Arabic | The Lebanese recogniser always "heard" something and could override clear English. Now Whisper's result is kept when it is clearly English/French/Spanish and sure of its words. |
| Stopped reacting to "Yanwa" | A Lebanese bias made Whisper write the name in Arabic letters. Bias removed; the name is now recognised in many Arabic spellings (يانوا، ينوا، يا نوا، ياناوا) but not "يا نور". |
| "Stop" ignored while it talks; a question asked while it talks is lost | The microphone now **stays on while Yanwa speaks**. Its own voice is recognised (Yanwa knows what it is saying: if most heard words match, it's an echo) and ignored. "Stop" works mid-sentence; other questions are queued with a "got it" tick. |
| Formal Arabic voice | The voice was Lebanese, the *words* were formal. Before speaking, formal words are swapped for Lebanese ones (يوجد→في، أمامك→قدّامك، الآن→هلّق، لست متأكداً→مش متأكد…) and the model gets explicit Lebanese rules. |
| Found the wallet, guidance went on | Say **"found it" / "لقيتو" / "trouvé" / "lo encontré"** to end it; it also ends by itself when the object is within ~60 cm (measured, see below). |
| Replayed every step back | The route back now **cuts out loops and doubling back** (jumps to the oldest point of your track that is within 0.8 m), but never cuts corners, so it only uses places you walked. When the free-space map shows the straight way to the object is open, it goes straight. |
| Told to walk straight into a table | **Depth Anything V2 Small (metric, indoor)** estimates the distance of every pixel in metres from the camera alone. With the phone's height and tilt, the floor is told apart from obstacles. Obstacle < 0.9 m straight ahead: **"Stop. A table in front of you, about 80 centimetres."** A 360° free-space map (Vector Field Histogram, built as you look around) picks the free direction closest to the goal, wide enough for a person (0.7 m corridor): **"A table in the way. Turn left to go around it."** Steps are never counted past the free space minus 50 cm. |
| Should ask to see around | When the way it needs hasn't been looked at: **"Point the phone slowly to your left so I can check the way."** Phone pointing at the floor/ceiling: **"Hold the phone up, pointing straight ahead."** Everything blocked: **"Slowly point the phone left and right so I can find a way."** It never guesses a direction it hasn't seen. |

The depth model (~100 MB) downloads automatically the first time the server starts.

### Part 3.4 — guidance that talks like a person

| What testing showed | Fix |
|---|---|
| "Stop guiding me" didn't stop | Only a lone "stop" counted, and "stop guiding **me**" contains "guide me", so it was read as a new guidance request. Now any short sentence that starts with a stop word or asks to stop guiding/talking (4 languages) stops everything, typed or spoken, and Yanwa confirms: "OK, I stopped guiding." |
| Too much talking, no "go straight" | Guidance is now **one complete instruction at a time**: "Turn right, then walk about 4 steps", "Walk straight ahead, about 3 steps". Then it is quiet. It speaks again only when you **finished** it (turned within 20° and walked the steps), when you **haven't moved for 8 s** (it repeats it), or when something important changes: an obstacle ("Stop. A table in front of you…"), the object comes into view, or you drift off course. Pings only play at the end, when the object is in view. |
| Fast, robotic voice | Speech rate −10 % (`WOL_VOICE_RATE`), short pauses after commas and sentences, and Jenny's conversational "chat" style in English. |
| "What's written on the door?" answered from the inside of the door | Reading questions now also fetch the newest frames that show a door **and** read some text, even if seen from the other side, and the model is told: if the live view shows no text, use the memory's text and say where/when ("on the outside of the door, 2 minutes ago"). |
| Lebanese still formal | Before each Arabic question the model now sees four example conversations answered in real Lebanese (a model copies the style of examples far better than it follows a rule), and the formal→Lebanese word list doubled. |

### Part 3.5 — guide dog, voice lock, Arabizi

| What testing showed | Fix |
|---|---|
| Kept saying "Hold the phone up" and only "turn left/right" | That loop happened whenever the distance model gave no data (it then couldn't tell if the way was free). Now: "hold the phone up" only after the phone has really pointed at the floor/ceiling for 1.5 s; if the distance model isn't working, Yanwa says once *"I can't measure distances right now, walk slowly and feel ahead"* and still guides with direction + short legs (max 3 steps). The Yanwa tab shows the depth status. |
| Should guide continuously, like a guide dog | While you walk an instruction, Yanwa now also: nudges you back if you drift ("A bit to your left"), warns as soon as something appears on the way and re-routes ("A chair ahead, about one metre. … Turn slightly right, then walk about 3 steps to go around it"), and counts down at the end ("Two more steps"). Still quiet otherwise. |
| Can't hear me in a coffee shop | **Voice lock**: say *"learn my voice"* (or *"تعلّم صوتي"*), then read the 6 sentences shown on the phone. A speaker-verification model (WavLM-Base-Plus-SV) turns each sentence into a voiceprint (512 numbers); afterwards, sentences that don't match your voice are ignored ("someone else" in the log). Only your own, opt-in voiceprint is stored (numbers, no audio, `data/voiceprint.npz`); *"forget my voice"* deletes it. After a **tap** on the phone, the next sentence is always accepted. Very short commands ("stop", "Yanwa") can't be verified and are always accepted. The phone already uses iOS noise suppression and echo cancellation. |
| Should stop talking when I call it | Saying **"Yanwa"** while it talks stops the voice immediately and it listens (guidance and waiting questions continue). |
| Lebanese should be written like WhatsApp ("kifak, chou baddak na3mil ba3den?") and sound Lebanese | Every Arabic reply now has two forms: **on screen in Arabizi** (Latin letters + numbers), **spoken** from Lebanese Arabic in Arabic letters (the Lebanese voice can't read Latin letters). The answer model writes both (shown four example conversations first); Yanwa's own fixed phrases are converted with a dictionary. Your question is shown in Arabizi too. |
| Would OpenAI or Claude be better for Lebanese? | Claude isn't available on your AWS free plan (Bedrock refused it). **Azure OpenAI** can be paid from the Azure for Students credit *if your subscription has quota* (student subscriptions sometimes don't). Optional: deploy a small model (e.g. `gpt-4.1-mini`) in your `alex-mmdb-speech-openai` resource, fill the three `AZURE_OPENAI_*` lines in `.env`, run `check-keys.ps1` (it asks the model for a Lebanese Arabizi sentence). If it works, it becomes Yanwa's first model; Pixtral / Nova / offline remain as backups. |
| Voice too slow | Speed −3 % (between the first +6 % and last −10 %); change with `WOL_VOICE_RATE` in `.env`. |

First start after this update downloads two more models (~400 MB, the voice-lock model).

**3.5.2 fixes (from the Nov 24 log):** the distance model never ran (a reversed image array can't become a tensor →
`np.ascontiguousarray`); "mat1 and mat2… Float and Half" in the enricher (two models loading at once left PyTorch's
global default number type at float16 → models now load one at a time and the default is reset to float32);
OpenAI start-up check refused (JSON mode requires the word "json" in the messages; errors are now printed in full);
"Yanwa" said alone was answered "say it again" (the name check now comes first); a single false detection made
"the laptop is in front of you" in another room (an object now counts only if seen in ≥ 3 of the last 5 checks,
for the live map and the guide's detector); Yanwa talking over itself (guidance pauses while Yanwa answers, the phone
plays one voice at a time and drops guidance cues older than 4 s); Arabic words left on screen (letter-by-letter
Arabizi fallback). Window 2 now prints `[guide] start …` with the full plan, `[guide] says: …` with position,
heading and depth status, and `[trail] N steps` every 10 steps.

### Part 3.6 — guidance that doesn't drift, a real Lebanese voice, a credit meter

**What the Nov 24 log showed.** The laptop's position computed from steps × compass was off by ~15 m after
70 steps (the compass jumped 218° → 92° → 189° as the phone was turned and near metal desks); 15 "Stop" warnings,
some at "−40 centimetres" (phone tilted 60–85° down: the bottom rows looked *behind* the vertical); one guidance run
gave ~25 instructions for 4 steps ("Turn around" × 10). Conclusion: **a direction may only be given when the
camera can see where you're going.**

**New guidance (`guide.py`, `route.py`).**

| Step | What Yanwa does | Why |
|---|---|---|
| Route | While you walk normally, Yanwa records each **door you walk through** (the detector sees a door ahead, you get within 1.4 m, you keep walking). Nothing to record in advance. Going back = those doors, **newest first**, then the object. A door crossed twice (out and back) cancels out. | Landmarks don't drift; steps × compass does. |
| Find (like Find My) | *"Turn slowly to your left, on the spot. I'll say stop when I see the door."* — soft ticks while you turn, then *"Stop. I see the door, about 3 metres. Walk slowly, about 3 steps."* The step track only decides **which way** to start turning. | The camera, not the map, decides the direction. |
| Walk | At most **4 steps** per instruction (no cane), counted from the landmark's distance **and** the free space in your walking corridor. Pings panned toward the landmark, faster as you get closer. Drift → *"A little left."* Lost → *"Stop. I lost sight of the door. Turn slowly to your right…"* | Short, checked legs. |
| Arrive | Door: *"You're at the door. If it's closed, open it. Then go through slowly, about two steps."* → next leg. Object: *"It's right in front of you, within reach."* | |
| Safety | Only while you move: an obstacle **in a person-wide corridor**, seen in **2 of the last 3** depth pictures, closer than 1 m → *"Stop. A chair ahead, about 80 centimetres."* then *"Turn slowly to your right. I'll say stop when the way is clear."* Phone pointing at the floor while walking → *"Stop. Hold the phone up…"*. **Stairs** ahead are always announced. If distances can't be measured → *"Stop and wait."* Unreliable names (it called a chair "escalator") are said as "something". | Fewer, truer warnings; never walk blind. |
| Outdoors | Sightings and doors store the phone's **GPS**. If the object is > 12 m away by GPS: *"Turn slowly to your left. I'll say stop when you face the right way"* → *"The bench is that way, about 33 metres. Walk slowly, about 5 steps"*, repeated, then the camera for the last metres. | GPS is ±5 m outside, useless indoors. |
| Compass | The phone now fuses the **gyroscope** with the compass (complementary filter: turns from the gyro, slowly pulled to the compass over ~8 s). Magnetic jumps from desks/laptops are mostly ignored. | Gyro is precise for seconds, compass doesn't drift over minutes. |

Hold the phone at **chest height, pointing ahead, in portrait**. Honest limit: a phone camera can't promise 100 %
safety (glass doors, low obstacles under the view, moving people); Yanwa never says "safe" and asks for help when it
can't find the way (*"I can't find the door from here. Please ask someone nearby to help you."*).

**Why not Apple Find My / AirTag precision?** Precision Finding uses the iPhone's Ultra-Wideband chip with an AirTag;
Safari web apps can't access UWB, Bluetooth or ARKit. We copied its *interaction* instead (turn until it points
ahead → walk → warmer pings).

**Lebanese voice that talks like Lebanese people.** Azure's Layla reads one formal register. Optional:
**gpt-4o-mini-tts** (OpenAI voice model in Azure), which can be *instructed*: Beirut accent, French/English words said
naturally inside Arabic sentences (*"Hi! أنا منيحة merci، وإنت؟"*). The answer model now writes the spoken form that
way (Arabic letters for Arabic, Latin letters for the French/English words); the screen still shows WhatsApp Arabizi.
Setup (3.6.1): Azure for Students can't create resources in East US 2 — the only Azure region with this model — so it
is used **directly from OpenAI**: create a key at platform.openai.com (prepaid credit, $5 minimum), put it in
`OPENAI_API_KEY` in `.env`, run `check-keys.ps1` → it saves `data/lebanese-voice-test.mp3` to listen to. Yanwa asks
for the `gpt-4o-mini-tts-2025-03-20` version first (developers report the newer version ignores style instructions)
and falls back to `gpt-4o-mini-tts`. (An Azure deployment via `AZURE_OPENAI_TTS_*` still works for subscriptions
allowed in East US 2.) Cost ≈ $0.015 per spoken minute. If Azure refuses the accent
instructions (some API versions do), it still speaks and the dashboard says so. Layla stays the free backup.
Note: OpenAI has announced this model's retirement for January 2027 — after the presentation.

**Listening to Lebanese.** When Lebanese is the main language, Azure ar-LB now listens to **every** sentence meant
for Yanwa. If Whisper is sure it heard English (*"Hey, the show"*) but Azure heard sensible Lebanese
(*"شو في؟"*), **both** go to the AI, which answers the one that makes sense (fixed commands like the time are matched
in both). "Yanwa, take me back to the laptop" is no longer rejected as unclear (the rare word "Yanwa" lowered the
score of the whole sentence).

**Faster answers.** Pictures go to the AI at "low" detail (512 px) unless the question is about reading text; one
example conversation fewer. Expect ~3–5 s instead of 5–8 s.

**Credit meter (`usage.py`).** Every cloud call adds its real token counts (from the API reply) or characters /
seconds × list price to `data/usage.json`. The Yanwa tab shows *"credit: $0.042 today / $1.00 limit"*, the total, and
how much of the free monthly Azure Speech allowance is used. Over the daily limit (`WOL_DAILY_BUDGET_USD`), Yanwa
switches to the **free** models (offline Ollama, Layla) until midnight — nothing breaks. Rough costs: one question with
pictures ≈ $0.001 (gpt-4.1-mini, ~2,500 tokens in / 150 out) → **$1 ≈ 700–1,000 questions**. These are estimates; the
official numbers:
- **Azure** (OpenAI models): [microsoftazuresponsorships.com](https://www.microsoftazuresponsorships.com) → *Check
  your balance*; *Usage* → your Azure for Students subscription shows cost per service. Speech (F0) is free: 0.5 M
  characters of voice + 5 hours of listening per month.
- **AWS** (Pixtral/Nova backups): Console Home → *Cost and Usage* widget, or *Billing and Cost Management → Credits*.
  AWS emails at 50 %, 25 % and 10 % of the free credits left.
- **Before the demo:** set `WOL_DAILY_BUDGET_USD=3` for that day, check both balances the day before.

**3.6.2 fixes (from the Nov 24, 23:46 log).** The step counter counted only 30 steps in 15 minutes of slow, careful
walking, which broke three things: no door was ever recorded (it needed steps), "walk 4 steps" never finished, and the
laptop room was "forgotten". Now: the step counter adapts to soft steps; a door crossing is recognised from the camera
alone (door ahead getting closer, then gone while you keep facing the same way); a walk instruction also finishes when
the camera sees the object got closer; "within reach" is 1.1 m (a laptop on a desk is never 0.6 m from a chest-held
phone) or close while looking down at it, and Yanwa no longer says "hold the phone up" while it can see the object.
If a full turn doesn't show the object and no door was recorded, Yanwa says it's probably in another room and finds a
door first. While scanning it says "Keep turning slowly…" every ~8 s instead of going quiet. *"What's next?"* /
*"شو بعمل هلّق؟"* during guidance repeats the current instruction instantly. Lebanese guide requests like *"قولي كيف
ارجع على اللابتوب"* start the guide (the AI had answered "turn 65 degrees and walk 6 metres" — it may no longer give
directions itself). "Yanwa" mis-written by the Lebanese recognizer ("Yeah no", "Hey I know") is removed; Lebanese
transcripts with no Arabic letters (background English) are ignored; Whisper's "Sous-titrage Société Radio-Canada"
hallucination is filtered.

### Part 3.7 — safety always on, segmentation, caretaker, calls, German/Russian, consented faces

**Always-on obstacle warnings (`safety.py`).** In the coffee shop Yanwa didn't warn while you walked to the counter:
warnings only existed during guidance. Now, after every depth + segmentation picture (~3/s): an obstacle in your
walking corridor, seen in 2 of the last 3 pictures, **and you're moving toward it** (a step was felt, or it got
steadily ≥ 25 cm closer in ~1.5 s — works even when soft steps aren't counted; standing at a table never triggers)
→ *"Careful, a chair ahead, about 1 metre"* (≤ 1.3 m) → *"Stop! A chair right in front of you"* (≤ 0.8 m). Once per
obstacle. Stairs ahead within 3 m are always announced. *"Yanwa, warnings off / on"* for crowded places.

**Segmentation (`segment.py`).**
- *Semantic* segmentation, **SegFormer-B0 on ADE20K** (150 classes, ~10–20 ms on the GPU): every pixel is floor,
  wall, door, stairs, chair, person… Floor/rug/sidewalk pixels are never obstacles (even when the phone's tilt is
  wrong), anything else low and close is — including a **bag on the floor**, which the old height rule ignored.
  Obstacles get real names ("a wall", "a counter", "glass"); doors and stairs are found pixel by pixel (door
  crossings for "take me back", stairs warnings).
- *Instance* segmentation, **MobileSAM** prompted with the detector's box: the exact outline of the object you're
  guided to; its distance is the median depth **on its own pixels**, not on a box that includes the desk behind it.
- Off switches: `WOL_SEGMENTATION=0`, `WOL_SAM=0` (then 3.6 behaviour). Models download on first use (~15 MB + ~40 MB).

**Faster answers.** The answer model now **streams**; JSON is ordered confidence → spoken text → rest, and as soon
as the first sentence is complete (and confidence ≥ 0.6, and no "safe" claim) it is voiced and sent to the phone
while the model writes the rest. The final answer then voices only the remainder. Answers are asked to be 1–2
sentences, most useful first.

**Stop.** **Double-tap anywhere on the phone = stop** (silence, stop guiding, drop waiting questions) — works when
"stop" isn't heard in a noisy place. "Stopp", "хватит" etc. added.

**Caretaker tab (dashboard).** *Send a message*: read out on the phone in the language it was written in (Lebanese
typed in Arabizi is rewritten in Arabic letters first so it sounds Lebanese). *Hold to talk*: the laptop microphone is
published to MediaMTX (path `caretaker`) and played on the phone; while held, Yanwa ignores what the phone hears.
*Listen to the phone*: un-mutes the live stream. *Contacts* and *Faces* lists.

**"Yanwa, call Mom" (`contacts.py`).** Safari can't read the iPhone's contacts or dial by itself (iOS always asks).
Contacts (name, number, other names like "Mama, ماما") are kept on the laptop; Yanwa says *"Calling Mom. Tap the
screen to call"* and the whole phone screen becomes the call button (`tel:` link → iOS "Call" → tap).

**German + Russian (`i18n_de_ru.py`).** Whisper accepts de/ru only when ≥ 60 % sure (so Lebanese isn't heard as
Russian); Azure voices de-DE-Katja / ru-RU-Svetlana; every fixed sentence (guidance, warnings, time, stop…)
translated.

**Faces of people who consented (`faces.py`).** The rule stays "no face recognition **without consent**". The blind
user says *"Yanwa, remember my friend's face"*; within 40 s the **friend** must say on camera *"I agree that Yanwa
remembers my face, my name is Rami"* while exactly one face is close to the camera. If the voice lock recognises the
owner's voice, it's refused (nobody consents for someone else). Stored: SFace embeddings (128 numbers per sample),
name, the consent sentence and time — never a photo; laptop only; frames are still pixelated before storage and the
cloud. *"Who is with me?"* → *"Rami is slightly to your left, about 2 metres"*; *"take me to Rami"* → guided to the
person box matching Rami's face; *"forget Rami's face"* or the dashboard ✕ deletes it.

**OCR comparison.** `scripts\benchmark-ocr.ps1` runs EasyOCR (ours), PaddleOCR and Tesseract (if installed) on your
stored frames → `data/ocr_benchmark.csv` + a summary (ms per image, characters found) for the test results.
Tesseract = documents; EasyOCR/PaddleOCR = scene text (signs, labels).

**3.7.1 — what the Nov 25 coffee-shop log showed, and the fixes.**
- *Everything near the phone became a question* (other tables, "ya, ya, ya…" ×80 hallucinated by Whisper on noise): the
  20-second conversation window is now **off** (`WOL_CONVERSATION_SECONDS=0`). A question must start with "Yanwa",
  or follow a tap, "Yanwa" alone, or "stop". Whisper repetition loops are dropped as noise.
- *Warnings while sitting, talking over every question*: the adaptive step counter counted phone handling as steps.
  Now "walking" = a step **rhythm** (2+ steps 0.25–1.5 s apart), step threshold back up to 0.75 m/s²; no new
  warning until you take a new step; no "careful" while you talk to Yanwa or it answers; café benches ("bed" in
  ADE20K) are called a sofa. Sentences no longer contain the distance, so each is voiced once and then plays
  instantly (the distance made every warning a new voice file, ~1.5 s late).
- *Robot voice / normal voice switching*: the first-sentence audio (`p…`) and caretaker audio (`c…`) links were
  refused by the server (it only accepted digits), so the phone used its built-in robotic voice. Fixed. The phone's
  own sentences ("Camera on…") now come from the server in Yanwa's voice and language.
- *Stop*: silent — no "OK, I stopped" — a short chime, and Yanwa listens without needing the name. An answer still
  being written when you said stop is thrown away. "Yanwa, <new question>" while Yanwa talks waits its turn;
  "Yanwa" alone or "stop" cuts it.
- *"I can't see a translation in the images"*: general questions (translations, knowledge, chat) are answered
  normally (`"general": true` skips the image-confidence caps). Only the live picture is sent unless the question is
  about the past or reading — fewer images, faster answers.
- *Arabizi read as numbers* ("7a2i2an" → "seven two"): the voice text is checked for Arabizi words with digits and
  rewritten in Arabic letters; the voice is also told that digits inside words are letters.
- *"gpt-4o-mini-tts failed … timed out" at start-up*: when api.openai.com is slow, every sentence used to wait up to
  12 s before falling back to Layla. Now after one timeout Yanwa uses Layla straight away for 60 s (3 min after
  repeated failures), then tries the Lebanese voice again; Layla stand-ins are not kept in the cache, so the real
  voice comes back; warnings are prepared 30 s after start-up instead of during it.
- *3.7.3 — after a phone call the camera and Yanwa stopped*: iOS stops the camera, microphone and connection
  while the Phone app is in front. When Safari comes back, the phone page now restarts by itself; if iOS
  refuses without a tap, the whole screen says "Tap anywhere to resume". The dashboard no longer shows
  "talking" forever after the phone leaves. "Stop" / "Yanwa, stop" during guidance was thrown away as Yanwa's
  own echo (the cues contain the word "stop"): a short stop command now always counts.
- *Faces*: "Yanwa, I consent for my face to be saved, my name is Alex" now saves the speaker's own face directly;
  "remember my face" / "remember my friend's face" open the 40-second consent window.
- *"The objects still have boxes"*: the Timeline shows the object detector (boxes). Segmentation is a different model,
  used live for safety: **Live tab → Show segmentation** shows it (floor green, doors orange, stairs red, names on
  the biggest regions).

**Why not infrared like Face ID?** The iPhone's infrared dot projector and IR camera are on the *front*
(TrueDepth) and only Face ID / ARKit apps can use them — a web page can't, and they face the user, not the
street. The back LiDAR (Pro models only) gives depth, not a picture. So for night: the flashlight, the existing
low-light enhancement (Part 2a), and honest "it's too dark" answers.

---

### Part 3.8 — guiding back, diagnosed and fixed

What the test showed (2 rooms): it counted **3 doors for 2**, then said "keep turning, I'll say stop when I
see the door" and **never stopped**, even with the door on camera; a glass door reflecting the room confused it.

| Cause found in the code | Fix |
|---|---|
| Since 3.7, segmentation's "door" pixels were also used to COUNT crossings. They cover wardrobes, glass panels and door frames, and flicker | Only the detector's doors are counted. The door must fill ~half the picture, you must have moved toward it, a door that "comes back" within 4 s is a blink (crossing undone), and two crossings within 6 s the same way are one door |
| YOLO-World scores real doors at 0.12–0.3; the guide threw away everything under 0.25, and only used segmentation when the detector saw *nothing* | Doors from 0.12 if the box is tall (≥ 30 % of the picture); segmentation's door always counts too |
| "Seen in 3 of the last 5 checks" needed ~2 s of steady view at 2–3 checks/s: turning slowly, the door had left the picture | Confirmation by time: ≥ 2 sightings in the last 1.2 s |
| The first time a sentence was said ("Stop, I see the door, about 2.5 metres…") it was made by the cloud voice while the guide waited 1–6 s | No distance in that sentence; every guidance sentence is voiced in the background when guiding starts and kept on disk |
| A door counted by mistake had to be found before going on | While looking for a door, Yanwa also looks for the object: in view → remaining doors skipped. A door not found after a full turn → skipped |
| "Probably in another room" after one failed turn in a café | Only if the step track says the object is > 6 m away; first it tries the step-track direction |
| "Stop" said over a guidance sentence was one recording with it → thrown away as an echo | Yanwa's own words are taken out; if what's left is "stop" (or the name), it's the person |

New: **"Yanwa, I'm through the door"** (مرقت / mare2t / j'ai passé la porte) → next leg; a blind person feels the
door frame. Every second while guiding, the server prints a `[guide·see]` line: what the detector sees
(label, score, position, box height), what was picked/confirmed, heading, pitch, steps, degrees turned, checks per
second — send these lines when something goes wrong.

Known limit (say it in Q&A): **glass**. A single camera can't tell a reflection from the real room, and depth
estimation sees *through* glass, so glass doors/walls are neither found as doors nor warned as obstacles. A real
product would add LiDAR (iPhone Pro) or ultrasonic sensing.

#### 3.8.1 — after the first 3.8 bedroom test (log 2026-12-01 19:41)

- **The laptop WAS found while turning** (`laptop 0.71 … confirmed`), but nothing was said. MobileSAM was
  loading for the first time at that exact moment and froze the depth model for ~2 s; with no depth, the guide
  stayed silent. Now SAM loads at startup, depth counts as working for 3.5 s (was 2 s), and when the object is
  seen without depth Yanwa still says **"Stop. I see the laptop. Hold still a moment."**
- **"Stop. A desk ahead" ×10 next to the laptop:** the bed/desk the object lies on was treated as an obstacle
  to go around. Now: object ≤ 1.6 m away → "just in front of you, one small step, then reach out"; the
  "obstacle" right in front of the object = the furniture it lies on → "on the furniture ahead, reach out".
- **"Stop, stop, stop…" cutting itself:** the same bed was named table/bed/sofa at 30–50 cm, and every name
  change was a new urgent "Stop". Now one Stop per obstacle: quiet for 6 s unless you took a step AND it got
  ≥ 30 cm closer.
- **Distance of the object:** median depth inside the object's own box (before: whatever the live map had
  found near that spot – for a laptop it missed, the bed).
- **Timeline shows segmentation:** a stored frame opens in **Segmentation** view (every pixel labelled, floor
  green, doors orange, stairs red), with **Detector boxes** / **Plain** buttons.
- **After a call iOS reloads the page:** it now restarts streaming by itself; one tap anywhere brings back the
  voice and compass (iOS only allows those after a tap).
- **Server log in the browser, laptop only:** `https://localhost:5173/api/logs?lines=600` (add `&grep=guide`).
  The phone and other devices get "403". The `[guide·see]` line now also shows how old the depth picture is.

#### 3.8.2 — after the night test (log 2026-12-02 00:27)

- **Why guiding was "shaky": the picture stopped arriving.** The log shows the depth picture 7–18 s old again and
  again while guiding, and the detector seeing "nothing". The laptop's video reader skips frames to catch up
  when the video arrives late; after a Wi-Fi hiccup the whole stream arrives later *for good*, and the reader
  kept skipping every frame for up to ~30 s (it only forgave 0.5 ms per frame). Now it skips at most 1 s,
  passes on a frame at least every 0.25 s, then accepts the new delay. The phone now sends **30 fps** (was 60):
  half the encoding, Wi-Fi and decoding work, so less delay on the dashboard too.
- Turning on the spot no longer waits for distances (before: "turned 0" and "Stop and wait" in the middle of a
  turn). Walking still needs them. No picture for 3 s → "Stop and wait. The camera picture isn't reaching me."
- **Dark room:** the guide turns the phone's flashlight on when the picture is dark, and off when guiding ends.
- **People in the room became questions** ("Perfect.", "Amen.", "Okay."): with the conversation window "off", a
  hidden 0.5 s window still opened after every answer and was stretched for as long as *anyone* kept talking.
  Now off means off: only "Yanwa…" or a tap.
- **Learning the owner's voice, for a blind person:** Yanwa says 4 short sentences, "Repeat after me: …", and
  only answers that are not its own voice and have about the right length count (before: any voice in the room
  for 30 s, including the TV and Yanwa itself, was learned as "the owner"). The match threshold is never above
  0.70 (the owner scored 0.69 at 1 m with people talking and was refused), and each utterance is also compared
  with each learned sentence.
- **Timeline: exact object outlines** (instance segmentation, MobileSAM prompted with each detector box) are
  the default view; "Whole scene" = semantic segmentation; "Detector boxes"; "Plain".
- **Goodbye:** "Wa2afet… bas ma tensa enno: you'll never walk alone!" over a stomp-stomp-clap beat made by the
  phone (Web Audio, no music file).

#### 3.8.3 — homing: the shortest way back, not a blind 360° scan

Alex's idea, now the first thing guidance does. **Path integration (dead reckoning)**:
- *Where the object is*: where you stood when the camera saw it + its direction (compass + its position in the
  picture) + its distance (depth) at that moment.
- *Where you are*: every counted step moves you one stride along that step's compass heading (turns on the spot
  change the heading but add no distance).
- *The way back*: the straight line from you to the object — not the way you came, so a long detour gives a
  short way back. "Turn slowly to your right… Stop. This way is clear for 3 steps." → recompute → … The camera
  takes over the moment it sees the object; turning around to look for it ("turn slowly, I'll say stop when I
  see it") is now only the last metre, when you are where it should be.
- Obstacles: the depth corridor still checks every step; after going around something, the line home is simply
  recomputed from the new position.
- Why the camera still finishes the job: step counts and an indoor compass drift (≈ 10–20 % of the distance),
  so the line home brings you within about a metre; the camera does the last metre.

Also: small personal things (laptop, phone, keys, wallet, glasses, bag, cup…) are now kept from a detector
score of 0.15 (others 0.3), so the half-hidden laptop is remembered and gets its outline in the Timeline.
Frames older than `RETENTION_MINUTES` (30 by default, privacy) are deleted automatically — set it higher in
`.env` for a long test session.

### Part 3.9 — the brief's last items, then the extras

**Bonus (brief): "warnings without being asked (closed door in front of you)"** — `door_state.py`.
Open or closed is *measured*, not guessed: the depth map inside the door's box is compared with its frame (the
thin strips at its left and right edges). A closed door is a flat surface at the frame's distance; through an
open door you see the room behind, ≥ 0.8 m farther. Segmentation (ADE20K "door" pixels) decides the unclear
cases. While you walk toward a door measured closed in 2 of 3 pictures (≤ 3.5 m, centred): "Careful, a closed
door ahead." once. The Live tab shows "Door ahead: open/closed · 2.1 m", and the answer model gets the
measurement too ("is the door open?").

**Test results (brief deliverable: speed, search quality, answer accuracy, feedback)** — `evaluate.py`, new
**Test results** tab, `GET /api/tests/report.md` (Markdown for the slides/README; also saved in
`data/test-results/`).
- *Speed*: median and p90 of every step of real questions, per model; image pipeline (OCR / objects / embedding),
  live detector, depth, segmentation, stream fps.
- *Search quality*: objects that really appear in the stored frames, asked in English / French / Arabic; literal
  vs CLIP vs hybrid (RRF); top-5 results pooled (TREC method) and judged by gpt-4.1-mini → Precision@5, MRR,
  pooled Recall@5, time. One button, ~1 minute, ≈ $0.01.
- *Answer accuracy + feedback*: ✓ / ≈ / ✗ under every answer on the Yanwa · Q&A tab → accuracy overall, per
  language, confident vs "I'm not sure", by confidence band (is "I'm not sure" said at the right moments?).

**Proactive football banter** — `banter.py`. Liverpool / Manchester United recognised from text the camera read
(LFC, YNWA, Anfield / MUFC, Old Trafford, Glory glory…) or from a football shirt / scarf crop compared by CLIP
with each club's kit — and with "a plain red t-shirt", so red alone never triggers it. One "btw…" joke at the
next quiet moment (nobody talking, not guiding), max once per 3 min per club; "Yanwa, no more football" /
"football jokes on". Buttons on the Test results tab for the presentation. Asked about football, Yanwa is
playfully on Liverpool's side.

**Colour identifier** — `colour.py`, on the laptop, no cloud: MobileSAM outlines the object in the centre of the
picture → k-means (k = 3) in CIE-LAB → HSV naming (light/dark, brown, navy, beige…) → "It looks dark blue, with
some white." Too dark → "I'm not sure" + flashlight hint.

**"Yanwa, forget the last 5 minutes"** (any number; French, Spanish, Lebanese too) — frames (rows, files,
vectors), questions, live-map sightings of that period deleted.

### Part 3.10 — the remaining planned features

| Say | What happens | How |
|---|---|---|
| "Yanwa, how much money is this?" / "شو هيدي المصاري؟" | Each banknote's currency and value, then the total per currency (LBP, USD, EUR…) | High-detail picture + a money rule for the vision model (numbers and colours of the notes; "not sure" when folded/overlapping) |
| "Yanwa, read this page" / "read me the whole menu" / "إقرالي كل الورقة" | The whole text, word for word, in reading order, ~70 words at a time | High-detail picture, a read-everything rule (overrides "be brief"), up to 1400 tokens; the rest waits for **"continue"** / "كمّل" / "la suite" (read from memory, no new AI call) |
| "Yanwa, live mode" / "describe as I walk" | Tells you what's NEW by itself: "A door on your left with a sign: Room 204." | When the picture really changed (difference hash, ≥ 12 of 64 bits), at most every 8 s, only in quiet moments; unsure answers are not spoken. "Live mode off" or "stop" ends it |
| "Yanwa, offline mode" / "online mode" | Everything on the laptop: Qwen3-VL 8B (Ollama) answers, Whisper only, phone voice (saved sentences still in Yanwa's voice) | For no internet or privacy; without internet it falls back by itself anyway |
| "Yanwa, save this place as parking" → "take me back to parking" | Guides you back to a saved place | GPS legs while far, then homing on the step track; "You're about where you saved the parking." (no camera target, so "about"). `data/places.json`, "forget the place parking" |

The Live tab has **Offline mode** and **Live AI mode** buttons (● = on), the same as saying them. 3.10.1: offline
mode is understood in many more ways ("change to offline mode", "off-line mood", "go offline", "أوف لاين مود"…).

### Part 3.11 — daily struggles: emergency, "tell me when you see…", home checks

| Say / happens | What Yanwa does | How |
|---|---|---|
| **"Help!"** / "Yanwa, emergency" / "I fell" / "ساعدوني" / "w2e3t" (works even without the name) | Alerts the caretaker at once: red banner + alarm sound on every dashboard tab, GPS map link, live video; the phone offers a one-tap call to the emergency contact (a contact named "Emergency", else the first one) | `sos.py`; "I'm on it" on the dashboard → Yanwa tells the person "your caretaker saw the alert"; "I'm fine" cancels |
| **A fall** (phone accelerometer: ~0.12 s of free fall, then an impact > 2.2 g within 1 s) | "Did you fall? Are you OK? Say I'm fine to cancel…" — no name needed for 20 s; no answer → the alert above | A dropped phone looks the same, hence the question first |
| **"Tell me when you see bus 15"** / "…when Rami arrives" / "…when you see a taxi" / "خبّرني لمّا تشوف الباص 15" | Watches by itself; once: "There it is: bus 15, on your left." | Numbers/words → OCR every 1.5 s; consented people → face module; anything else → open-vocabulary YOLO-World (any English word); 2 of 3 checks; 20 min max; "stop watching" |
| **"Are the lights on?"** / "did I leave the light on?" / "الضو مضوّي؟" | "The room looks lit: the lights are probably on. I can see a bright light above you." | Measured: HSV brightness (mean / 95th percentile) + light-source blobs (V > 245, S < 40); refuses to judge with the phone's flashlight on |
| **"Does my outfit match?"** / "is there a stain on my shirt?" / "لابق؟" | Kind, concrete answer: colours, stains, inside-out, mismatched socks, where | High-detail picture + measured k-means colours given to the vision model |

**Football banter, funnier:** it now says *what* it saw ("Btw, watch out... I just spotted a Red Devils banner. We're in
enemy territory. Act natural.", "…If it belongs to the doctor, I take back everything. Almost everything."), never the
same joke twice in a row; "flag" and "banner" were added to the detector's words.

Test buttons (Test results tab → Presentation extras): Liverpool joke, Manchester United joke, Simulate a fall, Test
emergency alert.

### Part 3.12 — new name, cleaner dashboard

- The project is now called **Yanwa** (page titles, dashboard, home page, server). The folder keeps its old name so
  no paths or scripts break.
- Dashboard redesign: one sticky header (brand · tabs · 4 health dots: Phone, Server, Database, AI — details on
  hover), a one-line live pipeline (Phone → Stream → Keep → Understand → Remember → Answer; links flow when both
  ends work, hover a step to see what it does), and six tabs: **Live** (video, segmentation / live description /
  offline switches, Yanwa's state with the last question and answer, memory stats + latest kept frames),
  **Timeline**, **Search**, **Conversations**, **Caretaker**, **Results**. Diagnostics moved behind a "Technical
  details" fold.
- The meaning of the name stays a surprise: Yanwa won't explain it when asked ("it's a secret, revealed at the end"),
  the jokes no longer hint at it, and **"Yanwa, reveal your name"** says it — for the last slide.

## Project layout

```
world-out-loud/
├─ scripts/            Windows helper scripts (setup, firewall, start)
├─ server/             Python AI server
│  └─ app/
│     ├─ main.py           REST + WebSocket API
│     ├─ stream_reader.py  reads the live stream (PyAV), turns frames upright
│     ├─ frame_selector.py which frames to keep, enhance, blur, store
│     ├─ imaging.py        image-processing functions (metrics, enhancement, faces)
│     ├─ models.py         loads OCR, object detector and CLIP on the GPU
│     ├─ enricher.py       background worker: OCR + objects + meaning for each kept frame
│     ├─ search.py         text search (literal + meaning, RRF) and photo search
│     ├─ describer.py      one-sentence description per frame (Qwen3.5-0.8B via Ollama / Florence-2)
│     ├─ voice.py          Part 3: speech detection, wake word "Yanwa", follow-ups, "stop"
│     ├─ stt_worker.py     3.1: Whisper in its own process (smooth stream), two-language check
│     ├─ brain.py          Part 3: evidence frames, answer models, "I'm not sure", never "safe", confidence caps
│     ├─ tts.py            Part 3: Azure neural voices (+ start-up test, cached cues)
│     ├─ assistant.py      Part 3: the conversation: question queue, answering, speaking, phone
│     ├─ intents.py        3.1: time, date, flashlight answered instantly on the laptop
│     ├─ compass.py        3.1: phone heading per frame -> real turn directions
│     ├─ guide.py          3.6: guidance landmark by landmark: scan until seen, short walks, safety stops
│     ├─ route.py          3.6: doors you walked through (automatic landmarks) + GPS outdoors
│     ├─ usage.py          3.6: credit meter (tokens/characters x price), daily limit -> free models
│     ├─ safety.py         3.7: obstacle warnings whenever you walk (approach-based, once per obstacle)
│     ├─ segment.py        3.7: SegFormer-ADE20K (floor/door/stairs per pixel) + MobileSAM (object outline)
│     ├─ contacts.py       3.7: "Yanwa, call Mom" (contacts kept on the laptop, one tap on the phone)
│     ├─ faces.py          3.7: faces of people who consented on camera (YuNet + SFace, laptop only)
│     ├─ i18n_de_ru.py     3.7: German + Russian for every fixed sentence
│     ├─ bench_ocr.py      3.7: EasyOCR vs PaddleOCR vs Tesseract on your frames
│     ├─ livemap.py        3.2: where each object was last seen (time, direction, where you stood)
│     ├─ trail.py          3.2/3.3: steps + compass -> the path you walked (3.6: only a hint for which way to look)
│     ├─ depth.py          3.3: distances in metres (Depth Anything V2), floor vs. obstacles
│     ├─ navmap.py         3.3: 360-degree free-space map, safe direction choice
│     ├─ lebanese.py       3.3: formal Arabic -> Lebanese words before speaking
│     ├─ arabizi.py        3.5: Lebanese in Arabic letters -> WhatsApp Arabizi for the screen
│     ├─ voicelock.py      3.5: learn the owner's voice, ignore other people
│     ├─ azure_stt.py      3.2: Lebanese speech-to-text (Azure ar-LB)
│     ├─ check_keys.py     3.2: tests Azure voice, Lebanese listening, Bedrock (never prints keys)
│     ├─ logtee.py         3.2: copies the server output to server/logs/
│     ├─ bench_describers.py  speed + quality comparison of the two describers
│     ├─ db.py             PostgreSQL + pgvector access
│     └─ config.py         settings from .env
├─ web/                Phone page + dashboard (Vite + React + TypeScript)
│  └─ src/
│     ├─ pages/Phone.tsx       /phone      (iPhone)
│     ├─ pages/Dashboard.tsx   /dashboard  (laptop)
│     └─ lib/webrtc.ts         WHIP/WHEP clients
├─ docker-compose.yml  the database (PostgreSQL + pgvector)
├─ .env.example        copy to .env and add keys (never committed)
├─ data/               stored frames (created at runtime, not committed)
└─ tools/              MediaMTX + face model, downloaded by setup (not committed)
```

---

## Run it (Windows)

**Prerequisites:** Python 3.12, Node.js 22, Git, **Docker Desktop (running)**. (Already installed on the project laptop.)

### 1. One-time setup
Open PowerShell in the project folder and run:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```
This downloads MediaMTX, creates the Python environment, installs the AI packages
(PyTorch with CUDA, YOLO-World, CLIP, EasyOCR — about **3 GB**) and the web packages (~15 minutes).
It ends by checking that PyTorch can see the NVIDIA GPU.

### 2. One-time firewall rules (as Administrator)
Right-click PowerShell → **Run as administrator**, go to the project folder, then:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\firewall.ps1
```

### 3. Connect the devices
Turn on the **hotspot on the iPhone 13**. Connect the **laptop** and the **iPhone 15** to it.
(At home you can use your normal Wi-Fi instead; both devices just need to be on the same network.)

### 4. Start everything
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start-all.ps1
```
Three windows open (MediaMTX, AI server, Web app) and the script prints the addresses to use.

### 5. Open the pages
- **Laptop:** `https://localhost:5173/dashboard`
- **iPhone 15 (Safari):** `https://<laptop-ip>:5173/phone` — the script prints the exact link.

The first time, each browser warns that the connection isn't private (the certificate is
self-made for local use). Choose **Show details → visit this website** on Safari, or
**Advanced → Proceed** on Chrome/Edge.

On the iPhone, tap anywhere, allow camera and microphone, and the dashboard turns **LIVE**.

---

## Look inside the database

**Quick (terminal):** with Docker running, open PowerShell anywhere and run
```powershell
docker exec -it wol-db psql -U wol -d wol
```
Useful queries (type `\q` to leave):
```sql
\dt                                   -- list tables
\d frames                             -- columns + indexes of the frames table
SELECT count(*), pg_size_pretty(pg_database_size('wol')) FROM frames;
SELECT id, to_char(captured_at,'HH24:MI:SS') t, keep_reason, enhancements, ocr_text,
       (SELECT string_agg(o->>'label', ', ') FROM jsonb_array_elements(objects) o) AS objects
FROM frames ORDER BY id DESC LIMIT 10;
SELECT id, ocr_text FROM frames WHERE ocr_text ILIKE '%330%';           -- literal search
SELECT a.id, b.id, round((1 - (a.embedding <=> b.embedding))::numeric, 3) AS similarity
FROM frames a, frames b WHERE a.id = 268 AND b.id <> a.id ORDER BY a.embedding <=> b.embedding LIMIT 5;
```

**Visual (recommended for the demo):** install **DBeaver Community** (free) → *New connection* → PostgreSQL →
Host `127.0.0.1`, Port **5433**, Database `wol`, User `wol`, Password `wol` → *Test connection* (let it download
the driver) → open `wol › Schemas › public › Tables › frames` → *Data* tab.
The images themselves are files: `image_path` / `thumb_path` / `original_path` point into the `data\frames\` folder.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| iPhone can't open the page | Check both devices are on the same hotspot/Wi-Fi, the IP is the laptop's Wi-Fi IP (`ipconfig`), and that you ran `firewall.ps1`. |
| Phone says "The streaming server (MediaMTX) isn't running" | Window **1 - MediaMTX** was closed or crashed — run `start-all.ps1` again. |
| Phone is LIVE but the dashboard stays OFFLINE | Wait ~5 s (it retries). Then refresh the dashboard. |
| Dashboard "AI server" pill is red | Window **2 - AI server** isn't running; check it for an error message. |
| "Database" pill is red / nothing in Timeline | The dashboard shows the exact reason. Usually: start **Docker Desktop**, wait until it says *running*, then run `start-all.ps1` again. Check with `docker ps` that **wol-db** is listed. (Our database uses port **5433** so it never clashes with another PostgreSQL install.) |
| Camera permission refused | iPhone **Settings → Apps → Safari → Camera / Microphone → Ask/Allow**, then reload. |
| Picture is sideways / "Auto-rotate off" | Tap **Allow auto-rotate** on the phone and allow **Motion & Orientation**. If Safari doesn't ask, close the tab completely and open the link again. Window **2 - AI server** logs every orientation change (`[phone] orientation: ...`). |
| Frame rate below 60 | Normal in dim light: the iPhone camera lowers its frame rate to expose longer. Add light to reach 60 fps. |
| "AI models" pill red / shows an error | Hover the pill to see which model failed; window **2 - AI server** prints `[models] …` with the reason. Usually the setup step for the AI packages didn't finish — run `setup.ps1` again. |
| "AI models … · cpu" | PyTorch doesn't see the GPU. Update the NVIDIA driver and re-run `setup.ps1`; analysis still works on CPU, just slower. |
| Yanwa never reacts to its name | Dashboard → Yanwa tab: is "speech→text" ready? Does the speech meter move when you talk? Try tapping the phone instead. Whisper may spell the name oddly: window 2 prints `[yanwa]` lines for every question. |
| Answers say "fell back" / come from qwen3-vl | Bedrock failed (window 2 says why). Usually an expired Bedrock API key (30 days) — create a new one in the AWS console and update `.env`. |
| Answer is read by a robotic voice / no voice | Dashboard → Yanwa: the **voice** chip shows Azure's exact problem (e.g. *HTTP 401: wrong key or region*). Window 2 prints `[voice] Azure text-to-speech: …` at start-up. Region must be the short name (`uaenorth`), key from the same resource. |
| "Sorry, can you say it again?" often | Speak closer to the phone; check `WOL_PREFERRED_LANG`. Window 2 prints every transcript with its language. |
| No turn directions ("direction unknown") | Allow **Motion & Orientation** on the phone (compass); the dashboard shows the heading. |
| Voice / Lebanese listening / Bedrock problems | Run `scripts\check-keys.ps1` and read the FAIL line. Logs of each run are in `server\logs\`. |
| Guidance keeps saying "Hold the phone up" | Hold the phone upright at chest height, camera pointing ahead (not at your feet). The Yanwa tab shows the pitch. |
| Walk-back says "allow Motion and Orientation" or never counts steps | The step counter and compass need the Motion permission; the Yanwa tab shows the step count rising as you walk. |
| No sound on the iPhone | Tap the screen once (iOS only allows sound after a tap); check the silent switch and volume; headphones recommended. |
| Search finds nothing | Search only covers frames that are still stored (last 30 min) and already analysed (see *Understanding* in the Live tab). |
| Stream stops when the screen locks | Expected on iPhone — keep the page open; the app asks the screen to stay awake while live. |

---

## Privacy & ground rules
- No face recognition — ever. Faces are *detected* only to be pixelated before anything is stored; `person` is the only people-related label, and OCR/CLIP run on the already-blurred frame.
- Only useful frames are kept, and frames older than 30 min are deleted automatically (rows, files and search vectors).
- No audio is recorded or stored.
- Test only with people who agree.
