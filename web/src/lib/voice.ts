/**
 * Part 3 — sounds on the phone.
 *  - Answers play one after another (a queue), so two questions get two answers in order.
 *  - Three ways to play, tried in order: Web Audio (allows left/right panning) → a plain <audio> element →
 *    the phone's built-in voice. iOS often SUSPENDS Web Audio when the microphone starts, which made
 *    Yanwa silent: we now resume it after the mic starts, before every answer, and fall back if it won't run.
 *  - Sound cues (feature 16) and the guidance beacon (guide-me mode): short tones, panned toward the target.
 * iOS only allows sound after a tap, so unlockAudio() is called from taps (start, tap-to-ask).
 */
let ctx: AudioContext | null = null;

function audioContext(): AudioContext | null {
  const AC = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  if (!AC) return null;
  if (!ctx || ctx.state === "closed") ctx = new AC();
  return ctx;
}

let sharedAudio: HTMLAudioElement | null = null;

/** A 0.1 s silent WAV, played once inside a tap so iOS lets us reuse this <audio> element later. */
function silentWavUrl(): string {
  const n = 1600, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
  const w = (o: number, s: string) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, 16000, true); v.setUint32(28, 32000, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
  return URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
}

export function unlockAudio() {
  const c = audioContext();
  c?.resume().catch(() => undefined);
  if (!sharedAudio) {
    sharedAudio = new Audio(silentWavUrl());
    sharedAudio.setAttribute("playsinline", "");
  }
  sharedAudio.play().catch(() => undefined);
  // iOS also needs one (silent) speech call inside a tap before the built-in voice works later.
  if ("speechSynthesis" in window && !unlockAudio.spoken) {
    const u = new SpeechSynthesisUtterance(" ");
    u.volume = 0;
    window.speechSynthesis.speak(u);
    unlockAudio.spoken = true;
  }
}
unlockAudio.spoken = false;

async function running(): Promise<AudioContext | null> {
  const c = audioContext();
  if (!c) return null;
  if (c.state !== "running") {
    try {
      await c.resume();
    } catch {
      /* ignore */
    }
  }
  return c.state === "running" ? c : null;
}

function tone(c: AudioContext, freq: number, start: number, dur: number, gain = 0.18, pan = 0) {
  const osc = c.createOscillator();
  const g = c.createGain();
  osc.type = "sine";
  osc.frequency.value = freq;
  const t = c.currentTime + start;
  g.gain.setValueAtTime(0, t);
  g.gain.linearRampToValueAtTime(gain, t + 0.012); // soft attack, no click
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  let node: AudioNode = osc.connect(g);
  if (pan && "createStereoPanner" in c) {
    const p = c.createStereoPanner();
    p.pan.value = Math.max(-1, Math.min(1, pan));
    node = node.connect(p);
  }
  node.connect(c.destination);
  osc.start(t);
  osc.stop(t + dur + 0.02);
}

export type Cue = "listening" | "followup" | "thinking" | "error";

export async function playCue(cue: Cue) {
  const c = await running();
  if (!c) return;
  if (cue === "listening") { tone(c, 660, 0, 0.12); tone(c, 880, 0.13, 0.16); }   // rising: "I'm listening"
  else if (cue === "followup") tone(c, 880, 0, 0.1, 0.08);                          // tiny: "you can follow up"
  else if (cue === "thinking") tone(c, 520, 0, 0.07, 0.08);                         // soft tick while working
  else { tone(c, 440, 0, 0.14); tone(c, 330, 0.15, 0.22); }                         // falling: something went wrong
}

/** Guide-me beacon: a short ping from the target's side. Higher and faster when it's straight ahead. */
export async function playBeacon(pan: number, visible: boolean, centred: number) {
  const c = await running();
  if (!c) return;
  if (visible) tone(c, 900 + 500 * centred, 0, 0.06, 0.16, pan);
  else tone(c, 300, 0, 0.12, 0.12, pan); // low "turn this way" tone when the target is out of view
}

// ------------------------------------------------------------------ answers (queued)
export type Speech = { audioUrl: string | null; text: string; lang: string; pan: number; urgent?: boolean; at?: number };
let queue: Speech[] = [];
let playing = false;
let current: { stop: () => void } | null = null;
let onIdle: (() => void) | null = null;
let onStart: (() => void) | null = null;

/** onStart: something began playing; onIdle: the queue is empty again. */
export function setPlaybackHandlers(start: () => void, idle: () => void) {
  onStart = start;
  onIdle = idle;
}

let generation = 0; // 3.5.2: bumped by stopAll(); anything from an older generation must not start

export function say(item: Speech) {
  item.at = Date.now();
  if (item.urgent) { // guidance cues replace older cues instead of waiting behind them
    queue = queue.filter((q) => !q.urgent);
    if (playing && currentIsUrgent) current?.stop();
  }
  queue.push(item);
  if (!playing) void drain();
}

export function stopAll() {
  generation += 1;
  queue = [];
  current?.stop();
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
}

let currentIsUrgent = false;

async function drain() {
  playing = true;
  onStart?.();
  while (queue.length) {
    const item = queue.shift()!;
    // a guidance cue that waited > 4 s behind an answer is out of date ("turn left" no longer true)
    if (item.urgent && Date.now() - (item.at ?? 0) > 4000) continue;
    currentIsUrgent = !!item.urgent;
    await playOne(item, generation);
  }
  playing = false;
  current = null;
  onIdle?.();
}

async function playOne(item: Speech, gen: number): Promise<void> {
  if (item.audioUrl) {
    const c = await running();
    if (c) {
      try {
        const buf = await c.decodeAudioData(await (await fetch(item.audioUrl)).arrayBuffer());
        await new Promise<void>((resolve) => {
          const src = c.createBufferSource();
          src.buffer = buf;
          let node: AudioNode = src;
          if ("createStereoPanner" in c) {
            const p = c.createStereoPanner();
            p.pan.value = Math.max(-1, Math.min(1, item.pan || 0));
            node = src.connect(p);
          }
          node.connect(c.destination);
          src.onended = () => resolve();
          if (gen !== generation) return resolve(); // stopped while it was downloading
          current = { stop: () => { try { src.stop(); } catch { /* already stopped */ } resolve(); } };
          src.start();
        });
        return;
      } catch {
        /* try the next way */
      }
    }
    try { // plain audio element: no panning, but works when Web Audio is suspended
      await new Promise<void>((resolve, reject) => {
        const a = sharedAudio ?? new Audio();
        if (gen !== generation) return resolve();
        a.src = item.audioUrl!;
        a.onended = () => resolve();
        a.onerror = () => reject(new Error("audio element failed"));
        current = { stop: () => { a.pause(); resolve(); } };
        a.play().catch(reject);
      });
      return;
    } catch {
      /* last resort below */
    }
  }
  if (!("speechSynthesis" in window)) return;
  if (gen !== generation) return;
  await new Promise<void>((resolve) => {
    const u = new SpeechSynthesisUtterance(item.text);
    u.lang = item.lang;
    u.rate = 1.02;
    u.onend = () => resolve();
    u.onerror = () => resolve();
    current = { stop: () => { window.speechSynthesis.cancel(); resolve(); } };
    window.speechSynthesis.speak(u);
    // iOS sometimes never fires onend: poll until it really stopped speaking (no overlap with the next one)
    const started = Date.now();
    const poll = setInterval(() => {
      if (!window.speechSynthesis.speaking || Date.now() - started > 4000 + item.text.length * 150) {
        clearInterval(poll);
        resolve();
      }
    }, 250);
  });
}


/**
 * 3.8.2: a little terrace beat under the goodbye ("…you'll never walk alone"): stomp, stomp, clap.
 * Made with Web Audio (no music file): a kick = a falling sine, a clap = a short burst of filtered noise.
 */
export async function playBeat(bars = 3, bpm = 100) {
  const c = await running();
  if (!c) return;
  const beat = 60 / bpm;
  const kick = (at: number) => {
    const o = c.createOscillator(), g = c.createGain();
    const t = c.currentTime + at;
    o.frequency.setValueAtTime(140, t);
    o.frequency.exponentialRampToValueAtTime(45, t + 0.18);
    g.gain.setValueAtTime(0.55, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.22);
    o.connect(g).connect(c.destination);
    o.start(t);
    o.stop(t + 0.25);
  };
  const clap = (at: number) => {
    const len = Math.floor(c.sampleRate * 0.12);
    const buf = c.createBuffer(1, len, c.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len / 5));
    const src = c.createBufferSource(), f = c.createBiquadFilter(), g = c.createGain();
    src.buffer = buf;
    f.type = "bandpass";
    f.frequency.value = 1500;
    g.gain.value = 0.35;
    src.connect(f).connect(g).connect(c.destination);
    src.start(c.currentTime + at);
  };
  for (let b = 0; b < bars; b++) {
    const o = b * 4 * beat;
    kick(o); kick(o + beat); clap(o + 2 * beat);   // stomp, stomp, clap, (rest)
  }
}
