import { useEffect, useRef, useState } from "react";
import { play, publish, readSendStats, type RtcSession } from "../lib/webrtc";
import { useServerStatus } from "../lib/useServerStatus";
import { phrase, preloadPhrases } from "../lib/phrases";
import {
  requestMotionPermission, requestOrientationPermission, watchGps, watchFall, watchHeading, watchOrientation, watchSteps, type MotionState,
} from "../lib/orientation";
import { playBeacon, playBeat, playCue, say, setPlaybackHandlers, stopAll, unlockAudio } from "../lib/voice";

type VoiceState = "idle" | "listening" | "followup" | "thinking" | "speaking";
type Exchange = { question?: string; answer?: string; notSure?: boolean; lang?: string };

type Phase = "idle" | "starting" | "live" | "error";

const CAMERA: MediaStreamConstraints = {
  video: {
    facingMode: { ideal: "environment" }, // back camera
    width: { ideal: 1280 },
    height: { ideal: 720 },
    // 3.8.2: 30 fps (was 60). The AI uses at most ~15 pictures a second; 60 fps doubled the phone's encoding,
    // the Wi-Fi traffic and the laptop's decoding, and the picture on the dashboard fell behind.
    frameRate: { ideal: 30, max: 30 },
  },
  audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
};

export default function Phone() {
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState("");
  const [send, setSend] = useState<{ fps: number; kbps: number; width: number; height: number } | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const session = useRef<RtcSession | null>(null);
  const media = useRef<MediaStream | null>(null);
  const wakeLock = useRef<WakeLockSentinel | null>(null);
  const phoneWs = useRef<WebSocket | null>(null);
  const stopOrientation = useRef<(() => void) | null>(null);
  const latestOrientation = useRef({ sensor: 0, screen: 0, motion: "waiting" as MotionState });
  const [motion, setMotion] = useState<MotionState>("waiting");
  const [upright, setUpright] = useState(0);
  const [motionSlow, setMotionSlow] = useState(false);
  const { serverConnected, stream } = useServerStatus();
  const [voice, setVoice] = useState<VoiceState>("idle");
  const [exchange, setExchange] = useState<Exchange>({});
  const [speaking, setSpeaking] = useState(false);
  const [queued, setQueued] = useState(0);                     // questions waiting behind the current one
  const [guide, setGuide] = useState<string | null>(null);   // what guide-me mode is looking for
  const [call, setCall] = useState<{ name: string; number: string } | null>(null); // 3.7: "Yanwa, call Mom"
  const [caretakerLive, setCaretakerLive] = useState(false);
  const [needsTap, setNeedsTap] = useState(false);            // 3.8: restarted by itself after a call: one tap for sound + compass  // 3.7: caretaker push-to-talk
  const caretakerAudio = useRef<HTMLAudioElement>(null);
  const caretakerSession = useRef<RtcSession | null>(null);
  const [torch, setTorch] = useState<boolean | null>(null);    // null = this phone/browser can't control it
  const stopHeading = useRef<(() => void) | null>(null);

  // Tell the laptop when Yanwa's voice starts/stops, so it ignores the mic while it speaks.
  useEffect(() => {
    setPlaybackHandlers(
      () => { setSpeaking(true); sendWs({ type: "playback_start" }); },
      () => { setSpeaking(false); sendWs({ type: "playback_done" }); },
    );
  }, []);

  // A soft tick every 1.2 s while Yanwa is thinking, so a blind user knows it's working.
  useEffect(() => {
    if (voice !== "thinking") return;
    const id = setInterval(() => playCue("thinking"), 1200);
    return () => clearInterval(id);
  }, [voice]);

  // If the sensor stays silent for 3 s after starting, show how to enable it.
  useEffect(() => {
    if (phase !== "live" || motion !== "waiting") return setMotionSlow(false);
    const t = setTimeout(() => setMotionSlow(true), 3000);
    return () => clearTimeout(t);
  }, [phase, motion]);

  // 3.7.3: after a phone call (or any time Safari was in the background) iOS stops the camera, the microphone
  // and the connection. When the page is visible again, restart by itself; if iOS refuses without a tap,
  // the whole screen becomes "tap anywhere to resume" (an easy target for a blind user).
  const inCall = useRef(false);
  const phaseRef = useRef(phase);
  phaseRef.current = phase;
  useEffect(() => {
    const onVisible = async () => {
      if (document.visibilityState !== "visible") return;
      const track = media.current?.getVideoTracks()[0];
      const pcState = session.current?.pc.connectionState;
      const broken = phaseRef.current === "error" || (phaseRef.current === "live" &&
        (!track || track.readyState !== "live" || track.muted || pcState === "failed" || pcState === "disconnected"
         || pcState === "closed" || phoneWs.current?.readyState !== WebSocket.OPEN));
      if (!broken && !inCall.current) return;
      if (!broken) { inCall.current = false; return; }
      inCall.current = false;
      await stop(false);
      try { await start(); } catch { setPhase("error"); }
    };
    document.addEventListener("visibilitychange", onVisible);
    window.addEventListener("pageshow", onVisible);
    return () => {
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("pageshow", onVisible);
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // 3.8: page reloaded by iOS after a call (or Safari was closed) less than 20 min ago while streaming:
  // start again by itself (camera, microphone, connection need no tap); one tap anywhere brings back the sound
  // and the compass, which iOS only allows after a tap.
  useEffect(() => {
    let at = 0;
    try { at = Number(localStorage.getItem("wol_resume") || 0); localStorage.removeItem("wol_resume"); } catch { /* */ }
    if (at && Date.now() - at < 20 * 60 * 1000) {
      setNeedsTap(true);
      void start().catch(() => setPhase("error"));
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Keep the screen awake while streaming (camera stops if the phone locks).
  useEffect(() => {
    const reacquire = async () => {
      if (phase === "live" && document.visibilityState === "visible" && "wakeLock" in navigator) {
        wakeLock.current = await navigator.wakeLock.request("screen").catch(() => null);
      }
    };
    reacquire();
    document.addEventListener("visibilitychange", reacquire);
    return () => document.removeEventListener("visibilitychange", reacquire);
  }, [phase]);

  // Outgoing stats once per second.
  useEffect(() => {
    if (phase !== "live") return;
    let prev: { bytes: number; ts: number } | null = null;
    const id = setInterval(async () => {
      const pc = session.current?.pc;
      if (!pc) return;
      const s = await readSendStats(pc, prev);
      if (s) {
        prev = s.sample;
        setSend({ fps: s.fps, kbps: s.kbps, width: s.width, height: s.height });
      }
      if (pc.connectionState === "failed" || pc.connectionState === "disconnected") {
        setPhase("error");
        setError("Connection to the laptop was lost.");
        phrase("connection_lost", "Connection lost.");
      }
    }, 1000);
    return () => clearInterval(id);
  }, [phase]);

  function sendWs(msg: object) {
    const ws = phoneWs.current;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
  }

  /** Flashlight. Recent iOS Safari supports the "torch" camera setting, but doesn't always ADVERTISE it
   *  (getCapabilities can omit it), so we always try, then report what happened to the laptop. */
  async function applyTorch(on: boolean) {
    const track = media.current?.getVideoTracks()[0];
    if (!track) return sendWs({ type: "torch_result", on, ok: false, why: "camera not running" });
    const caps = (track.getCapabilities?.() ?? {}) as { torch?: boolean };
    let error = "";
    const tries = [{ torch: on }, { advanced: [{ torch: on }] }] as unknown as MediaTrackConstraints[];
    for (const c of tries) {
      try {
        await track.applyConstraints(c);
        error = "";
        break;
      } catch (e) {
        error = (e as Error).name || String(e);
      }
    }
    const settings = (track.getSettings?.() ?? {}) as { torch?: boolean };
    const ok = !error && (settings.torch === on || !!caps.torch || settings.torch === undefined);
    setTorch(ok ? on : false);
    sendWs({ type: "torch_result", on, ok, caps: !!caps.torch, settings: settings.torch ?? null, why: error || null });
  }

  /** Channel to the AI server: orientation + compass up; voice states, answers, guidance down. */
  function sendOrientation() {
    const ws = phoneWs.current;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "orientation", ...latestOrientation.current }));
  }

  function openPhoneChannel() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/phone`);
    phoneWs.current = ws;
    ws.onopen = sendOrientation;
    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      switch (msg.type) {
        case "voice_state":
          setVoice((prev) => {
            if (msg.state === "listening" && prev !== "listening") playCue("listening");
            if (msg.state === "followup" && prev !== "followup") playCue("followup");
            return msg.state;
          });
          break;
        case "question":
          if (msg.queued > 0) {
            playCue("thinking"); // "got it": a second question while Yanwa is still busy with the first
            setQueued(msg.queued);
          } else {
            setExchange({ question: msg.text, lang: msg.lang });
          }
          break;
        case "answer":
          setQueued((q) => Math.max(0, q - 1));
          // Lebanese: shown in Arabizi (answer), spoken from Arabic letters (speech)
          setExchange({ question: msg.question_display || msg.question, answer: msg.answer, notSure: msg.not_sure, lang: msg.lang });
          if (msg.early) {
            // 3.7: the first sentence is already playing (answer_part): only the rest is voiced now
            if (msg.rest_speech) say({ audioUrl: msg.audio_url, text: msg.rest_speech, lang: msg.phone_lang, pan: msg.pan ?? 0 });
          } else {
            say({ audioUrl: msg.audio_url, text: msg.speech || msg.answer, lang: msg.phone_lang, pan: msg.pan ?? 0 });
          }
          break;
        case "answer_part": // 3.7: first sentence of an answer, voiced while the AI writes the rest
          say({ audioUrl: msg.audio_url, text: msg.speech || msg.text, lang: msg.phone_lang, pan: 0 });
          setExchange((e) => ({ ...e, answer: msg.text }));
          break;
        case "caretaker": // 3.7: a message typed by the caretaker on the dashboard
          say({ audioUrl: msg.audio_url, text: msg.speech || msg.text, lang: msg.phone_lang, pan: 0, urgent: true });
          setExchange({ question: msg.from || "Caretaker", answer: msg.text });
          break;
        case "say": // short guidance cue ("turn left") — replaces older cues
          say({ audioUrl: msg.audio_url, text: msg.speech || msg.text, lang: msg.phone_lang, pan: msg.pan ?? 0, urgent: true });
          setExchange((e) => ({ ...e, answer: msg.text }));
          break;
        case "enroll": // "learn my voice": the sentences to read out loud
          if (msg.active) setExchange({ question: "Read out loud, one by one:", answer: (msg.lines ?? []).join("\n") });
          break;
        case "guide":
          setGuide(msg.active ? msg.label : null);
          if (msg.active && msg.beep) playBeacon(msg.pan ?? 0, !!msg.visible, msg.centred ?? 0);
          break;
        case "stop":
          stopAll();
          break;
        case "torch":
          void applyTorch(!!msg.on);
          break;
        case "call_cancel": // 3.11: "I'm fine" after an alert
          setCall(null);
          break;
        case "call": // 3.7: iOS needs one tap to place a call: the whole screen becomes the call button
          setCall({ name: msg.name, number: msg.number });
          window.setTimeout(() => setCall((c) => (c && c.number === msg.number ? null : c)), 30000);
          break;
        case "caretaker_talk": // 3.7: play the caretaker's microphone (MediaMTX path "caretaker")
          setCaretakerLive(!!msg.on);
          if (msg.on && !caretakerSession.current) {
            void play((stream) => {
              const el = caretakerAudio.current;
              if (el && el.srcObject !== stream) {
                el.srcObject = stream;
                void el.play().catch(() => undefined);
              }
            }, "caretaker").then((s) => { caretakerSession.current = s; }).catch(() => undefined);
          }
          break;
      }
    };
  }

  /** Tap anywhere while live = "Yanwa, listen" (same as saying the name).
   *  3.7: DOUBLE-tap = "stop" (always works, even when the word "stop" is not heard in a noisy place). */
  const lastTap = useRef(0);
  const tapTimer = useRef<number | null>(null);
  function tapToAsk() {
    unlockAudio();
    if (speaking) stopAll(); // tapping while Yanwa talks = silence it at once
    const now = performance.now();
    if (now - lastTap.current < 400) {
      lastTap.current = 0;
      if (tapTimer.current) window.clearTimeout(tapTimer.current);
      tapTimer.current = null;
      stopAll();
      sendWs({ type: "stop_talk" });
      setVoice("idle");
      return;
    }
    lastTap.current = now;
    tapTimer.current = window.setTimeout(() => {
      tapTimer.current = null;
      playCue("listening");
      setVoice("listening");
      sendWs({ type: "listen" });
    }, 400);
  }

  /** Always listen to the sensor: the permission answer only decides which hint to show. */
  function applyMotionPermission(result: "granted" | "denied" | "unsupported") {
    const initial: MotionState = result === "granted" ? "waiting" : result;
    stopOrientation.current?.();
    stopOrientation.current = watchOrientation((sensor, screen, state) => {
      latestOrientation.current = { sensor, screen, motion: state };
      setMotion(state);
      setUpright((sensor + screen) % 360);
      sendOrientation();
    }, initial);
  }

  /** Second chance from the "Allow auto-rotate" button (must be a direct tap on iOS). */
  function enableMotion() {
    requestMotionPermission().then(applyMotionPermission);
  }

  function startSensors() {
    stopHeading.current?.();
    const offHeading = watchHeading((deg, acc, pitch, raw) => sendWs({ type: "heading", deg, acc, pitch, raw }));
    const offSteps = watchSteps((n) => sendWs({ type: "step", n })); // for "take me back to…"
    const offGps = watchGps((lat, lon, acc) => sendWs({ type: "gps", lat, lon, acc })); // outdoors
    const offFall = watchFall(() => sendWs({ type: "fall" }));                         // 3.11 emergency
    stopHeading.current = () => { offHeading(); offSteps(); offGps(); offFall(); };
  }

  /** 3.8: the one tap after an automatic restart: iOS only gives sound and the compass after a tap. */
  function regainAfterRestart() {
    setNeedsTap(false);
    unlockAudio();
    requestMotionPermission().then(applyMotionPermission);
    requestOrientationPermission().then(startSensors);
    phrase("camera_on", "Camera on. Say Yanwa, or tap the screen, to ask a question.");
  }

  async function start() {
    setPhase("starting");
    setError("");
    unlockAudio(); // iOS: sound is only allowed after a tap
    const motionPermission = requestMotionPermission(); // must be called inside the tap on iOS
    const orientationPermission = requestOrientationPermission(); // compass, same iOS permission
    try {
      openPhoneChannel();
      applyMotionPermission(await motionPermission);
      const cam = await navigator.mediaDevices.getUserMedia(CAMERA);
      media.current = cam;
      if (videoRef.current) videoRef.current.srcObject = cam;
      session.current = await publish(cam, "cam");
      unlockAudio(); // starting the mic can suspend iOS audio: wake it again
      orientationPermission.then(startSensors);
      const caps = (cam.getVideoTracks()[0]?.getCapabilities?.() ?? {}) as { torch?: boolean };
      setTorch(false); // the button is always shown: we only know if it works by trying
      sendWs({ type: "torch_caps", supported: !!caps.torch });
      setPhase("live");
      phrase("camera_on", "Camera on. Say Yanwa, or tap the screen, to ask a question.");
      preloadPhrases();
    } catch (e) {
      await stop(false);
      const msg = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
      setError(
        /NotAllowed|Permission/i.test(msg)
          ? "Camera or microphone permission was refused. Allow it in Safari settings and try again."
          : /^Error: 50[234]/.test(msg)
            ? "The streaming server (MediaMTX, window 1) isn't running on the laptop."
            : /NotFound|Overconstrained/i.test(msg)
              ? "No usable camera was found on this device."
              : `Could not start streaming (${msg}).`,
      );
      setPhase("error");
      phrase("stream_failed", "Could not start streaming.");
    }
  }

  async function stop(announce = true) {
    stopAll();
    stopHeading.current?.();
    stopHeading.current = null;
    setGuide(null);
    stopOrientation.current?.();
    stopOrientation.current = null;
    setMotion("waiting");
    setUpright(0);
    phoneWs.current?.close();
    phoneWs.current = null;
    await session.current?.close();
    session.current = null;
    media.current?.getTracks().forEach((t) => t.stop());
    media.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    await wakeLock.current?.release().catch(() => undefined);
    wakeLock.current = null;
    setSend(null);
    setVoice("idle");
    setExchange({});
    setPhase("idle");
    if (announce) {
      // 3.8.2: "Stopped. But don't forget: you'll never walk alone", over a little stomp-stomp-clap beat
      void playBeat(3);
      window.setTimeout(() => phrase("stopped", "Stopped. But don't forget: you'll never walk alone."), 1200);
    }
  }

  const live = phase === "live";
  const laptopSees = stream?.online ? `${stream.fps} fps` : "waiting…";

  const label =
    phase === "idle" ? "Tap anywhere to start" :
    phase === "starting" ? "Starting camera…" :
    phase === "live"
      ? speaking ? (guide ? `Guiding you to ${guide}` : "Speaking")
        : voice === "listening" ? "Listening…"
          : voice === "thinking" ? (queued > 0 ? `Thinking… ${queued} more after this` : "Thinking… (keep talking)")
            : guide ? `Guiding you to ${guide}`
              : voice === "followup" ? "I'm listening, just talk"
                : "Say “Yanwa…” or tap to ask"
      : "Tap to try again";

  return (
    <main className="phone" data-phase={phase} data-voice={live ? (speaking ? "speaking" : voice) : "off"}>
      <video ref={videoRef} className="phone-preview" autoPlay playsInline muted aria-hidden="true" />
      <audio ref={caretakerAudio} autoPlay playsInline aria-hidden="true" />
      {call && (
        <a className="phone-call" href={`tel:${call.number}`}
           onClick={() => {
             inCall.current = true;
             // 3.8: iOS often RELOADS the page after a call (it freed Safari's memory): remember to restart by itself
             try { localStorage.setItem("wol_resume", String(Date.now())); } catch { /* private mode */ }
             window.setTimeout(() => setCall(null), 500);
           }}
           aria-label={`Call ${call.name}`}>
          <span className="phone-call-icon" aria-hidden="true">📞</span>
          <span>Call {call.name}</span>
          <small>Tap anywhere · then confirm “Call”</small>
          <button className="phone-call-cancel" onClick={(e) => { e.preventDefault(); e.stopPropagation(); setCall(null); }}>
            Cancel
          </button>
        </a>
      )}
      {caretakerLive && <div className="phone-caretaker" role="status">🎙 Your caretaker is talking</div>}
      {needsTap && phase === "live" && (
        <button className="phone-resume" onClick={regainAfterRestart} aria-label="Call ended. Tap anywhere to turn Yanwa's voice back on">
          <span aria-hidden="true">🔊</span>
          <span>Call ended · tap anywhere</span>
          <small>Camera and microphone are back on. One tap turns the voice and the compass back on (iOS rule).</small>
        </button>
      )}
      {phase === "error" && (
        <button className="phone-resume" onClick={() => void start()} aria-label="Tap anywhere to resume Yanwa">
          <span aria-hidden="true">▶</span>
          <span>Tap anywhere to resume</span>
          <small>{error}</small>
        </button>
      )}

      <button
        className="phone-stage"
        onClick={() => (phase === "idle" || phase === "error" ? start() : live ? tapToAsk() : undefined)}
        aria-label={live ? `${label}. Tap to ask Yanwa a question.` : label}
        disabled={phase === "starting"}
      >
        <span className="phone-orb" aria-hidden="true">
          <span className="phone-orb-ring" />
          <svg className="phone-eye" viewBox="0 0 64 64" fill="none" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round">
            <path d="M4 32s10-18 28-18 28 18 28 18-10 18-28 18S4 32 4 32Z" />
            <circle cx="32" cy="32" r="8" />
          </svg>
        </span>
        <span className="phone-label">{label}</span>
        {error && <span className="phone-error" role="alert">{error}</span>}
      </button>

      {live && (exchange.question || exchange.answer) && (
        <section className="phone-exchange" aria-live="polite">
          {exchange.question && <p className="phone-q" dir="auto">“{exchange.question}”</p>}
          {exchange.answer && (
            <p className="phone-a" dir="auto" data-unsure={exchange.notSure ? "true" : undefined}>{exchange.answer}</p>
          )}
        </section>
      )}

      <section className="phone-status" aria-live="polite">
        <div className="pill" data-ok={serverConnected}>
          <span className="dot" /> Laptop {serverConnected ? "connected" : "not reachable"}
        </div>
        {live && (
          <div className="pill" data-ok={motion === "active"}>
            <span className="dot" />
            {motion === "active"
              ? `Auto-rotate on${upright ? ` · turned ${upright}°` : ""}`
              : motion === "waiting" && !motionSlow
                ? "Auto-rotate starting…"
                : "Auto-rotate off"}
          </div>
        )}
        {live && motion !== "active" && (motion !== "waiting" || motionSlow) && (
          <div className="phone-hint" role="alert">
            <button className="phone-hint-btn" onClick={enableMotion}>Allow auto-rotate</button>
            <span>
              If Safari doesn't ask: close this tab completely, open the link again, and tap
              <b> Allow</b> when it asks for <b>Motion &amp; Orientation</b>.
            </span>
          </div>
        )}
        {live && (
          <div className="phone-metrics">
            <div><b>{send?.fps ?? 0}</b><small>fps sent</small></div>
            <div>
              <b>{send?.width ? `${Math.min(send.width, send.height)}p` : "—"}</b>
              <small>{send ? (send.kbps / 1000).toFixed(1) : "0.0"} Mbps</small>
            </div>
            <div><b>{laptopSees}</b><small>AI receives</small></div>
          </div>
        )}
      </section>

      {live && (
        <div className="phone-actions">
          {torch !== null && (
            <button className="phone-torch" aria-pressed={torch} onClick={() => applyTorch(!torch)}>
              {torch ? "Light off" : "Light on"}
            </button>
          )}
          <button className="phone-stop" onClick={() => stop()}>
            Stop streaming
          </button>
        </div>
      )}
    </main>
  );
}
