import { useCallback, useEffect, useState } from "react";
import { play, type RtcSession } from "../lib/webrtc";
import type { ServerStatus } from "../lib/useServerStatus";
import { Toggle, fmtClock } from "./shared";

/** Plays the phone's stream over WebRTC (WHEP) and retries until it's available. */
export function useLiveVideo(videoRef: React.RefObject<HTMLVideoElement | null>) {
  const [connected, setConnected] = useState(false);
  useEffect(() => {
    let session: RtcSession | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let alive = true;

    const attempt = async () => {
      try {
        session = await play((ms) => {
          if (videoRef.current && videoRef.current.srcObject !== ms) videoRef.current.srcObject = ms;
        });
        // Small playback buffer (~120 ms) evens out Wi-Fi jitter.
        for (const r of session.pc.getReceivers()) {
          const rx = r as RTCRtpReceiver & { jitterBufferTarget?: number | null };
          if ("jitterBufferTarget" in rx) rx.jitterBufferTarget = 120;
        }
        session.pc.onconnectionstatechange = () => {
          const st = session?.pc.connectionState;
          if (st === "connected") setConnected(true);
          if (st === "failed" || st === "disconnected" || st === "closed") {
            setConnected(false);
            session?.close();
            session = null;
            if (alive) timer = setTimeout(attempt, 2000);
          }
        };
      } catch {
        setConnected(false);
        if (alive) timer = setTimeout(attempt, 3000); // phone not streaming yet
      }
    };
    attempt();
    return () => {
      alive = false;
      clearTimeout(timer);
      session?.close();
    };
  }, [videoRef]);
  return connected;
}

type LastQA = { key: string; question: string; answer: string; lang: string; confidence: number; not_sure: boolean;
  timings?: Record<string, number>; live_url?: string | null; asked_at: number };

const STATE_TEXT: Record<string, string> = {
  idle: "Waiting for “Yanwa”", listening: "Listening…", thinking: "Thinking…", speaking: "Speaking", followup: "Listening…",
};

export default function LiveView({
  status,
  liveVideo,
  videoRef,
  onOpenFrame,
}: {
  status: ServerStatus;
  liveVideo: boolean;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  onOpenFrame: (id: number) => void;
}) {
  const { stream: s, orientation, pipeline: p, voice: v } = status;
  const online = !!s?.online;
  const rotation = orientation ? (orientation.sensor + orientation.screen) % 360 : 0;

  // segmentation drawn over the live video (every pixel labelled: floor, wall, door, person…)
  const [showSeg, setShowSeg] = useState(false);
  const [segTick, setSegTick] = useState(0);
  const [segErr, setSegErr] = useState(false);
  useEffect(() => {
    if (!showSeg) return;
    const id = window.setInterval(() => setSegTick((t) => t + 1), 700);
    return () => window.clearInterval(id);
  }, [showSeg]);

  // the latest question and answer, shown beside the video
  const [last, setLast] = useState<LastQA | null>(null);
  const loadLast = useCallback(async () => {
    const r = await fetch("/api/qa?limit=1").then((x) => x.json()).catch(() => null);
    if (r?.items?.length) setLast(r.items[0]);
  }, []);
  useEffect(() => {
    void loadLast();
    const id = window.setInterval(loadLast, 2500);
    return () => window.clearInterval(id);
  }, [loadLast]);

  const setMode = (body: Record<string, boolean>) =>
    fetch("/api/modes", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

  const state = v?.state ?? "idle";
  const current = v?.current?.question;

  return (
    <section className="live">
      <article className="panel live-video">
        <div className="video-wrap">
          <video ref={videoRef} autoPlay playsInline muted controls={false} data-rot={rotation}
                 style={{ ["--rot" as string]: `${rotation}deg` }} />
          {showSeg && (
            <img className="seg-overlay" alt="Segmentation of the live view" src={`/api/segmentation.jpg?t=${segTick}`}
                 onError={() => setSegErr(true)} onLoad={() => setSegErr(false)} />
          )}
          {showSeg && segErr && <div className="seg-note">Segmentation starts with the stream</div>}
          {!liveVideo && (
            <div className="video-empty">
              <span className="video-empty-icon" aria-hidden="true">◉</span>
              <p>Waiting for the phone</p>
              <small>Open <code>/phone</code> on the iPhone and tap the screen.</small>
            </div>
          )}
          <span className="live-badge" data-live={liveVideo}>{liveVideo ? "LIVE" : "OFF"}</span>
          {v?.door && (
            <span className="float-chip" data-tone={v.door.state === "closed" ? "warn" : "ok"}>
              Door ahead · {v.door.state}{v.door.distance != null ? ` · ${v.door.distance.toFixed(1)} m` : ""}
            </span>
          )}
        </div>
        <div className="live-bar">
          <span className="muted">{online ? `${s!.fps} fps · ${s!.width}×${s!.height} · ${s!.behind_ms ?? 0} ms behind` : "no stream"}</span>
          <div className="live-controls">
            <Toggle on={showSeg} label="Segmentation" hint="Colour every pixel by what it is (SegFormer)"
                    onChange={(x) => { setShowSeg(x); setSegErr(false); }} />
            <Toggle on={!!v?.live_mode} label="Live description" hint="Yanwa describes what's new by itself"
                    onChange={(x) => void setMode({ live: x })} />
            <Toggle on={!!v?.offline} label="Offline" hint="Everything on the laptop: local model, phone voice"
                    onChange={(x) => void setMode({ offline: x })} />
          </div>
        </div>
      </article>

      <aside className="live-side">
        <article className="panel now" data-state={state}>
          <div className="now-head">
            <span className="orb" data-state={state} aria-hidden="true"><i /><i /><i /></span>
            <div>
              <b>{STATE_TEXT[state] ?? state}</b>
              <div className="level" aria-hidden="true"><span style={{ width: `${Math.round((v?.level ?? 0) * 100)}%` }} /></div>
            </div>
          </div>
          {current ? (
            <p className="now-q" dir="auto">“{current}”</p>
          ) : last ? (
            <div className="now-last">
              <p className="now-q" dir="auto">“{last.question}”</p>
              <p className="now-a" dir="auto">{last.answer}</p>
              <span className="muted small">
                {fmtClock(last.asked_at)} · {Math.round((last.confidence ?? 0) * 100)}% sure
                {last.timings?.total_ms ? ` · ${(last.timings.total_ms / 1000).toFixed(1)} s` : ""}
              </span>
            </div>
          ) : (
            <p className="muted">Say “Yanwa, what's in front of me?” or tap the phone.</p>
          )}
          <div className="now-tags">
            {v?.guide?.target && <span className="tag tag-on">Guiding to {v.guide.target}</span>}
            {v?.watch && <span className="tag tag-on">Watching for {v.watch.label}</span>}
            {v?.live_mode && <span className="tag tag-on">Live description</span>}
            {v?.offline && <span className="tag">Offline</span>}
            {!!v?.queued && <span className="tag">{v.queued} waiting</span>}
          </div>
        </article>

        <article className="panel memory">
          <div className="panel-head">
            <h2>Memory</h2>
            <a className="link" href="#timeline">Timeline →</a>
          </div>
          <div className="mini-stats">
            <div><b>{p?.analyzed ?? 0}</b><span>examined</span></div>
            <div><b>{p?.kept ?? 0}</b><span>kept</span></div>
            <div><b>{p?.faces_blurred ?? 0}</b><span>faces blurred</span></div>
          </div>
          <div className="film-grid">
            {(p?.recent ?? []).length === 0 && <p className="muted small">Kept frames appear here.</p>}
            {(p?.recent ?? []).slice(0, 6).map((d) => (
              <button key={d.id} className="film" onClick={() => d.id && onOpenFrame(d.id)} title={d.caption || d.reason}>
                <img src={d.thumb} alt={`Kept frame ${d.id}`} loading="lazy" />
                <time>{fmtClock(d.ts)}</time>
              </button>
            ))}
          </div>
        </article>
      </aside>
    </section>
  );
}
