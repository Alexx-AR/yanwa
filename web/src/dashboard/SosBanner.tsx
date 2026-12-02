import { useEffect, useRef } from "react";

/**
 * 3.11 — emergency banner for the caretaker, on every tab: red, with an alarm sound until someone presses
 * "I'm on it" (then Yanwa tells the person). Shows why, how long ago, the GPS position (map link) and a link to
 * the live video.
 */
type Sos = { phase: string; reason: string; ago_s: number; acked: boolean; map?: string; gps?: number[] | null };

export default function SosBanner({ sos }: { sos: Sos | null | undefined }) {
  const ctx = useRef<AudioContext | null>(null);
  const alarming = !!sos && sos.phase === "alert" && !sos.acked;
  useEffect(() => {
    if (!alarming) return;
    const AC = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AC) return;
    ctx.current = ctx.current ?? new AC();
    const c = ctx.current;
    c.resume().catch(() => undefined);
    const beep = () => {
      for (const [f, at] of [[880, 0], [660, 0.25]] as const) {
        const o = c.createOscillator(), g = c.createGain();
        o.frequency.value = f;
        g.gain.setValueAtTime(0.25, c.currentTime + at);
        g.gain.exponentialRampToValueAtTime(0.001, c.currentTime + at + 0.22);
        o.connect(g).connect(c.destination);
        o.start(c.currentTime + at);
        o.stop(c.currentTime + at + 0.24);
      }
    };
    beep();
    const id = window.setInterval(beep, 1200);
    return () => window.clearInterval(id);
  }, [alarming]);

  if (!sos) return null;
  const post = (a: string) => fetch(`/api/sos/${a}`, { method: "POST" });
  return (
    <div className="sos-banner" role="alert" data-phase={sos.phase} data-acked={sos.acked || undefined}>
      <b>
        {sos.phase === "checking" ? "⚠ Possible fall — Yanwa is asking if he's OK"
          : sos.acked ? "🚨 Emergency — you're on it" : "🚨 EMERGENCY — he needs help"}
      </b>
      <span>{sos.reason} · {sos.ago_s} s ago</span>
      {sos.map ? <a href={sos.map} target="_blank" rel="noreferrer">📍 Open his location</a> : <span>📍 no GPS (indoors?)</span>}
      <a href="#live">📹 Live video</a>
      {sos.phase === "alert" && !sos.acked && <button className="btn btn-accent" onClick={() => post("ack")}>I'm on it</button>}
      <button className="btn btn-ghost" onClick={() => post("resolve")}>Resolved</button>
    </div>
  );
}
