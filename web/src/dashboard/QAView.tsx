import { useCallback, useEffect, useState } from "react";
import type { VoiceStatus } from "../lib/useServerStatus";
import { Chip, fmtClock } from "./shared";

type Evidence = { label: string; kind: "live" | "memory"; frame_id: number | null; age_s: number; used?: boolean };
type QA = {
  id: number | null;
  key: string;
  asked_at: number;
  source: string;
  question: string;
  lang: string;
  answer: string;
  confidence: number;
  not_sure: boolean;
  safety_filtered: boolean;
  model: string;
  evidence: Evidence[];
  timings: Record<string, number>;
  error: string | null;
  audio_url: string | null;
  live_url: string | null;
  feedback?: number | null;
};

const LANG_LABEL: Record<string, string> = { en: "English", ar: "Arabic (Lebanese)", fr: "French", es: "Spanish" };
const STATE_LABEL: Record<string, string> = {
  idle: "Waiting for “Yanwa”", listening: "Listening…", followup: "Listening…",
  thinking: "Thinking…", speaking: "Speaking",
};
const EXAMPLES = ["What's in front of me?", "Where did I see the exit sign?", "شو مكتوب هون؟", "Qu'est-ce qu'il y a devant moi ?", "¿Dónde dejé mis llaves?"];

function ago(s: number) {
  return s < 60 ? `${Math.round(s)} s ago` : `${Math.floor(s / 60)} min ago`;
}

export default function QAView({ voice, active, onOpenFrame }: {
  voice: VoiceStatus | null;
  active: boolean;
  onOpenFrame: (id: number) => void;
}) {
  const [items, setItems] = useState<QA[]>([]);
  const [q, setQ] = useState("");
  const [lang, setLang] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [rated, setRated] = useState<Record<string, number>>({});   // 3.9: answer accuracy feedback
  const rate = async (it: QA, value: number) => {
    setRated((r) => ({ ...r, [it.key]: value }));
    await fetch(`/api/qa/${it.id}/feedback`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ value }),
    }).catch(() => undefined);
  };

  const load = useCallback(async () => {
    const r = await fetch("/api/qa?limit=30").then((x) => x.json()).catch(() => null);
    if (r) setItems(r.items);
  }, []);

  useEffect(() => {
    if (!active) return;
    load();
    const id = setInterval(load, 3000);
    return () => clearInterval(id);
  }, [active, load]);

  async function ask(text: string) {
    if (!text.trim() || busy) return;
    setBusy(true);
    setErr("");
    try {
      const r = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, lang: lang || null }),
      });
      const body = await r.json();
      if (!r.ok) throw new Error(body.detail ?? r.statusText);
      setQ("");
      await load();
    } catch (e) {
      setErr(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  }

  const v = voice;

  return (
    <section className="qa">
      <div className="qa-top">
        <div className="panel yanwa-card" data-state={v?.state ?? "idle"}>
          <div className="now-head">
            <span className="orb" data-state={v?.state ?? "idle"} aria-hidden="true"><i /><i /><i /></span>
            <div>
              <h2>{STATE_LABEL[v?.state ?? "idle"]}</h2>
              <div className="level" aria-hidden="true"><span style={{ width: `${Math.round((v?.level ?? 0) * 100)}%` }} /></div>
            </div>
          </div>
          {v?.current?.question && <p className="now-q" dir="auto">“{v.current.question}”</p>}
          <div className="now-tags">
            <span className={`tag ${v?.phone_connected ? "tag-on" : ""}`}>{v?.phone_connected ? "Phone connected" : "Phone not connected"}</span>
            <span className="tag">English · Lebanese · French · Spanish · German · Russian</span>
            {v?.usage && (
              <span className={`tag ${v.usage.over_budget ? "tag-bad" : ""}`}>
                Credit today ${v.usage.today_usd.toFixed(2)} / ${v.usage.daily_limit_usd.toFixed(2)}
              </span>
            )}
            {!!v?.queued && <span className="tag tag-on">{v.queued} waiting</span>}
          </div>
          {v?.tts_error && <p className="small qa-error">Voice problem: {v.tts_error}</p>}
          <details className="tech">
            <summary>Technical details</summary>
            <p className="muted small">
              Speech→text {v?.stt ?? "…"} · voice {v?.tts ?? "…"} · answer models {v?.brain.chain.join(" → ") || "…"} ·
              voice lock {v?.voice_lock ?? "…"} · Lebanese listening {v?.azure_stt ?? "…"} ·
              heard {v?.heard ?? 0}, not for Yanwa {v?.ignored ?? 0} (not stored)
              {v?.last?.decision ? ` · last: ${v.last.decision}` : ""}
            </p>
          </details>
        </div>

        <div className="card ask-card">
          <h3>Ask by typing</h3>
          <form className="search-bar" onSubmit={(e) => { e.preventDefault(); ask(q); }}>
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask Yanwa…" dir="auto" aria-label="Question" />
            <select value={lang} onChange={(e) => setLang(e.target.value)} aria-label="Answer language">
              <option value="">Auto</option>
              <option value="en">EN</option>
              <option value="ar">AR</option>
              <option value="fr">FR</option>
              <option value="es">ES</option>
              <option value="de">DE</option>
              <option value="ru">RU</option>
            </select>
            <button className="btn btn-accent" disabled={busy}>{busy ? "Thinking…" : "Ask"}</button>
          </form>
          <div className="chips">
            {EXAMPLES.map((ex) => (
              <button key={ex} className="chip chip-btn" dir="auto" onClick={() => ask(ex)} disabled={busy}>{ex}</button>
            ))}
          </div>
          {err && <p className="db-alert">{err}</p>}
        </div>
      </div>

      <h3 className="qa-title">Questions &amp; answers</h3>
      {items.length === 0 && (
        <div className="empty-state">
          <p>No questions yet.</p>
          <small className="muted">Say “Yanwa, what's in front of me?” on the phone, tap the phone screen, or type above.</small>
        </div>
      )}
      <div className="qa-list">
        {items.map((it) => (
          <article key={it.key} className="qa-item" data-unsure={it.not_sure || undefined}>
            <div className="qa-meta">
              <time>{fmtClock(it.asked_at)}</time>
              <Chip>{it.source}</Chip>
              <Chip>{LANG_LABEL[it.lang] ?? it.lang}</Chip>
              {it.not_sure && <Chip tone="warn">“I'm not sure”</Chip>}
              {it.safety_filtered && <Chip tone="warn">safety rule applied</Chip>}
            </div>
            <p className="qa-q" dir="auto">{it.question}</p>
            <p className="qa-a" dir="auto">{it.answer}</p>
            <div className="qa-conf" title="How well the images support the answer (rated by the model, capped when there's no evidence)">
              <span className="muted small">confidence</span>
              <div className="meter"><span style={{ width: `${Math.round((it.confidence ?? 0) * 100)}%` }} /></div>
              <b>{Math.round((it.confidence ?? 0) * 100)}%</b>
            </div>
            <div className="qa-evidence">
              {it.live_url && (
                <figure>
                  <img src={it.live_url} alt="Live view shown to the model" />
                  <figcaption>live view{it.evidence.find((e) => e.kind === "live")?.used ? " · used" : ""}</figcaption>
                </figure>
              )}
              {it.evidence.filter((e) => e.kind === "memory" && e.frame_id).map((e) => (
                <button key={e.label} className="chip chip-btn" data-used={e.used || undefined} onClick={() => onOpenFrame(e.frame_id!)}>
                  frame #{e.frame_id} · {ago(e.age_s)}{e.used ? " · used" : ""}
                </button>
              ))}
            </div>
            <p className="muted small">
              {it.timings?.total_ms != null ? `${(it.timings.total_ms / 1000).toFixed(1)} s` : ""}
              {it.model ? ` · ${it.model}` : ""}
            </p>
            {it.id != null && (
              <div className="qa-feedback" role="group" aria-label="Was this answer right? (test results)">
                <span className="muted small">Was it right?</span>
                {([[1, "✓ Correct"], [0, "≈ Partly"], [-1, "✗ Wrong"]] as const).map(([v, label]) => (
                  <button key={v} className={`btn btn-sm ${rated[it.key] === v || (rated[it.key] === undefined && it.feedback === v) ? "btn-accent" : "btn-ghost"}`}
                          onClick={() => rate(it, v)}>{label}</button>
                ))}
              </div>
            )}
            {it.audio_url && <audio controls preload="none" src={it.audio_url} />}
            {it.error && <p className="muted small">⚠ {it.error}</p>}
          </article>
        ))}
      </div>
    </section>
  );
}
