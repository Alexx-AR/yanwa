import { useEffect, useState } from "react";
import { Chip, ENHANCE_LABEL, fmtClock, fmtCountdown } from "./shared";

export type Frame = {
  id: number;
  session_id: number | null;
  captured_at: number;
  expires_at: number | null;
  width: number;
  height: number;
  sharpness: number;
  brightness: number;
  contrast: number;
  noise: number;
  novelty: number;
  keep_reason: string;
  enhancements: string[];
  faces_blurred: number;
  ocr_text: string | null;
  ocr_conf: number | null;
  ocr_items: { text: string; conf: number; box: number[]; lang?: string }[];
  objects: { label: string; conf: number; box: number[] }[];
  enriched: boolean;
  described?: boolean;
  caption?: string | null;
  caption_tags?: string[];
  caption_model?: string | null;
  caption_ms?: number | null;
  lat: number | null;
  lon: number | null;
  pinned: boolean;
  image: string;
  thumb: string;
  original: string | null;
};

/** Full view of one stored frame, with a before/after switch for enhanced frames. */
function Boxes({ frame }: { frame: Frame }) {
  const pct = (v: number) => `${(v * 100).toFixed(2)}%`;
  return (
    <div className="boxes" aria-hidden="true">
      {frame.objects.map((o, i) => (
        <div key={`o${i}`} className="box box-obj" style={{ left: pct(o.box[0]), top: pct(o.box[1]), width: pct(o.box[2] - o.box[0]), height: pct(o.box[3] - o.box[1]) }}>
          <span>{o.label} {Math.round(o.conf * 100)}%</span>
        </div>
      ))}
      {frame.ocr_items.map((t, i) => (
        <div key={`t${i}`} className="box box-text" style={{ left: pct(t.box[0]), top: pct(t.box[1]), width: pct(t.box[2] - t.box[0]), height: pct(t.box[3] - t.box[1]) }}>
          <span>{t.text}</span>
        </div>
      ))}
    </div>
  );
}

export default function FrameModal({ id, onClose, onFindSimilar }: { id: number; onClose: () => void; onFindSimilar?: (id: number) => void }) {
  const [frame, setFrame] = useState<Frame | null>(null);
  const [view, setView] = useState<"outlines" | "seg" | "boxes" | "plain">("outlines");
  const showBoxes = view === "boxes";
  const [error, setError] = useState("");
  const [showOriginal, setShowOriginal] = useState(false);
  const [now, setNow] = useState(Date.now() / 1000);

  useEffect(() => {
    setFrame(null);
    setShowOriginal(false);
    fetch(`/api/frames/${id}`)
      .then(async (r) => (r.ok ? setFrame(await r.json()) : setError((await r.json()).detail ?? "Not found")))
      .catch(() => setError("Could not load this frame."));
  }, [id]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if (e.key === " " && frame?.original) {
        e.preventDefault();
        setShowOriginal((v) => !v);
      }
    };
    window.addEventListener("keydown", onKey);
    const t = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => {
      window.removeEventListener("keydown", onKey);
      clearInterval(t);
    };
  }, [onClose, frame]);

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label={`Frame ${id}`}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <button className="modal-close" onClick={onClose} aria-label="Close">×</button>
        {error && <p className="muted">{error}</p>}
        {frame && (
          <div className="modal-body">
            <div className="modal-image">
              <div className="overlay-wrap">
                <img
                  src={showOriginal && frame.original ? frame.original
                    : view === "outlines" ? `/api/frames/${frame.id}/outlines.jpg`
                    : view === "seg" ? `/api/frames/${frame.id}/segmentation.jpg` : frame.image}
                  alt={`Stored frame ${frame.id}`}
                  onError={(e) => { if (view === "outlines" || view === "seg") { (e.target as HTMLImageElement).src = frame.image; } }}
                />
                {showBoxes && <Boxes frame={frame} />}
              </div>
              {frame.original && (
                <div className="ba-toggle" role="group" aria-label="Before or after enhancement">
                  <button data-on={showOriginal} onClick={() => setShowOriginal(true)}>Before</button>
                  <button data-on={!showOriginal} onClick={() => setShowOriginal(false)}>After</button>
                </div>
              )}
            </div>
            <aside className="modal-meta">
              <h2>Frame #{frame.id}</h2>
              <p className="muted">
                {fmtClock(frame.captured_at)} · {frame.width}×{frame.height}
                {frame.expires_at ? ` · ${fmtCountdown(frame.expires_at - now)}` : " · pinned"}
              </p>

              <h3>Why it was kept</h3>
              <p>{frame.keep_reason}</p>

              <h3>Image processing</h3>
              <div className="chips">
                {frame.enhancements.length === 0 && <Chip tone="muted">No fix needed</Chip>}
                {frame.enhancements.map((e) => <Chip key={e} tone="signal">{ENHANCE_LABEL[e] ?? e}</Chip>)}
                {frame.faces_blurred > 0 && <Chip tone="ok">{frame.faces_blurred} face{frame.faces_blurred > 1 ? "s" : ""} blurred</Chip>}
              </div>
              {frame.original && <p className="muted small">Tip: press Space to flip before / after.</p>}

              <table className="meta-table">
                <tbody>
                  <tr><th>Sharpness</th><td>{frame.sharpness}</td><td className="muted">Laplacian variance</td></tr>
                  <tr><th>Brightness</th><td>{frame.brightness}</td><td className="muted">mean grey 0–255</td></tr>
                  <tr><th>Contrast</th><td>{frame.contrast}</td><td className="muted">grey std-dev</td></tr>
                  <tr><th>Noise</th><td>{frame.noise}</td><td className="muted">estimated σ</td></tr>
                  <tr><th>Novelty</th><td>{frame.novelty}</td><td className="muted">vs previous kept frame</td></tr>
                </tbody>
              </table>

              <h3>Description <span className="auto-badge">auto</span></h3>
              {frame.caption ? (
                <>
                  <p className="caption">{frame.caption}</p>
                  {(frame.caption_tags ?? []).length > 0 && (
                    <div className="chips">{frame.caption_tags!.map((t) => <Chip key={t}>{t}</Chip>)}</div>
                  )}
                  <p className="muted small">Written by {frame.caption_model} in {Math.round(frame.caption_ms ?? 0)} ms, on this laptop. Small models can be wrong; the answer model double-checks with the image.</p>
                </>
              ) : (
                <p className="muted">{frame.described ? "No description." : "Waiting for the describer (newest frames go first)…"}</p>
              )}
              <h3>Text read (OCR)</h3>
              {!frame.enriched && <p className="muted">Analysing…</p>}
              {frame.enriched && frame.ocr_items.length === 0 && <p className="muted">No readable text.</p>}
              {frame.ocr_items.length > 0 && (
                <ul className="ocr-list">
                  {frame.ocr_items.map((t, i) => (
                    <li key={i} dir="auto"><span>{t.text}</span><small className="muted">{t.lang === "ar" ? "AR" : "EN/FR/ES"} · {Math.round(t.conf * 100)}%</small></li>
                  ))}
                </ul>
              )}
              <h3>Objects (detector)</h3>
              <div className="chips">
                {frame.enriched && frame.objects.length === 0 && <span className="muted">None of the watched objects.</span>}
                {frame.objects.map((o, i) => <Chip key={i} tone="signal">{o.label} · {Math.round(o.conf * 100)}%</Chip>)}
              </div>
              <div className="modal-actions">
                <div className="ba-toggle" role="group" aria-label="What to draw on the picture">
                  <button className={`btn ${view === "outlines" ? "btn-accent" : ""}`} onClick={() => setView("outlines")}>Object outlines</button>
                  <button className={`btn ${view === "seg" ? "btn-accent" : ""}`} onClick={() => setView("seg")}>Whole scene</button>
                  <button className={`btn ${view === "boxes" ? "btn-accent" : ""}`} onClick={() => setView("boxes")}>Detector boxes</button>
                  <button className={`btn ${view === "plain" ? "btn-accent" : ""}`} onClick={() => setView("plain")}>Plain</button>
                </div>
                {onFindSimilar && <button className="btn btn-accent" onClick={() => onFindSimilar(frame.id)}>Find similar frames</button>}
              </div>
            </aside>
          </div>
        )}
      </div>
    </div>
  );
}
