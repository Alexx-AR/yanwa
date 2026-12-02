import { useEffect, useRef, useState } from "react";
import type { Frame } from "./FrameModal";
import type { Models } from "../lib/useServerStatus";
import { Chip, fmtClock } from "./shared";

type Hit = Frame & { match?: string[]; similarity?: number; score?: number; distance?: number };
type TextResult = {
  query: string;
  results: Hit[];
  timings_ms: Record<string, number>;
  semantic_available: boolean;
  threshold: { cutoff: number; background_mean: number; background_sd: number; best: number } | null;
  counts: { literal: number; semantic: number };
};
type ImageResult = {
  histogram: Hit[];
  embedding: Hit[];
  timings_ms: Record<string, number>;
  semantic_available: boolean;
};
type State =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "text"; data: TextResult }
  | { kind: "image"; data: ImageResult; preview: string; label: string };

const EXAMPLES = ["exit sign", "مخرج", "porte", "puerta", "door", "laptop", "stairs", "keyboard"];

function totalMs(t: Record<string, number>) {
  return Math.round(Object.values(t).reduce((a, b) => a + b, 0));
}

function HitCard({ hit, onOpen, metric }: { hit: Hit; onOpen: (id: number) => void; metric: React.ReactNode }) {
  return (
    <button className="tl-card" onClick={() => onOpen(hit.id)}>
      <img src={hit.thumb} alt={`Frame ${hit.id}`} loading="lazy" />
      <span className="tl-meta">
        <span className="tl-row">
          <time>{fmtClock(hit.captured_at)}</time>
          <span className="small">{metric}</span>
        </span>
        {hit.caption && <span className="tl-caption">{hit.caption}</span>}
        {hit.ocr_text && <span className="hit-text" dir="auto">“{hit.ocr_text.slice(0, 60)}”</span>}
        <span className="chips">
          {(hit.objects ?? []).slice(0, 3).map((o, i) => <Chip key={i}>{o.label}</Chip>)}
        </span>
      </span>
    </button>
  );
}

export default function SearchView({
  models,
  similarRequest,
  onOpenFrame,
}: {
  models: Models | null;
  similarRequest: { id: number; nonce: number } | null;
  onOpenFrame: (id: number) => void;
}) {
  const [q, setQ] = useState("");
  const [state, setState] = useState<State>({ kind: "idle" });
  const fileRef = useRef<HTMLInputElement>(null);
  const aiReady = models?.status?.embedder?.startsWith("ready");

  async function runText(query: string) {
    if (!query.trim()) return;
    setQ(query);
    setState({ kind: "loading" });
    try {
      const r = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
      if (!r.ok) throw new Error((await r.json()).detail ?? r.statusText);
      setState({ kind: "text", data: await r.json() });
    } catch (e) {
      setState({ kind: "error", message: String(e) });
    }
  }

  async function runPhoto(file: File) {
    setState({ kind: "loading" });
    const body = new FormData();
    body.append("file", file);
    try {
      const r = await fetch("/api/search/image", { method: "POST", body });
      if (!r.ok) throw new Error((await r.json()).detail ?? r.statusText);
      setState({ kind: "image", data: await r.json(), preview: URL.createObjectURL(file), label: file.name });
    } catch (e) {
      setState({ kind: "error", message: String(e) });
    }
  }

  useEffect(() => {
    if (!similarRequest) return;
    (async () => {
      setState({ kind: "loading" });
      const [sim, frame] = await Promise.all([
        fetch(`/api/frames/${similarRequest.id}/similar`).then((r) => r.json()),
        fetch(`/api/frames/${similarRequest.id}`).then((r) => r.json()),
      ]).catch(() => [null, null]);
      if (!sim || !frame) return setState({ kind: "error", message: "Frame not found (it may have been deleted)." });
      setState({ kind: "image", data: sim, preview: frame.thumb, label: `Frame #${similarRequest.id}` });
    })();
  }, [similarRequest]);

  return (
    <section className="search">
      <div className="timeline-head">
        <div>
          <h2>Search the memory</h2>
          <p className="muted">
            Type in any language — it matches text the camera <b>read</b>, objects it <b>saw</b>, and the <b>meaning</b> of each
            frame. Or search with a photo.
          </p>
        </div>
      </div>

      <form className="search-bar" onSubmit={(e) => { e.preventDefault(); runText(q); }}>
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="e.g. exit sign · مخرج · porte · red door"
          aria-label="Search query"
          dir="auto"
        />
        <button className="btn btn-accent" type="submit">Search</button>
        <button className="btn" type="button" onClick={() => fileRef.current?.click()}>Search by photo</button>
        <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => e.target.files?.[0] && runPhoto(e.target.files[0])} />
      </form>

      <div className="chips">
        {EXAMPLES.map((ex) => (
          <button key={ex} className="chip chip-btn" onClick={() => runText(ex)} dir="auto">{ex}</button>
        ))}
        {!aiReady && <span className="muted small">AI meaning search: {models?.status?.embedder ?? "loading…"}</span>}
      </div>

      {state.kind === "loading" && <p className="muted">Searching…</p>}
      {state.kind === "error" && <p className="db-alert">{state.message}</p>}
      {state.kind === "idle" && (
        <div className="empty-state">
          <p>Ask the memory something.</p>
          <small className="muted">Results only include frames still stored (privacy: older ones are deleted).</small>
        </div>
      )}

      {state.kind === "text" && (
        <>
          <p className="muted small">
            {state.data.results.length} result{state.data.results.length === 1 ? "" : "s"} for “{state.data.query}” ·{" "}
            {state.data.counts.literal} by text/objects · {state.data.counts.semantic} by meaning · {totalMs(state.data.timings_ms)} ms
            {state.data.threshold && (
              <span title="A frame counts as a meaning match only if it stands out from all stored frames: similarity ≥ mean + 2 × spread">
                {" "}· meaning cut-off {Math.round(state.data.threshold.cutoff * 100)}% (typical frame{" "}
                {Math.round(state.data.threshold.background_mean * 100)}%, best {Math.round(state.data.threshold.best * 100)}%)
              </span>
            )}
          </p>
          {state.data.results.length === 0 && <div className="empty-state"><p>Nothing matched.</p></div>}
          <div className="tl-grid">
            {state.data.results.map((h) => (
              <HitCard
                key={h.id}
                hit={h}
                onOpen={onOpenFrame}
                metric={
                  <span className="chips">
                    {h.match?.includes("text") && <Chip tone="ok">text</Chip>}
                    {h.match?.includes("meaning") && <Chip tone="signal">meaning {Math.round((h.similarity ?? 0) * 100)}%</Chip>}
                  </span>
                }
              />
            ))}
          </div>
        </>
      )}

      {state.kind === "image" && (
        <>
          <div className="query-preview">
            <img src={state.preview} alt="Query" />
            <div>
              <b>Frames that look like: {state.label}</b>
              <p className="muted small">
                Two content-based retrieval methods, side by side · {totalMs(state.data.timings_ms)} ms total
              </p>
            </div>
          </div>
          <div className="compare">
            <div>
              <h3>AI embedding (CLIP)</h3>
              <p className="muted small">Same <b>things</b>, even under different colours or lighting.</p>
              {!state.data.semantic_available && <p className="muted">AI model not ready yet.</p>}
              <div className="tl-grid">
                {state.data.embedding.map((h) => (
                  <HitCard key={h.id} hit={h} onOpen={onOpenFrame} metric={`${Math.round((h.score ?? 0) * 100)}% similar`} />
                ))}
              </div>
            </div>
            <div>
              <h3>Colour histogram (Ch. 3)</h3>
              <p className="muted small">Same <b>colours</b> — classic QBIC-style search. Fast, but blind to meaning.</p>
              <div className="tl-grid">
                {state.data.histogram.map((h) => (
                  <HitCard key={h.id} hit={h} onOpen={onOpenFrame} metric={`distance ${(h.distance ?? 0).toFixed(2)}`} />
                ))}
              </div>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
