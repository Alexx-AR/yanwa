import { useCallback, useEffect, useState } from "react";

/**
 * 3.9 — Test results (brief deliverable: "Speed, search quality, answer accuracy and feedback").
 * Speed comes from every real question; search quality from an automatic pooled test judged by the vision model;
 * accuracy from the ✓ / ≈ / ✗ buttons under each answer on the Yanwa · Q&A tab.
 */
type Stat = { n: number; median?: number; p90?: number; min?: number; max?: number };
type Acc = { n: number; correct: number; partly: number; wrong: number; accuracy: number | null };
type SearchRow = { p_at_5: number | null; mrr: number | null; recall_pooled: number | null; median_ms: number | null };
type Tests = {
  speed: {
    questions: number;
    answer: Record<string, Stat>;
    by_model_total_ms: Record<string, Stat>;
    image_pipeline_avg_ms: Record<string, number>;
    live_map: Record<string, number>;
    stream: { fps?: number; behind_ms?: number; skipped_to_catch_up?: number };
  };
  search: { at: number; concepts: string[]; frames_in_db: number; summary: Record<string, Record<string, SearchRow>> } | null;
  answers: { all: Acc; when_confident: Acc; when_not_sure: Acc; by_language: Record<string, Acc>;
    by_confidence: Record<string, Acc>; notes: string[] };
  search_job: { running: boolean; progress: string; error: string | null };
};

const STEP: [string, string][] = [
  ["speech_to_text_ms", "Speech → text"], ["model_ms", "Vision-language model"],
  ["first_sentence_ms", "First sentence heard"], ["voice_ms", "Voice (text → speech)"], ["total_ms", "Total"],
];
const LANG: Record<string, string> = { en: "English", fr: "French", ar: "Arabic", es: "Spanish", de: "German", ru: "Russian" };
const pct = (v: number | null | undefined) => (v == null ? "–" : `${Math.round(v * 100)} %`);
const ms = (v: number | undefined) => (v == null ? "–" : `${Math.round(v)} ms`);

export default function TestsView({ active }: { active: boolean }) {
  const [t, setT] = useState<Tests | null>(null);
  const [err, setErr] = useState("");
  const load = useCallback(async () => {
    try {
      const r = await fetch("/api/tests");
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      setT(await r.json());
      setErr("");
    } catch (e) {
      setErr(String(e));
    }
  }, []);
  useEffect(() => {
    if (!active) return;
    void load();
    const id = window.setInterval(load, t?.search_job.running ? 2000 : 8000);
    return () => window.clearInterval(id);
  }, [active, load, t?.search_job.running]);

  const runSearch = async () => {
    await fetch("/api/tests/search", { method: "POST" }).catch(() => undefined);
    void load();
  };

  if (!t) return <section className="card"><p className="muted">{err ? `Can't load the test results (${err}).` : "Loading…"}</p></section>;
  const a = t.answers;
  return (
    <section className="tests">
      <article className="card">
        <div className="card-head">
          <h2>1 · Speed</h2>
          <span className="muted small">{t.speed.questions} real questions · median and p90 (9 out of 10 faster than)</span>
        </div>
        <table className="tbl">
          <thead><tr><th>Step</th><th>median</th><th>p90</th><th>n</th></tr></thead>
          <tbody>
            {STEP.map(([k, label]) => {
              const s = t.speed.answer[k] ?? { n: 0 };
              return <tr key={k} data-total={k === "total_ms" || undefined}><td>{label}</td><td>{ms(s.median)}</td><td>{ms(s.p90)}</td><td>{s.n}</td></tr>;
            })}
          </tbody>
        </table>
        <div className="tests-row">
          <table className="tbl">
            <thead><tr><th>Answered by</th><th>median total</th><th>n</th></tr></thead>
            <tbody>
              {Object.entries(t.speed.by_model_total_ms).map(([m, s]) => (
                <tr key={m}><td>{m}</td><td>{ms(s.median)}</td><td>{s.n}</td></tr>
              ))}
            </tbody>
          </table>
          <table className="tbl">
            <thead><tr><th>Image processing</th><th>average</th></tr></thead>
            <tbody>
              {Object.entries(t.speed.image_pipeline_avg_ms ?? {}).map(([k, v]) => <tr key={k}><td>{k} (per kept frame)</td><td>{ms(v)}</td></tr>)}
              <tr><td>live detector</td><td>{ms(t.speed.live_map.detector_ms)}</td></tr>
              <tr><td>depth (Depth Anything V2)</td><td>{ms(t.speed.live_map.depth_ms)}</td></tr>
              <tr><td>segmentation (SegFormer-B0)</td><td>{ms(t.speed.live_map.segmentation_ms)}</td></tr>
              {t.speed.stream.fps != null && <tr><td>video received</td><td>{t.speed.stream.fps} fps</td></tr>}
            </tbody>
          </table>
        </div>
      </article>

      <article className="card">
        <div className="card-head">
          <h2>2 · Search quality</h2>
          <div className="card-actions">
            <button className="btn" onClick={runSearch} disabled={t.search_job.running}>
              {t.search_job.running ? `Running… ${t.search_job.progress}` : t.search ? "Run again" : "Run search test"}
            </button>
          </div>
        </div>
        {t.search_job.error && <p className="muted small">⚠ {t.search_job.error}</p>}
        {t.search ? (
          <>
            <p className="muted small">
              Objects found in the {t.search.frames_in_db} stored frames ({t.search.concepts.join(", ")}), asked in English,
              French and Arabic. The top 5 of every method are pooled and judged by gpt-4.1-mini ("does this picture show a …?").
              Run {new Date(t.search.at * 1000).toLocaleString()}.
            </p>
            <table className="tbl">
              <thead><tr><th>Method</th><th>Language</th><th>Precision@5</th><th>MRR</th><th>Recall@5 (pooled)</th><th>time</th></tr></thead>
              <tbody>
                {Object.entries(t.search.summary).flatMap(([method, byLang]) =>
                  Object.entries(byLang).map(([lang, s]) => (
                    <tr key={method + lang}>
                      <td>{method === "literal" ? "Literal (OCR / labels)" : method === "meaning" ? "Meaning (CLIP)" : "Hybrid (RRF)"}</td>
                      <td>{LANG[lang] ?? lang}</td><td>{pct(s.p_at_5)}</td><td>{s.mrr ?? "–"}</td><td>{pct(s.recall_pooled)}</td>
                      <td>{s.median_ms != null ? `${Math.round(s.median_ms)} ms` : "–"}</td>
                    </tr>
                  )))}
              </tbody>
            </table>
          </>
        ) : (
          <p className="muted">Not run yet. Stream for a few minutes first (it needs stored frames), then press the button (~1 min, ≈ $0.01).</p>
        )}
      </article>

      <article className="card">
        <div className="card-head">
          <h2>3 · Answer accuracy and feedback</h2>
          <span className="muted small">rate answers with ✓ / ≈ / ✗ on the Conversations tab</span>
        </div>
        {a.all.n ? (
          <>
            <p className="tests-big"><b>{pct(a.all.accuracy)}</b> correct · {a.all.n} rated ({a.all.correct} ✓, {a.all.partly} ≈, {a.all.wrong} ✗)</p>
            <div className="tests-row">
              <table className="tbl">
                <thead><tr><th>Group</th><th>n</th><th>accuracy</th></tr></thead>
                <tbody>
                  <tr><td>Confident answers</td><td>{a.when_confident.n}</td><td>{pct(a.when_confident.accuracy)}</td></tr>
                  <tr><td>“I'm not sure” answers</td><td>{a.when_not_sure.n}</td><td>{pct(a.when_not_sure.accuracy)}</td></tr>
                  {Object.entries(a.by_language).map(([l, s]) => <tr key={l}><td>{LANG[l] ?? l}</td><td>{s.n}</td><td>{pct(s.accuracy)}</td></tr>)}
                </tbody>
              </table>
              <table className="tbl">
                <thead><tr><th>Confidence</th><th>n</th><th>accuracy</th></tr></thead>
                <tbody>
                  {Object.entries(a.by_confidence).map(([k, s]) => <tr key={k}><td>{k}</td><td>{s.n}</td><td>{pct(s.accuracy)}</td></tr>)}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <p className="muted">No answers rated yet.</p>
        )}
      </article>

      <article className="card">
        <div className="card-head">
          <h2>Try it</h2>
          <span className="muted small">these also happen by themselves</span>
        </div>
        <div className="card-actions">
          <button className="btn" onClick={() => fetch(`/api/banter/${Math.random() < 0.5 ? "lfc" : "mufc"}`, { method: "POST" })}>Football banter</button>
          <button className="btn" onClick={() => fetch("/api/sos/test-fall", { method: "POST" })}>Simulate a fall</button>
          <button className="btn" onClick={() => fetch("/api/sos/test", { method: "POST" })}>Test emergency alert</button>
        </div>
      </article>

      <p><a className="btn" href="/api/tests/report.md" download>Download the test results (Markdown)</a></p>
    </section>
  );
}
