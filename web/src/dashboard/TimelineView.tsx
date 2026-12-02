import { useCallback, useEffect, useMemo, useState } from "react";
import type { Frame } from "./FrameModal";
import type { DbStats } from "../lib/useServerStatus";
import { ENHANCE_LABEL, fmtClock } from "./shared";

type Filter = "all" | "enhanced" | "faces";

/** Every stored frame, newest first, grouped by minute. Auto-refreshes while open. */
export default function TimelineView({ db, active, onOpenFrame }: { db: DbStats | null; active: boolean; onOpenFrame: (id: number) => void }) {
  const [frames, setFrames] = useState<Frame[]>([]);
  const [loading, setLoading] = useState(true);
  const [hasMore, setHasMore] = useState(true);
  const [filter, setFilter] = useState<Filter>("all");
  const [, setNow] = useState(Date.now() / 1000);

  const refresh = useCallback(async () => {
    const r = await fetch("/api/frames?limit=60").catch(() => null);
    if (!r?.ok) return setLoading(false);
    const data = await r.json();
    setFrames((old) => {
      // newest page + any older frames we already paged in (minus the deleted ones)
      const fresh: Frame[] = data.frames;
      const minFresh = fresh.length ? fresh[fresh.length - 1].id : Infinity;
      const keepOlder = old.filter((f) => f.id < minFresh && (!f.expires_at || f.expires_at > data.now));
      return [...fresh, ...keepOlder];
    });
    if (data.frames.length < 60) setHasMore(false);
    setLoading(false);
  }, []);

  useEffect(() => {
    if (!active) return;
    refresh();
    const id = setInterval(refresh, 3000);
    const tick = setInterval(() => setNow(Date.now() / 1000), 10000);
    return () => {
      clearInterval(id);
      clearInterval(tick);
    };
  }, [active, refresh]);

  async function loadOlder() {
    const oldest = frames[frames.length - 1];
    if (!oldest) return;
    const r = await fetch(`/api/frames?limit=60&before=${oldest.id}`);
    const data = await r.json();
    setFrames((f) => [...f, ...data.frames]);
    if (data.frames.length < 60) setHasMore(false);
  }

  const visible = frames.filter((f) =>
    filter === "enhanced" ? f.enhancements.length > 0 : filter === "faces" ? f.faces_blurred > 0 : true,
  );

  const groups = useMemo(() => {
    const out: { label: string; items: Frame[] }[] = [];
    for (const f of visible) {
      const label = new Date(f.captured_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
      const last = out[out.length - 1];
      if (last && last.label === label) last.items.push(f);
      else out.push({ label, items: [f] });
    }
    return out;
  }, [visible]);

  return (
    <section className="timeline">
      <div className="timeline-head">
        <div>
          <h2>Timeline</h2>
          <p className="muted">
            {db?.available
              ? `${db.frames ?? 0} frames kept · ${db.enhanced ?? 0} enhanced ✦ · ${db.faces_blurred ?? 0} faces blurred ◐ · deleted after ${db.retention_minutes ?? 30} min`
              : `Database offline (${db?.error || "connecting…"}) — start Docker Desktop, then run start-all again.`}
          </p>
        </div>
        <div className="segmented" role="tablist" aria-label="Filter frames">
          {(["all", "enhanced", "faces"] as Filter[]).map((k) => (
            <button key={k} role="tab" aria-selected={filter === k} data-on={filter === k} onClick={() => setFilter(k)}>
              {k === "all" ? "All" : k === "enhanced" ? "Enhanced" : "Faces blurred"}
            </button>
          ))}
        </div>
      </div>


      {loading && <p className="muted">Loading…</p>}
      {!loading && visible.length === 0 && (
        <div className="empty-state">
          <p>No stored frames yet.</p>
          <small className="muted">Start streaming from the phone — new scenes appear here within a second or two.</small>
        </div>
      )}

      {groups.map((g) => (
        <div key={g.label} className="tl-group">
          <h3 className="tl-time">{g.label}</h3>
          <div className="tl-grid">
            {g.items.map((f) => (
              <button key={f.id} className="tl-card" onClick={() => onOpenFrame(f.id)}>
                <img src={f.thumb} alt={`Frame ${f.id} at ${fmtClock(f.captured_at)}`} loading="lazy" />
                <span className="tl-badges">
                  {f.enhancements.length > 0 && <i title={f.enhancements.map((e) => ENHANCE_LABEL[e] ?? e).join(", ")}>✦</i>}
                  {f.faces_blurred > 0 && <i title={`${f.faces_blurred} face(s) blurred`}>◐</i>}
                </span>
                <span className="tl-meta">
                  <time>{fmtClock(f.captured_at)}</time>
                  {f.caption && <span className="tl-caption">{f.caption}</span>}
                </span>
              </button>
            ))}
          </div>
        </div>
      ))}

      {hasMore && frames.length >= 60 && (
        <button className="btn btn-wide" onClick={loadOlder}>Load older frames</button>
      )}
    </section>
  );
}
