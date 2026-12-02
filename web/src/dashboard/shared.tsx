import type { ReactNode } from "react";

export const ENHANCE_LABEL: Record<string, string> = {
  denoise: "Denoised",
  brighten: "Brightened",
  "contrast stretch": "Contrast stretched",
  sharpen: "Sharpened",
};

export function fmtClock(epochSeconds: number) {
  return new Date(epochSeconds * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}

export function fmtBytes(n?: number) {
  if (!n) return "0 MB";
  return n > 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${(n / 1e6).toFixed(1)} MB`;
}

export function fmtCountdown(secondsLeft: number) {
  if (secondsLeft <= 0) return "deleting now";
  const m = Math.floor(secondsLeft / 60);
  return m >= 1 ? `deletes in ${m} min` : `deletes in ${Math.ceil(secondsLeft)} s`;
}

export function Stat({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: string; tone?: "ok" | "warn" | "bad" }) {
  return (
    <div className="stat" data-tone={tone}>
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}</span>
      {hint && <span className="stat-hint">{hint}</span>}
    </div>
  );
}

export function Chip({ children, tone }: { children: ReactNode; tone?: "signal" | "ok" | "warn" | "bad" | "muted" }) {
  return <span className="chip" data-tone={tone}>{children}</span>;
}

export function Pipeline({ steps }: { steps: { name: string; sub: string; on: boolean }[] }) {
  return (
    <ol className="pipeline" aria-label="How Yanwa works, live">
      {steps.map((s, i) => (
        <li key={s.name} data-on={s.on} title={s.sub} tabIndex={0}>
          <span className="pipe-dot" />
          <span className="pipe-name">{s.name}</span>
          <span className="pipe-sub">{s.sub}</span>
          {i < steps.length - 1 && <span className="pipe-link" data-on={s.on && steps[i + 1].on} aria-hidden="true"><i /></span>}
        </li>
      ))}
    </ol>
  );
}

/** A labelled on/off switch (interactive controls on the dashboard). */
export function Toggle({ on, label, hint, onChange }: { on: boolean; label: string; hint?: string; onChange: (v: boolean) => void }) {
  return (
    <button type="button" className="toggle" role="switch" aria-checked={on} onClick={() => onChange(!on)} title={hint}>
      <span className="toggle-track"><span className="toggle-knob" /></span>
      <span className="toggle-label">{label}</span>
    </button>
  );
}
