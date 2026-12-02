import { useEffect, useRef, useState } from "react";
import { useServerStatus } from "../lib/useServerStatus";
import LiveView, { useLiveVideo } from "../dashboard/LiveView";
import TimelineView from "../dashboard/TimelineView";
import FrameModal from "../dashboard/FrameModal";
import SearchView from "../dashboard/SearchView";
import QAView from "../dashboard/QAView";
import CaretakerView from "../dashboard/CaretakerView";
import TestsView from "../dashboard/TestsView";
import SosBanner from "../dashboard/SosBanner";
import { Pipeline } from "../dashboard/shared";

type Tab = "live" | "timeline" | "search" | "yanwa" | "caretaker" | "tests";
const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: "live", label: "Live", icon: "◉" },
  { id: "timeline", label: "Timeline", icon: "▦" },
  { id: "search", label: "Search", icon: "⌕" },
  { id: "yanwa", label: "Conversations", icon: "❝" },
  { id: "caretaker", label: "Caretaker", icon: "♡" },
  { id: "tests", label: "Results", icon: "▲" },
];

function tabFromHash(): Tab {
  const h = location.hash.replace("#", "");
  return (TABS.find((t) => t.id === h)?.id ?? "live") as Tab;
}

export default function Dashboard() {
  const status = useServerStatus();
  const { serverConnected, stream, db, models, voice } = status;
  const [similarRequest, setSimilarRequest] = useState<{ id: number; nonce: number } | null>(null);
  const modelStates = Object.values(models?.status ?? {});
  const modelsReady = modelStates.length > 0 && modelStates.every((m) => m.startsWith("ready"));
  const videoRef = useRef<HTMLVideoElement>(null);
  const liveVideo = useLiveVideo(videoRef); // stays connected while you browse other tabs
  const [tab, setTab] = useState<Tab>(tabFromHash());
  const [openFrame, setOpenFrame] = useState<number | null>(null);
  const online = !!stream?.online;

  useEffect(() => {
    const onHash = () => setTab(tabFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const status4: { label: string; ok: boolean; detail: string }[] = [
    { label: "Phone", ok: online, detail: online ? `${stream!.width}×${stream!.height} · ${stream!.fps} fps` : "not streaming" },
    { label: "Server", ok: serverConnected, detail: serverConnected ? "connected" : "unreachable" },
    { label: "Database", ok: !!db?.available, detail: db?.available ? `${db.frames ?? 0} frames stored` : db?.error || "offline" },
    { label: "AI", ok: modelsReady, detail: Object.entries(models?.status ?? {}).map(([k, v]) => `${k}: ${v}`).join(" · ") || "loading" },
  ];

  return (
    <div className="dash">
      <header className="dash-header">
        <a className="brand" href="#live" aria-label="Yanwa">
          <span className="brand-mark" data-state={voice?.state ?? "idle"} aria-hidden="true" />
          <span>
            <span className="brand-name">Yanwa</span>
            <span className="brand-sub">sees · remembers · speaks</span>
          </span>
        </a>
        <nav className="tabs" role="tablist" aria-label="Dashboard sections">
          {TABS.map((t) => (
            <a key={t.id} href={`#${t.id}`} role="tab" aria-selected={tab === t.id} data-on={tab === t.id}>
              <span aria-hidden="true" className="tab-icon">{t.icon}</span>{t.label}
            </a>
          ))}
        </nav>
        <div className="health" aria-label="System status">
          {status4.map((s) => (
            <span key={s.label} className="health-dot" data-ok={s.ok} title={`${s.label}: ${s.detail}`}>
              <i />{s.label}
            </span>
          ))}
        </div>
      </header>

      <SosBanner sos={voice?.sos} />

      <Pipeline
        steps={[
          { name: "Phone", sub: "camera + microphone, WebRTC", on: online || liveVideo },
          { name: "Stream", sub: "MediaMTX: WebRTC in, RTSP to the server", on: online },
          { name: "Keep", sub: "sharp, new frames only · enhanced · faces blurred", on: online && (status.pipeline?.analyzed ?? 0) > 0 },
          { name: "Understand", sub: "text (OCR) · objects · meaning (CLIP) · description", on: modelsReady && (status.enricher?.done ?? 0) > 0 },
          { name: "Remember", sub: "PostgreSQL + pgvector", on: !!db?.available },
          { name: "Answer", sub: "speech → vision-language model → voice", on: !!voice?.phone_connected },
        ]}
      />

      <main className="dash-main">
        <div hidden={tab !== "live"}>
          <LiveView status={status} liveVideo={liveVideo} videoRef={videoRef} onOpenFrame={setOpenFrame} />
        </div>
        <div hidden={tab !== "timeline"}>
          <TimelineView db={db} active={tab === "timeline"} onOpenFrame={setOpenFrame} />
        </div>
        <div hidden={tab !== "yanwa"}>
          <QAView voice={voice} active={tab === "yanwa"} onOpenFrame={setOpenFrame} />
        </div>
        <div hidden={tab !== "caretaker"}>
          <CaretakerView videoRef={videoRef} />
        </div>
        <div hidden={tab !== "tests"}>
          <TestsView active={tab === "tests"} />
        </div>
        <div hidden={tab !== "search"}>
          <SearchView models={models} similarRequest={similarRequest} onOpenFrame={setOpenFrame} />
        </div>
      </main>

      {openFrame !== null && (
        <FrameModal
          id={openFrame}
          onClose={() => setOpenFrame(null)}
          onFindSimilar={(id) => {
            setOpenFrame(null);
            setSimilarRequest({ id, nonce: Date.now() });
            location.hash = "#search";
          }}
        />
      )}
    </div>
  );
}
