import { useEffect, useState } from "react";

export type StreamStatus = {
  online: boolean;
  fps: number;
  width: number;
  height: number;
  frames_received: number;
  sharpness: number;
  brightness: number;
  contrast: number;
  last_frame_age_ms: number;
  connected_since: number;
  rotation: number;
  behind_ms?: number;
  skipped_to_catch_up?: number;
};

export type Orientation = { sensor: number; screen: number; motion: string };

export type Decision = {
  ts: number;
  reason: string;
  kept: boolean;
  id?: number;
  thumb?: string;
  enhancements?: string[];
  faces_blurred?: number;
  objects?: string[];
  text?: string;
  caption?: string;
};

export type VoiceStatus = {
  state: "idle" | "listening" | "followup" | "thinking" | "speaking";
  stt: string;
  vad: string;
  tts: string;
  heard: number;
  ignored: number;
  stt_ms: number;
  speaking_now: boolean;
  level: number;
  phone_connected: boolean;
  tts_error: string | null;
  brain: { chain: string[]; status: string; last: { model: string; ms: number; confidence: number } | null };
  queued: number;
  guide: { status: string; target: string | null; stage?: string | null; legs_left?: number;
    last: { leg?: string; mode?: string; visible?: boolean; fps?: number } };
  compass: { heading: number | null; accuracy: number | null };
  torch: boolean | null;
  azure_stt?: string;
  voice_lock?: string;
  last?: { decision?: string; lang?: string; engine?: string; ms?: number; at?: number };
  steps?: { steps: number; x: number; y: number };
  livemap?: { objects: number; in_view: string[]; ms: number;
    route?: { doors_passed: number; approaching_door: boolean; gps: string } };
  lebanese_voice?: string;
  offline?: boolean;
  watch?: { kind: string; label: string; for_s: number } | null;
  sos?: { phase: string; reason: string; ago_s: number; acked: boolean; map?: string; gps?: number[] | null } | null;
  live_mode?: boolean;
  door?: { state: string; distance: number | null; inside_m?: number; frame_m?: number; door_pixels?: number } | null;
  usage?: { today_usd: number; daily_limit_usd: number; over_budget: boolean; total_usd: number; calls_today: number;
    by_model_today: Record<string, number>; free_tiers_this_month: Record<string, string> };
  current: { question: string; lang: string; source: string; state: string; answer?: string } | null;
};

export type DescriberStats = {
  model: string;
  status: string;
  done: number;
  queue: number;
  skipped: number;
  avg_ms: number;
  last: { id: number; caption: string; tags: string[]; ms: number } | null;
};

export type Models = {
  device: string;
  status: Record<string, string>;
  load_seconds: Record<string, number>;
  vocabulary_size: number;
};

export type EnricherStats = {
  done: number;
  queue: number;
  dropped: number;
  avg_ms: Record<string, number>;
  last: { id: number; text: string | null; objects: string[]; ms: number } | null;
};

export type Pipeline = {
  analyzed: number;
  kept: number;
  rejected: Record<string, number>;
  enhanced: Record<string, number>;
  faces_blurred: number;
  last_decision: Decision | null;
  analysis_fps: number;
  process_ms: number;
  face_detector: string;
  db: { available: boolean; error: string };
  recent: Decision[];
};

export type DbStats = {
  available: boolean;
  error?: string;
  retention_minutes: number;
  frames?: number;
  enhanced?: number;
  enriched?: number;
  with_text?: number;
  described?: number;
  faces_blurred?: number;
  oldest?: number | null;
  db_bytes?: number;
};

export type ServerStatus = {
  serverConnected: boolean;
  stream: StreamStatus | null;
  orientation: Orientation | null;
  pipeline: Pipeline | null;
  db: DbStats | null;
  models: Models | null;
  enricher: EnricherStats | null;
  describer: DescriberStats | null;
  voice: VoiceStatus | null;
};

const EMPTY: ServerStatus = {
  serverConnected: false, stream: null, orientation: null, pipeline: null, db: null, models: null, enricher: null, describer: null, voice: null,
};

/** Live status pushed by the Python AI server over WebSocket (auto-reconnects). */
export function useServerStatus(): ServerStatus {
  const [state, setState] = useState<ServerStatus>(EMPTY);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let retry: ReturnType<typeof setTimeout> | undefined;
    let alive = true;

    const connect = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/ws/status`);
      ws.onopen = () => setState((s) => ({ ...s, serverConnected: true }));
      ws.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.type === "status")
          setState({
            serverConnected: true,
            stream: msg.stream,
            orientation: msg.orientation,
            pipeline: msg.pipeline,
            db: msg.db,
            models: msg.models,
            enricher: msg.enricher,
            describer: msg.describer,
            voice: msg.voice,
          });
      };
      ws.onclose = () => {
        setState(EMPTY);
        if (alive) retry = setTimeout(connect, 2000);
      };
      ws.onerror = () => ws?.close();
    };
    connect();

    return () => {
      alive = false;
      clearTimeout(retry);
      ws?.close();
    };
  }, []);

  return state;
}
