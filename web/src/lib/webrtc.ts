/**
 * Minimal WHIP (publish) and WHEP (play) clients for MediaMTX.
 *
 * WHIP/WHEP are the standard "one HTTP POST" ways to start a WebRTC session:
 * the browser POSTs its SDP offer, the server answers with its SDP. No custom
 * signaling server is needed. All requests go through the Vite proxy at /mtx.
 */

export type RtcSession = {
  pc: RTCPeerConnection;
  close: () => Promise<void>;
};

const MTX = "/mtx";

/** Wait until the browser has gathered its network candidates (LAN only, so this is fast). */
function waitForIceGathering(pc: RTCPeerConnection, timeoutMs = 1500): Promise<void> {
  if (pc.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(done, timeoutMs);
    function done() {
      clearTimeout(timer);
      pc.removeEventListener("icegatheringstatechange", check);
      resolve();
    }
    function check() {
      if (pc.iceGatheringState === "complete") done();
    }
    pc.addEventListener("icegatheringstatechange", check);
  });
}

/** MediaMTX returns a session URL in the Location header; map it back through our proxy. */
function sessionUrl(location: string | null): string | null {
  if (!location) return null;
  if (location.startsWith("http")) return MTX + new URL(location).pathname;
  if (location.startsWith("/")) return MTX + location;
  return null;
}

async function negotiate(pc: RTCPeerConnection, endpoint: string): Promise<string | null> {
  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);
  await waitForIceGathering(pc);

  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/sdp" },
    body: pc.localDescription!.sdp,
  });
  if (res.status !== 201) {
    const text = await res.text().catch(() => "");
    throw new Error(`${res.status} ${text || res.statusText}`.trim());
  }
  await pc.setRemoteDescription({ type: "answer", sdp: await res.text() });
  return sessionUrl(res.headers.get("Location"));
}

function makeClose(pc: RTCPeerConnection, url: string | null) {
  return async () => {
    pc.close();
    if (url) await fetch(url, { method: "DELETE" }).catch(() => undefined);
  };
}

/** Send the phone's camera + microphone to MediaMTX (path "cam"). */
export async function publish(stream: MediaStream, path = "cam"): Promise<RtcSession> {
  const pc = new RTCPeerConnection({ bundlePolicy: "max-bundle" });
  for (const track of stream.getTracks()) {
    // Signs and labels need detail more than smooth motion: ask the encoder to keep
    // resolution and drop frame rate first when the network is tight.
    if (track.kind === "video") track.contentHint = "detail";
    pc.addTransceiver(track, { direction: "sendonly", streams: [stream] });
  }
  try {
    const url = await negotiate(pc, `${MTX}/${path}/whip`);
    for (const sender of pc.getSenders()) {
      if (sender.track?.kind !== "video") continue;
      try {
        const params = sender.getParameters();
        params.degradationPreference = "maintain-resolution";
        if (params.encodings?.[0]) params.encodings[0].maxBitrate = 6_000_000; // ~720p at 60 fps
          params.encodings[0].maxFramerate = 60;
        await sender.setParameters(params);
      } catch {
        /* older browsers: keep defaults */
      }
    }
    return { pc, close: makeClose(pc, url) };
  } catch (e) {
    pc.close();
    throw e;
  }
}

/** Receive the live stream from MediaMTX (used by the dashboard). */
export async function play(
  onStream: (stream: MediaStream) => void,
  path = "cam",
): Promise<RtcSession> {
  const pc = new RTCPeerConnection();
  pc.addTransceiver("video", { direction: "recvonly" });
  pc.addTransceiver("audio", { direction: "recvonly" });
  const media = new MediaStream();
  pc.ontrack = (e) => {
    media.addTrack(e.track);
    onStream(media);
  };
  try {
    const url = await negotiate(pc, `${MTX}/${path}/whep`);
    return { pc, close: makeClose(pc, url) };
  } catch (e) {
    pc.close();
    throw e;
  }
}

/** Outgoing video stats (frames per second, bitrate) — shown on the phone screen. */
export async function readSendStats(
  pc: RTCPeerConnection,
  prev: { bytes: number; ts: number } | null,
): Promise<{ fps: number; kbps: number; width: number; height: number; sample: { bytes: number; ts: number } } | null> {
  const report = await pc.getStats();
  let out: RTCOutboundRtpStreamStats | undefined;
  report.forEach((s) => {
    if (s.type === "outbound-rtp" && (s as RTCOutboundRtpStreamStats).kind === "video") out = s as RTCOutboundRtpStreamStats;
  });
  if (!out) return null;
  const bytes = out.bytesSent ?? 0;
  const ts = out.timestamp;
  const kbps = prev && ts > prev.ts ? ((bytes - prev.bytes) * 8) / (ts - prev.ts) : 0;
  return {
    fps: Math.round(out.framesPerSecond ?? 0),
    kbps: Math.round(kbps),
    width: out.frameWidth ?? 0,
    height: out.frameHeight ?? 0,
    sample: { bytes, ts },
  };
}
