import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import basicSsl from "@vitejs/plugin-basic-ssl";

// The web app is served over HTTPS because iPhone Safari only allows camera and
// microphone access on secure pages. Everything the browser needs goes through
// this one origin (port 5173), so there are no CORS or mixed-content problems:
//   /mtx/* -> MediaMTX WebRTC endpoints (WHIP publish / WHEP play)
//   /api/* -> Python AI server (REST)
//   /media/* -> stored frames (JPEG files served by the AI server)
//   /ws/*  -> Python AI server (WebSocket live status)
export default defineConfig({
  plugins: [react(), basicSsl()],
  server: {
    host: true, // listen on all network interfaces so the iPhone can connect
    port: 5173,
    strictPort: true,
    proxy: {
      "/mtx": {
        target: "http://127.0.0.1:8889",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/mtx/, ""),
      },
      "/api": { target: "http://127.0.0.1:8000", changeOrigin: true, xfwd: true }, // 3.8: real client IP for /api/logs
      "/media": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/ws": { target: "ws://127.0.0.1:8000", ws: true, changeOrigin: true },
    },
  },
});
