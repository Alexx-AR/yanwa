import { speak } from "./speak";
import { say } from "./voice";

/**
 * 3.7.1: the few sentences the phone says by itself ("Camera on…", "Connection lost") used the iPhone's
 * built-in robotic voice. They now come from the server in Yanwa's real voice and language
 * (/api/phrase/<name>.mp3, made once and cached). "Connection lost" is downloaded in advance, because when it
 * is needed the laptop can't be reached any more. The robotic voice is only the last fallback.
 */
const cached: Record<string, string> = {};

export function phrase(name: string, fallback: string) {
  const url = cached[name] ?? `/api/phrase/${name}.mp3`;
  try {
    say({ audioUrl: url, text: fallback, lang: "en-US", pan: 0 });
  } catch {
    speak(fallback);
  }
}

export function preloadPhrases() {
  for (const name of ["connection_lost", "stopped"]) {
    if (cached[name]) continue;
    fetch(`/api/phrase/${name}.mp3`)
      .then((r) => (r.ok ? r.blob() : Promise.reject()))
      .then((b) => { cached[name] = URL.createObjectURL(b); })
      .catch(() => undefined);
  }
}
