import { useEffect, useRef, useState, type RefObject } from "react";
import { publish, type RtcSession } from "../lib/webrtc";

/**
 * 3.7 — the caretaker's tab.
 *  - Type a message: Yanwa reads it out on the phone, in the language it was written in
 *    (Lebanese typed in Arabizi is rewritten in Arabic letters first, so the voice sounds Lebanese).
 *  - Hold to talk: the laptop microphone goes to the phone through MediaMTX (path "caretaker");
 *    while it's held, Yanwa ignores what the phone hears (it's the caretaker's voice).
 *  - Listen: un-mutes the phone's live stream, so the caretaker hears the blind person's answer.
 *  - Contacts: the people "Yanwa, call …" can call.
 */
type Contact = { name: string; number: string; aliases: string[] };
type Face = { name: string; consent_at?: string; consent?: string };

export default function CaretakerView({ videoRef }: { videoRef: RefObject<HTMLVideoElement | null> }) {
  const [text, setText] = useState("");
  const [lang, setLang] = useState("auto");
  const [sender, setSender] = useState(() => localStorage.getItem("wol-caretaker") ?? "");
  const [sent, setSent] = useState<string | null>(null);
  const [talking, setTalking] = useState(false);
  const [listening, setListening] = useState(false);
  const [micErr, setMicErr] = useState<string | null>(null);
  const [contacts, setContacts] = useState<Contact[]>([]);
  const [form, setForm] = useState({ name: "", number: "", aliases: "" });
  const [faces, setFaces] = useState<{ status: string; people: Face[]; seen: string[]; open: boolean }>({ status: "…", people: [], seen: [], open: false });
  const session = useRef<RtcSession | null>(null);
  const micStream = useRef<MediaStream | null>(null);

  const loadContacts = () =>
    fetch("/api/contacts").then((r) => r.json()).then((d) => setContacts(d.contacts ?? [])).catch(() => undefined);
  useEffect(() => { void loadContacts(); }, []);
  const loadFaces = () =>
    fetch("/api/faces").then((r) => r.json())
      .then((d) => setFaces({ status: d.faces, people: d.people ?? [], seen: d.seen_now ?? [], open: !!d.consent_window_open }))
      .catch(() => undefined);
  useEffect(() => { void loadFaces(); const id = setInterval(loadFaces, 4000); return () => clearInterval(id); }, []);
  useEffect(() => () => { void session.current?.close(); micStream.current?.getTracks().forEach((t) => t.stop()); }, []);

  async function send() {
    if (!text.trim()) return;
    try { localStorage.setItem("wol-caretaker", sender); } catch { /* private mode */ }
    const r = await fetch("/api/caretaker/say", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, lang, sender }),
    });
    const d = await r.json().catch(() => ({}));
    setSent(r.ok ? (d.delivered ? `Read out on the phone (${d.lang}).` : "The phone isn't connected right now.") : "Could not send.");
    if (r.ok) setText("");
  }

  async function startTalk() {
    setMicErr(null);
    try {
      if (!micStream.current) {
        micStream.current = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        });
        session.current = await publish(micStream.current, "caretaker");
      }
      micStream.current.getAudioTracks().forEach((t) => (t.enabled = true));
      setTalking(true);
      await fetch("/api/caretaker/talk", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on: true }) });
    } catch (e) {
      setMicErr(`Microphone: ${(e as Error).message}`);
    }
  }

  async function stopTalk() {
    micStream.current?.getAudioTracks().forEach((t) => (t.enabled = false));
    setTalking(false);
    await fetch("/api/caretaker/talk", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on: false }) });
  }

  function toggleListen() {
    const v = videoRef.current;
    if (!v) return;
    v.muted = listening;
    if (!listening) void v.play().catch(() => undefined);
    setListening(!listening);
  }

  async function addContact(e: React.FormEvent) {
    e.preventDefault();
    const r = await fetch("/api/contacts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(form) });
    if (r.ok) { setForm({ name: "", number: "", aliases: "" }); void loadContacts(); }
  }

  async function removeContact(name: string) {
    await fetch(`/api/contacts/${encodeURIComponent(name)}`, { method: "DELETE" });
    void loadContacts();
  }

  return (
    <div className="caretaker-grid">
      <div className="card">
        <h3>Send a message</h3>
        <p className="muted small">Yanwa reads it out on the phone in the language you write it in. Lebanese in Arabizi works too.</p>
        <textarea className="caretaker-text" value={text} onChange={(e) => setText(e.target.value)} dir="auto" rows={3}
                  placeholder="e.g. kifak? ana jeye ba3d 10 d2aye2" aria-label="Message" />
        <div className="caretaker-row">
          <input value={sender} onChange={(e) => setSender(e.target.value)} placeholder="Your name (optional)" aria-label="Your name" />
          <select value={lang} onChange={(e) => setLang(e.target.value)} aria-label="Language">
            <option value="auto">Auto</option><option value="en">EN</option><option value="ar">AR (Lebanese)</option>
            <option value="fr">FR</option><option value="es">ES</option><option value="de">DE</option><option value="ru">RU</option>
          </select>
          <button className="btn btn-accent" onClick={send}>Send</button>
        </div>
        {sent && <p className="muted small">{sent}</p>}
      </div>

      <div className="card">
        <h3>Talk live</h3>
        <p className="muted small">Hold the button and speak: your voice plays on the phone. Turn on Listen to hear the answer.</p>
        <div className="caretaker-row">
          <button className="btn talk-btn" data-on={talking}
                  onPointerDown={() => void startTalk()} onPointerUp={() => void stopTalk()} onPointerLeave={() => talking && void stopTalk()}>
            {talking ? "🎙 Talking… release to stop" : "🎙 Hold to talk"}
          </button>
          <button className="btn" aria-pressed={listening} onClick={toggleListen}>{listening ? "🔊 Listening" : "🔇 Listen to the phone"}</button>
        </div>
        {micErr && <p className="db-alert">{micErr}</p>}
      </div>

      <div className="card">
        <h3>Faces saved with consent</h3>
        <p className="muted small">
          Only people who said on camera “I agree that Yanwa remembers my face, my name is …”. No photo is kept, only
          numbers describing the face, on this laptop. Start with “Yanwa, remember my friend's face”.
          {faces.open && <b> · Waiting for the consent sentence now…</b>}
        </p>
        <ul className="contact-list">
          {faces.people.map((f) => (
            <li key={f.name}>
              <b>{f.name}</b>{faces.seen.includes(f.name) && <span className="chip">in view</span>}
              <span className="muted small" dir="auto">consented {f.consent_at}: “{f.consent}”</span>
              <button className="btn btn-ghost" aria-label={`Forget ${f.name}`}
                      onClick={() => fetch(`/api/faces/${encodeURIComponent(f.name)}`, { method: "DELETE" }).then(loadFaces)}>✕</button>
            </li>
          ))}
          {faces.people.length === 0 && <li className="muted">No faces saved.</li>}
        </ul>
        <p className="muted small">Face recognition: {faces.status}</p>
      </div>

      <div className="card">
        <h3>Contacts for “Yanwa, call …”</h3>
        <p className="muted small">iOS asks for one tap to place the call; Yanwa turns the whole phone screen into the call button.</p>
        <ul className="contact-list">
          {contacts.map((c) => (
            <li key={c.name}>
              <b>{c.name}</b> <span className="muted">{c.number}{c.aliases.length ? ` · also: ${c.aliases.join(", ")}` : ""}</span>
              <button className="btn btn-ghost" onClick={() => removeContact(c.name)} aria-label={`Remove ${c.name}`}>✕</button>
            </li>
          ))}
          {contacts.length === 0 && <li className="muted">No contacts yet.</li>}
        </ul>
        <form className="caretaker-row" onSubmit={addContact}>
          <input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="Name (Mom)" required />
          <input value={form.number} onChange={(e) => setForm({ ...form, number: e.target.value })} placeholder="+961 …" required />
          <input value={form.aliases} onChange={(e) => setForm({ ...form, aliases: e.target.value })} placeholder="Other names: Mama, ماما" dir="auto" />
          <button className="btn btn-accent">Add</button>
        </form>
      </div>
    </div>
  );
}
