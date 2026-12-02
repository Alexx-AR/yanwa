/**
 * Short spoken confirmations on the phone (e.g. "Camera on").
 * Part 1 uses the phone's built-in voice; Part 3 replaces answers with
 * the server-generated Lebanese/English/French/Spanish voices.
 */
export function speak(text: string, lang = "en-US") {
  if (!("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang;
  u.rate = 1.05;
  window.speechSynthesis.speak(u);
}
