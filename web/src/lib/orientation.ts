/**
 * Works out which way is "up" for the camera image using the phone's motion sensor.
 *
 * The phone page stays in portrait, so when the phone is turned sideways the video
 * arrives sideways too (video frames carry no "this way up" information here).
 * Gravity tells us how the phone is held; the AI server rotates frames by that
 * amount so the scene — and any text in it — is upright for OCR and the model.
 *
 * Angles are degrees CLOCKWISE needed to make the image upright: 0/90/180/270.
 */

export type MotionState = "unsupported" | "denied" | "waiting" | "active";
type Listener = (sensor: number, screen: number, motion: MotionState) => void;

const isIOS = /iPhone|iPad|iPod/.test(navigator.userAgent);

/** iOS needs explicit permission for motion sensors; must be called directly from a tap. */
export function requestMotionPermission(): Promise<"granted" | "denied" | "unsupported"> {
  if (!("DeviceMotionEvent" in window)) return Promise.resolve("unsupported");
  const DME = window.DeviceMotionEvent as unknown as { requestPermission?: () => Promise<string> };
  if (typeof DME.requestPermission !== "function") return Promise.resolve("granted"); // Android/desktop
  return DME.requestPermission()
    .then((r) => (r === "granted" ? "granted" : "denied"))
    .catch(() => "denied" as const);
}

function screenAngle(): number {
  const a = screen.orientation?.angle ?? (window as unknown as { orientation?: number }).orientation ?? 0;
  return ((a % 360) + 360) % 360;
}

/** Watches gravity; calls `onChange` when the upright direction or sensor state changes. */
export function watchOrientation(onChange: Listener, initial: MotionState = "waiting"): () => void {
  let current = 0;
  let lastScreen = screenAngle();
  let state: MotionState = initial; // becomes "active" as soon as real sensor data arrives

  const emit = () => onChange(current, lastScreen, state);

  const handle = (e: DeviceMotionEvent) => {
    const g = e.accelerationIncludingGravity;
    if (!g || g.x == null || g.y == null) return;
    const firstReading = state !== "active";
    state = "active";

    // iOS reports the gravity direction; Android reports the opposite sign.
    const sign = isIOS ? 1 : -1;
    const gx = g.x * sign;
    const gy = g.y * sign;
    if (Math.hypot(gx, gy) < 4) {
      if (firstReading) emit(); // phone lying flat: keep the last decision
      return;
    }

    // Angle of "down" in image coordinates: 0 = bottom edge, 90 = right edge, ...
    const angle = ((Math.atan2(gx, -gy) * 180) / Math.PI + 360) % 360;
    // Hysteresis: only switch when clearly into another quarter (avoids flicker).
    const diff = Math.abs(((angle - current + 540) % 360) - 180);
    const next = diff > 60 ? (Math.round(angle / 90) * 90) % 360 : current;

    const sc = screenAngle();
    if (firstReading || next !== current || sc !== lastScreen) {
      current = next;
      lastScreen = sc;
      emit();
    }
  };

  window.addEventListener("devicemotion", handle);
  emit();
  return () => window.removeEventListener("devicemotion", handle);
}

// ------------------------------------------------------------------ Part 3.1: compass heading
/**
 * Which way the phone faces, in degrees from north (0 = N, 90 = E), from iOS's `webkitCompassHeading`.
 * Every kept frame is tagged with it, so Yanwa can say "the laptop is behind you, turn around" from
 * geometry (now vs. when it was seen) instead of letting the AI guess directions.
 * Uses the same "Motion & Orientation" permission as auto-rotate.
 */
export function requestOrientationPermission(): Promise<"granted" | "denied" | "unsupported"> {
  if (!("DeviceOrientationEvent" in window)) return Promise.resolve("unsupported");
  const DOE = window.DeviceOrientationEvent as unknown as { requestPermission?: () => Promise<string> };
  if (typeof DOE.requestPermission !== "function") return Promise.resolve("granted");
  return DOE.requestPermission()
    .then((r) => (r === "granted" ? "granted" : "denied"))
    .catch(() => "denied" as const);
}

export function watchHeading(
  onHeading: (deg: number, accuracy: number | null, pitch: number | null, raw: number | null) => void,
): () => void {
  /*
   * 3.6: GYRO-STABILISED heading. The magnetic compass alone jumped 100+ degrees indoors (metal
   * desks, laptops) - the step track and the turn instructions followed those jumps. The gyroscope
   * measures turning very precisely over seconds but drifts over minutes; the compass is noisy but
   * doesn't drift. So (a "complementary filter", like in drones and VR headsets):
   *   heading += gyro turn          (every motion event, ~60 per second)
   *   heading += (compass - heading) * dt / 8 s     (slowly pulled to the compass)
   * A sudden compass jump the gyro didn't feel (magnetic disturbance) is mostly ignored.
   * Turn rate around the VERTICAL axis = gyro vector . "up" vector (from gravity), so it works however
   * the phone is held. The sign/scale of that product is learned from real turns (gyro vs compass),
   * because browsers differ; until learned, the plain compass is used.
   */
  let fused: number | null = null;
  let compassDeg: number | null = null;
  let compassAcc: number | null = null;
  let pitch: number | null = null;
  let lastMotion = 0;
  let lastCompassT = 0;
  let gain = 0;                         // learned: deg of heading per (gyro . up) unit; 0 = not yet
  let fitXY = 0, fitXX = 0, windows = 0; // least-squares fit of compass turn vs gyro turn
  let winGyro = 0, winCompass0: number | null = null, winStart = 0;
  let lastSent = 0, lastDeg = -999, lastPitch = -999;
  const wrap = (a: number) => ((a % 360) + 540) % 360 - 180;

  const emit = () => {
    const deg = fused ?? compassDeg;
    if (deg == null) return;
    const now = performance.now();
    const moved = Math.abs(wrap(deg - lastDeg)) >= 3 || Math.abs((pitch ?? 0) - lastPitch) >= 8;
    if ((moved && now - lastSent > 150) || now - lastSent > 2000) {
      lastDeg = deg;
      lastPitch = pitch ?? 0;
      lastSent = now;
      onHeading(Math.round(((deg % 360) + 360) % 360), compassAcc, pitch == null ? null : Math.round(pitch),
        compassDeg == null ? null : Math.round(compassDeg));
    }
  };

  const onOrient = (e: DeviceOrientationEvent) => {
    const ev = e as DeviceOrientationEvent & { webkitCompassHeading?: number; webkitCompassAccuracy?: number };
    let deg: number | null = null;
    if (typeof ev.webkitCompassHeading === "number" && !Number.isNaN(ev.webkitCompassHeading)) deg = ev.webkitCompassHeading;
    else if (e.absolute && e.alpha != null) deg = (360 - e.alpha) % 360; // Android: absolute orientation
    // pitch = how far the camera points DOWN (0 = straight ahead, 90 = at the floor)
    if (e.beta != null) pitch = 90 - Math.abs(e.beta);
    if (deg == null) return;
    const now = performance.now();
    compassAcc = ev.webkitCompassAccuracy ?? null;
    // learn the gyro's sign/scale: 1-second windows with a clear turn
    if (winCompass0 == null) { winCompass0 = deg; winGyro = 0; winStart = now; }
    else if (now - winStart > 1000) {
      const dc = wrap(deg - winCompass0);
      if (Math.abs(dc) > 12 && Math.abs(winGyro) > 1e-3) {
        fitXY += winGyro * dc; fitXX += winGyro * winGyro; windows += 1;
        if (windows >= 4) {
          const k = fitXY / fitXX, m = Math.abs(k);   // ~1 (deg/s) or ~57 (rad/s); anything else = not trusted
          gain = (m > 0.6 && m < 1.6) || (m > 35 && m < 90) ? k : 0;
        }
      }
      winCompass0 = deg; winGyro = 0; winStart = now;
    }
    const dt = lastCompassT ? Math.min(1, (now - lastCompassT) / 1000) : 0;
    lastCompassT = now;
    compassDeg = deg;
    if (fused == null || gain === 0 || now - lastMotion > 1000) {
      fused = deg;                       // no (usable) gyro: plain compass
    } else {
      const err = wrap(deg - fused);
      const k = Math.abs(err) > 60 ? dt / 20 : dt / 8;   // a big sudden difference: trust it even less
      fused = fused + err * k;
    }
    emit();
  };

  const onMotion = (e: DeviceMotionEvent) => {
    const r = e.rotationRate, g = e.accelerationIncludingGravity, a = e.acceleration;
    if (!r || r.alpha == null || r.beta == null || r.gamma == null || !g || g.x == null || g.y == null || g.z == null) return;
    const now = performance.now();
    const dt = lastMotion ? Math.min(0.1, (now - lastMotion) / 1000) : 0;
    lastMotion = now;
    // gravity in the phone's axes (remove the body's own acceleration when the browser gives it)
    const gx = g.x - (a?.x ?? 0), gy = g.y - (a?.y ?? 0), gz = g.z - (a?.z ?? 0);
    const n = Math.hypot(gx, gy, gz);
    if (n < 5 || dt === 0) return;
    // rotationRate: alpha = around z, beta = around x, gamma = around y (deg/s)
    const yaw = (r.beta * gx + r.gamma * gy + r.alpha * gz) / n;   // turn rate around the vertical
    winGyro += yaw * dt;
    if (fused != null && gain !== 0) {
      fused = fused + gain * yaw * dt;
      emit();
    }
  };

  window.addEventListener("deviceorientation", onOrient);
  window.addEventListener("devicemotion", onMotion);
  return () => {
    window.removeEventListener("deviceorientation", onOrient);
    window.removeEventListener("devicemotion", onMotion);
  };
}

/** 3.6: GPS (outdoors only - indoors it's off by 10-50 m and is ignored by the server). */
export function watchGps(onFix: (lat: number, lon: number, acc: number) => void): () => void {
  if (!("geolocation" in navigator)) return () => {};
  let last = 0;
  const id = navigator.geolocation.watchPosition(
    (p) => {
      const now = performance.now();
      if (now - last < 2000) return;
      last = now;
      onFix(p.coords.latitude, p.coords.longitude, p.coords.accuracy);
    },
    () => {},
    { enableHighAccuracy: true, maximumAge: 2000, timeout: 20000 },
  );
  return () => navigator.geolocation.clearWatch(id);
}

/**
 * 3.2 - step counter (pedometer) from the accelerometer, for "take me back to the laptop".
 * Walking makes the phone bounce once per step: the size of the acceleration (gravity included)
 * rises ~1-3 m/s² above gravity at each footfall. We smooth it, follow gravity slowly, and count a
 * step each time it rises above +1.0 m/s² after falling back below +0.2 (hysteresis), at most one
 * step every 0.3 s (nobody walks faster than ~3 steps/s). Uses the same Motion permission.
 */
export function watchSteps(onStep: (total: number) => void): () => void {
  /*
   * 3.6.2: ADAPTIVE threshold. A fixed +1.0 m/s² missed the slow, careful steps of someone being
   * guided (the Nov 24 test counted 30 steps in 15 minutes of walking between rooms). The threshold
   * now follows how hard the recent steps were: half of the average peak, between 0.55 and 1.0 m/s².
   */
  let smooth = 9.81, gravity = 9.81, armed = true, last = 0, total = 0;
  let peakAvg = 1.4, curPeak = 0;
  const handle = (e: DeviceMotionEvent) => {
    const a = e.accelerationIncludingGravity;
    if (!a || a.x == null || a.y == null || a.z == null) return;
    const mag = Math.hypot(a.x, a.y, a.z);
    smooth = 0.75 * smooth + 0.25 * mag;
    gravity = 0.98 * gravity + 0.02 * mag;
    const d = smooth - gravity;
    const thr = Math.min(1.1, Math.max(0.75, 0.5 * peakAvg)); // 3.7.1: 0.55 counted phone handling while sitting
    const now = performance.now();
    if (armed && d > thr && now - last > 280) {
      armed = false;
      last = now;
      curPeak = d;
      total += 1;
      onStep(total);
    } else if (!armed) {
      curPeak = Math.max(curPeak, d);
      if (d < thr * 0.3) {
        armed = true;
        peakAvg = 0.8 * peakAvg + 0.2 * Math.min(curPeak, 4);
      }
    }
  };
  window.addEventListener("devicemotion", handle);
  return () => window.removeEventListener("devicemotion", handle);
}


/**
 * 3.11 fall detection: ~0.12 s of FREE FALL (|a| < 3 m/s², the phone is falling with you) followed within 1 s by an
 * IMPACT (|a| > 22 m/s², over 2 g). A dropped phone looks the same - so the server first ASKS "are you OK?".
 * At most one report every 30 s.
 */
export function watchFall(onFall: () => void): () => void {
  let freeSince = 0, freeEnded = 0, lastFall = 0;
  const handle = (e: DeviceMotionEvent) => {
    const a = e.accelerationIncludingGravity;
    if (!a || a.x == null || a.y == null || a.z == null) return;
    const mag = Math.hypot(a.x, a.y, a.z);
    const now = performance.now();
    if (mag < 3) {
      if (!freeSince) freeSince = now;
    } else {
      if (freeSince && now - freeSince >= 120) freeEnded = now;
      freeSince = 0;
    }
    if (freeEnded && now - freeEnded < 1000 && mag > 22 && now - lastFall > 30000) {
      lastFall = now;
      freeEnded = 0;
      onFall();
    }
  };
  window.addEventListener("devicemotion", handle);
  return () => window.removeEventListener("devicemotion", handle);
}
