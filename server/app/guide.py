"""Guide-me, rebuilt in 3.6: FIND IT WITH THE CAMERA, THEN WALK TO IT - one landmark at a time.

What the real tests (3.2-3.5) taught us:
  - steps x compass drifts by metres indoors (metal, electronics, the phone turned while looking),
    so a plan computed from it sent the person the wrong way ("turn around" x 10);
  - a depth warning from ONE picture, with the phone pointing at the floor, shouted "Stop" at walls,
    at the floor, even at "-40 centimetres";
  - re-planning on every warning made the instructions contradict each other.

The new rule: a direction is only given when the CAMERA can see where you are going.
  1. The route is a list of LEGS: the doors you walked through since you saw the object (newest
     first, from route.py), then the object itself. Outdoors, far away: first a GPS leg.
  2. LOOK / SCAN (like Find My's "turn until the arrow points ahead"): if the landmark isn't in
     view, Yanwa asks you to turn slowly on the spot, toward where it probably is (the step track
     is only used for this hint), and says "Stop" the moment the detector really sees it.
  3. WALK: "Walk slowly, about 3 steps" - the number comes from the landmark's distance AND the free
     space measured in your walking corridor, at most 4 steps at a time (no cane: short legs).
     While you walk, the landmark stays in view: small drifts get "a little left"; if it is lost,
     "Stop", and it looks again.
  4. ARRIVE: at a door, "You're at the door. Go through slowly, two steps" -> next leg. At the
     object: "It's right in front of you, within reach."
  5. SAFETY first, all the time you move: an obstacle in your walking corridor (as wide as a
     person), seen in 2 of the last 3 depth pictures, closer than 1 m -> "Stop. A chair, about
     80 centimetres." Then Yanwa finds a free way: "Turn slowly to your right, I'll say stop when the
     way is clear." If the phone points at the floor while you walk: "Stop, hold the phone up."
     Stairs seen ahead are always announced.
One instruction at a time; Yanwa speaks again only when you finished it, when something changed
(obstacle, landmark found or lost), or when you haven't moved for ~9 s (it repeats).
Sounds: while scanning, a soft tick; once the landmark is in view, pings panned toward it that get
faster as you get closer (like a parking sensor).
"""
from __future__ import annotations

import hashlib
import math
import os
import threading
import time
from collections import deque
from typing import Callable

from . import config
from .compass import compass, relative
from .route import gps, gps_bearing, route
from .trail import STRIDE_M, bearing_to, trail

# Lebanese (ar) cues are written the way Lebanese people talk: dialect in Arabic letters, with the
# French/English words they really use ("Stop", "ok") left in Latin letters. Shown on screen in Arabizi.
CUES = {
    "stop": {"en": "Stop. {obj} ahead, about {d}.", "ar": "Stop! في {obj} قدّامك، شي {d}.",
             "fr": "Stop. {obj} devant toi, à environ {d}.", "es": "Para. {obj} delante, a unos {d}."},
    "stop_only": {"en": "Stop.", "ar": "Stop!", "fr": "Stop.", "es": "Para."},
    "stairs": {"en": "Careful, stairs ahead, about {d}. Stop and check with your foot.",
               "ar": "Attention، في درج قدّامك، شي {d}. وقاف وجرّب بإجرك.",
               "fr": "Attention, des escaliers devant, à environ {d}. Arrête-toi et vérifie avec le pied.",
               "es": "Cuidado, escaleras delante, a unos {d}. Para y compruébalo con el pie."},
    "raise": {"en": "Stop. Hold the phone up at chest height, pointing ahead, I can't see the way.",
              "ar": "وقاف. إرفع التلفون لَصدرك وخلّيه لَقدّام، ما عم شوف الطريق.",
              "fr": "Stop. Tiens le téléphone à hauteur de poitrine, droit devant, je ne vois pas le chemin.",
              "es": "Para. Sube el teléfono a la altura del pecho, apuntando al frente; no veo el camino."},
    "scan": {"en": "Turn slowly to your {side}, on the spot. I'll say stop when I see {x}.",
             "ar": "لِفّ عَ مهل عَ {side} بمطرحك، وبقلّك stop أوّل ما شوف {x}.",
             "fr": "Tourne lentement vers ta {side}, sur place. Je dis stop quand je vois {x}.",
             "es": "Gira despacio a tu {side}, sin moverte. Diré para cuando vea {x}."},
    "look_ahead": {"en": "{X} should be ahead of you. Hold the phone straight, I'm looking.",
                   "ar": "لازم يكون {x} قدّامك. خلّي التلفون دغري، عم طلّع.",
                   "fr": "{X} devrait être devant toi. Tiens le téléphone droit, je regarde.",
                   "es": "{X} debería estar delante. Sujeta el teléfono recto, estoy mirando."},
    "found_go": {"en": "Stop. I see {x}{dist}. {move}", "ar": "Stop! شايف {x}{dist}. {move}",
                 "fr": "Stop. Je vois {x}{dist}. {move}", "es": "Para. Veo {x}{dist}. {move}"},
    "move": {"en": "{move}", "ar": "{move}", "fr": "{move}", "es": "{move}"},
    "keep": {"en": "Good. {n} more steps.", "ar": "منيح. كمان {n} خطوات.", "fr": "Bien. Encore {n} pas.",
             "es": "Bien. {n} pasos más."},
    "keep1": {"en": "Good. One more step.", "ar": "منيح. كمان خطوة.", "fr": "Bien. Encore un pas.",
              "es": "Bien. Un paso más."},
    "left": {"en": "A little left.", "ar": "شوي عَ الشمال.", "fr": "Un peu à gauche.", "es": "Un poco a la izquierda."},
    "right": {"en": "A little right.", "ar": "شوي عَ اليمين.", "fr": "Un peu à droite.", "es": "Un poco a la derecha."},
    "lost": {"en": "Stop. I lost sight of {x}. Turn slowly to your {side}, I'll say stop.",
             "ar": "Stop. ضيّعت {x}. لِفّ عَ مهل عَ {side}، وبقلّك stop.",
             "fr": "Stop. J'ai perdu {x} de vue. Tourne lentement vers ta {side}, je dis stop.",
             "es": "Para. Perdí de vista {x}. Gira despacio a tu {side}, diré para."},
    "avoid": {"en": "Turn slowly to your {side}. I'll say stop when the way is clear.",
              "ar": "لِفّ عَ مهل عَ {side}، وبقلّك stop لمّا تكون الطريق فاضية.",
              "fr": "Tourne lentement vers ta {side}. Je dis stop quand le passage est libre.",
              "es": "Gira despacio a tu {side}. Diré para cuando el camino esté libre."},
    "clear_walk": {"en": "Stop. This way is clear for about {n} steps. Walk slowly.",
                   "ar": "Stop. هون فاضي شي {n} خطوات. إمشي عَ مهل.",
                   "fr": "Stop. Par ici c'est libre sur environ {n} pas. Avance doucement.",
                   "es": "Para. Por aquí está libre unos {n} pasos. Camina despacio."},
    "door_here": {"en": "You're at the door. If it's closed, open it. Then go through slowly, about two steps.",
                  "ar": "وصلت عَ الباب. إذا مسكّر، فتحو. وبعدين مرُق عَ مهل، شي خطوتين.",
                  "fr": "Tu es à la porte. Si elle est fermée, ouvre-la. Puis passe doucement, environ deux pas.",
                  "es": "Estás en la puerta. Si está cerrada, ábrela. Luego pasa despacio, unos dos pasos."},
    "next_door": {"en": "Now the next door.", "ar": "هلّق عَ الباب اللي بعدو.", "fr": "Maintenant, la porte suivante.",
                  "es": "Ahora la siguiente puerta."},
    "now_target": {"en": "Now I'll look for {x}.", "ar": "هلّق بدوّر عَ {x}.", "fr": "Maintenant je cherche {x}.",
                   "es": "Ahora busco {x}."},
    "face": {"en": "Turn slowly to your {side}. I'll say stop when you face the right way.",
             "ar": "لِفّ عَ مهل عَ {side}، وبقلّك stop لمّا تكون مقابيل الطريق الصحّ.",
             "fr": "Tourne lentement vers ta {side}. Je dis stop quand tu es dans la bonne direction.",
             "es": "Gira despacio a tu {side}. Diré para cuando mires en la dirección correcta."},
    "gps_walk": {"en": "Stop. {X} is that way, about {m} metres. Walk slowly, about {n} steps.",
                 "ar": "Stop. {x} من هون، شي {m} متر. إمشي عَ مهل، شي {n} خطوات.",
                 "fr": "Stop. {X} est par là, à environ {m} mètres. Avance doucement, environ {n} pas.",
                 "es": "Para. {X} está por ahí, a unos {m} metros. Camina despacio, unos {n} pasos."},
    "near": {"en": "{X} is right in front of you, within reach.", "ar": "{x} قدّامك بالزبط، فيك توصلّو بإيدك.",
             "fr": "{X} est juste devant toi, à portée de main.", "es": "{X} está justo delante, al alcance de la mano."},
    "not_found": {"en": "I can't find {x} from here. Please ask someone nearby to help you.",
                  "ar": "ما عم لاقي {x} من هون. إسأل حدا حدّك يساعدك please.",
                  "fr": "Je ne trouve pas {x} d'ici. Demande de l'aide à quelqu'un à côté.",
                  "es": "No encuentro {x} desde aquí. Pide ayuda a alguien cercano."},
    "no_sensors": {"en": "I can't tell when you turn: allow Motion and Orientation on the phone.",
                   "ar": "ما فيني أعرف إيمتى عم تلفّ: اسمح بالـ Motion & Orientation عالتلفون.",
                   "fr": "Je ne sais pas quand tu tournes : autorise Mouvement et orientation sur le téléphone.",
                   "es": "No sé cuándo giras: permite Movimiento y orientación en el teléfono."},
    "no_depth": {"en": "Stop and wait. I can't measure distances right now.",
                 "ar": "وقاف واستنّى شوي. ما عم بقدر قيس المسافات هلّق.",
                 "fr": "Arrête-toi et attends. Je ne peux pas mesurer les distances pour l'instant.",
                 "es": "Para y espera. Ahora no puedo medir distancias."},
    "keep_turning": {"en": "Keep turning slowly. Still looking for {x}.", "ar": "كفّي لِفّ عَ مهل. بعدني عم دوّر عَ {x}.",
                     "fr": "Continue de tourner doucement. Je cherche encore {x}.",
                     "es": "Sigue girando despacio. Sigo buscando {x}."},
    "other_room": {"en": "I can't see the {obj} from here, it's probably in another room. Let's find the door first.",
                   "ar": "ما عم شوف {obj} من هون، أكيد بغير أوضة. خلّينا نلاقي الباب أوّل.",
                   "fr": "Je ne vois pas {obj} d'ici, c'est sûrement dans une autre pièce. Trouvons d'abord la porte.",
                   "es": "No veo {obj} desde aquí, seguramente está en otra habitación. Busquemos primero la puerta."},
    # 3.8
    "door_skip": {"en": "I can't find the door. Let's look for {obj} directly.",
                  "ar": "ما عم لاقي الباب. خلّينا ندوّر عَ {obj} دغري.",
                  "fr": "Je ne trouve pas la porte. Cherchons directement {obj}.",
                  "es": "No encuentro la puerta. Busquemos {obj} directamente.",
                  "de": "Ich finde die Tür nicht. Suchen wir direkt {obj}.",
                  "ru": "Не вижу дверь. Давай искать {obj} сразу."},
    "target_seen": {"en": "Stop. I can see {obj} already.", "ar": "Stop. صرت شايف {obj}.",
                    "fr": "Stop. Je vois déjà {obj}.", "es": "Para. Ya veo {obj}.",
                    "de": "Stopp. Ich sehe {obj} schon.", "ru": "Стоп. Я уже вижу {obj}."},
    "hold": {"en": "Stop. I see {x}. Hold still a moment.", "ar": "Stop. شايف {x}. ثبّت شوي.",
             "fr": "Stop. Je vois {x}. Ne bouge pas un instant.", "es": "Para. Veo {x}. Quédate quieto un momento.",
             "de": "Stopp. Ich sehe {x}. Halt kurz still.", "ru": "Стоп. Вижу {x}. Замри на секунду."},
    "near_step": {"en": "Stop. {X} is just in front of you. Take one small step, then reach out slowly.",
                  "ar": "Stop. {x} قدّامك بالزبط. خطوة زغيرة، وبعدين مدّ إيدك عَ مهل.",
                  "fr": "Stop. {X} est juste devant toi. Fais un petit pas, puis tends la main doucement.",
                  "es": "Para. {X} está justo delante. Da un pasito y luego estira la mano despacio.",
                  "de": "Stopp. {X} ist direkt vor dir. Einen kleinen Schritt, dann langsam die Hand ausstrecken.",
                  "ru": "Стоп. {X} прямо перед тобой. Сделай маленький шаг и медленно протяни руку."},
    "near_on": {"en": "Stop. {X} is right in front of you, on the furniture ahead. Reach out slowly.",
                "ar": "Stop. {x} قدّامك بالزبط، عَ اللي قدّامك. مدّ إيدك عَ مهل.",
                "fr": "Stop. {X} est juste devant toi, sur le meuble. Tends la main doucement.",
                "es": "Para. {X} está justo delante, sobre el mueble. Estira la mano despacio.",
                "de": "Stopp. {X} ist direkt vor dir, auf dem Möbelstück. Streck langsam die Hand aus.",
                "ru": "Стоп. {X} прямо перед тобой, на мебели. Медленно протяни руку."},
    "no_picture": {"en": "Stop and wait. The camera picture isn't reaching me.",
                   "ar": "وقاف واستنّى. الصورة ما عم توصلني.",
                   "fr": "Arrête-toi et attends. L'image de la caméra ne m'arrive pas.",
                   "es": "Para y espera. No me llega la imagen de la cámara.",
                   "de": "Bleib stehen und warte. Das Kamerabild kommt nicht an.",
                   "ru": "Стой и жди. Картинка с камеры не доходит."},
    "home_walk": {"en": "{X} should be ahead of you. Walk slowly, about {n} steps.",
                  "ar": "{x} لازم يكون قدّامك. إمشي عَ مهل، شي {n} خطوات.",
                  "fr": "{X} devrait être devant toi. Avance doucement, environ {n} pas.",
                  "es": "{X} debería estar delante. Camina despacio, unos {n} pasos.",
                  "de": "{X} müsste vor dir sein. Geh langsam, etwa {n} Schritte.",
                  "ru": "{X} должен быть впереди. Иди медленно, примерно {n} шагов."},
    "place_here": {"en": "You're about where you saved {x}.", "ar": "صرت تقريباً بالمحل يلّي حفظتو: {x}.",
                   "fr": "Tu es à peu près là où tu as enregistré {x}.", "es": "Estás más o menos donde guardaste {x}.",
                   "de": "Du bist ungefähr dort, wo du {x} gespeichert hast.", "ru": "Ты примерно там, где сохранил {x}."},
    "door_ok": {"en": "OK, you're through.", "ar": "تمام، مرقت.", "fr": "OK, tu es passé.",
                "es": "Vale, ya pasaste.", "de": "Okay, du bist durch.", "ru": "Хорошо, ты прошёл."},
    "found": {"en": "Great.", "ar": "تمام.", "fr": "Super.", "es": "Genial."},
    "timeout": {"en": "Stopping the guidance.", "ar": "وقّفت الإرشاد.", "fr": "J'arrête le guidage.", "es": "Dejo de guiarte."},
}
MOVE = {"walk": {"en": "Walk slowly, about {n} steps.", "ar": "إمشي عَ مهل، شي {n} خطوات.",
                 "fr": "Avance doucement, environ {n} pas.", "es": "Camina despacio, unos {n} pasos."},
        "walk1": {"en": "Take one small step.", "ar": "خطوة زغيرة لَقدّام.", "fr": "Fais un petit pas.",
                  "es": "Da un pasito."},
        "turn_walk": {"en": "Turn a little {side}, then walk slowly, about {n} steps.",
                      "ar": "لِفّ شوي عَ {side}، وبعدين إمشي عَ مهل، شي {n} خطوات.",
                      "fr": "Tourne un peu à {side}, puis avance doucement, environ {n} pas.",
                      "es": "Gira un poco a la {side} y luego camina despacio, unos {n} pasos."},
        "turn_walk1": {"en": "Turn a little {side}, then take one small step.",
                       "ar": "لِفّ شوي عَ {side}، وبعدين خطوة زغيرة.",
                       "fr": "Tourne un peu à {side}, puis fais un petit pas.",
                       "es": "Gira un poco a la {side} y luego da un pasito."}}
DIST = {"en": ", about {d}", "ar": "، شي {d}", "fr": ", à environ {d}", "es": ", a unos {d}"}
SIDE_WORD = {"left": {"en": "left", "ar": "شمالك", "fr": "gauche", "es": "izquierda"},
             "right": {"en": "right", "ar": "يمينك", "fr": "droite", "es": "derecha"}}
DOOR_NAME = {"en": "the door", "ar": "الباب", "fr": "la porte", "es": "la puerta"}
OBSTACLE_WORD = {"en": "Something", "ar": "شي", "fr": "Quelque chose", "es": "Algo"}

STOP_M = 1.0          # obstacle in the walking corridor closer than this while moving -> "Stop"
CLEAR_M = 1.6         # a direction is "clear" for walking if the corridor is free this far
MARGIN_M = 0.6        # keep this much space before an obstacle when counting steps
MAX_STEPS = 4         # no cane: never more than 4 steps without a new check
NEAR_M = 1.1          # object within reach (3.6.2: a laptop on a desk is ~0.8-1.2 m from a chest-held phone)
DOOR_NEAR_M = 1.1     # standing in front of the door
NEAR_HEIGHT = 0.55    # object box taller than this = very close
CENTRED = 0.12        # |x - 0.5| below this = straight ahead (about +/- 5 degrees)
SCAN_LIMIT_DEG = 380  # a full turn and a bit without finding it
REASSURE_S = 8.0      # while scanning, a short "keep turning" so Yanwa never seems to have gone quiet
REPEAT_S = 9.0        # no movement for this long -> say the instruction again
GAP_S = 2.0           # minimum gap between two (non-urgent) things said
TIMEOUT_S = 420.0
GPS_NEAR_M = 8.0      # closer than this by GPS -> look for it with the camera
# 3.8 detection thresholds (the test: "it never found the door even when it was on the camera").
# YOLO-World gives doors LOW scores (0.12-0.3 is normal for a real door); 0.25 threw most of them away.
DOOR_MIN_CONF = 0.12
DOOR_MIN_H = 0.30     # ...so the box must be TALL (a door is tall): small low-score boxes are not doors
TARGET_MIN_CONF = 0.25
CONFIRM_WINDOW_S = 1.2  # "really seen" = in >= 2 checks of the last 1.2 s and in >= 40 % of them
REACH_M = 1.6         # 3.8: object this close (camera distance) = "one small step, then reach out"
SUPPORT_M = 0.9       # 3.8: the "obstacle" in front is within this of the object = the bed/desk it lies on
STOP_QUIET_S = 6.0    # 3.8: after a "Stop", no new "Stop" for this long unless you took a step closer
FAR_GOAL_M = 6.0
HOME_NEAR_M = 1.3     # 3.8.3: closer than this to where the object should be -> look around for it      # 3.8: only suggest "another room" if the step track says it's this far away


def _metres(d: float, lang: str) -> str:
    if d < 1.0:
        cm = max(10, int(round(d * 100 / 10) * 10))
        return {"ar": f"{cm} سنتي", "fr": f"{cm} centimètres", "es": f"{cm} centímetros"}.get(lang, f"{cm} centimetres")
    m = round(d * 2) / 2
    if m == 1:
        return {"ar": "متر", "fr": "un mètre", "es": "un metro"}.get(lang, "one metre")
    return {"ar": f"{m:g} متر", "fr": f"{m:g} mètres", "es": f"{m:g} metros"}.get(lang, f"{m:g} metres")


class Guide(threading.Thread):
    def __init__(self, reader, speaker, send: Callable[[dict], None], livemap=None, fake: bool = False) -> None:
        super().__init__(daemon=True, name="guide")
        self.reader, self.speaker, self.send, self.livemap = reader, speaker, send, livemap
        self.fake = fake or os.getenv("WOL_FAKE_MODELS") == "1"
        self._model = None
        self._classes: list[str] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self.target: dict | None = None
        self.status = "idle"
        self.last: dict = {}
        self.fake_hit = None        # tests: what the detector "sees" -> (x, height, conf, box)
        self.can_talk: Callable[[], bool] = lambda: True   # False while Yanwa answers a question
        self._sam: tuple[float, float, float] | None = None  # 3.7: (time, x, distance on the object's own pixels)
        self._sam_at = 0.0

    # ================================================================ start / stop
    def start_guiding(self, target: str, label: str, lang: str, memory_bearing: float | None = None) -> str:
        """Builds the legs and starts. -> how it starts, for the first sentence:
        "see" (in view now) | "doors" (back through N doors) | "gps" | "turn" (direction hint) | "scan"."""
        word = target.strip().lower()
        seen = self.livemap.find(word) if self.livemap else None
        legs: list[dict] = []
        x0, y0, s0 = trail.position()
        g_now = gps.now()
        if seen is not None and seen.gps and g_now:
            b, d = gps_bearing(g_now, seen.gps[:2])
            if d > max(12.0, 1.5 * max(g_now.acc, seen.gps[2])):
                legs.append({"kind": "gps", "gps": seen.gps[:2], "words": [], "label": label or target})
        if not legs and seen is not None:
            for lm in route.doors_since(seen.ts):
                legs.append({"kind": "door", "words": ["door", "doorway"], "hint_pos": lm.pos, "label": None})
        goal_pos, hint_bearing = None, memory_bearing
        if seen is not None:
            b = seen.bearing() if seen.heading is not None else None
            hint_bearing = b if b is not None else hint_bearing
            if seen.pos is not None and b is not None:
                d = min(4.0, seen.distance or 1.5)
                goal_pos = (seen.pos[0] + d * math.sin(math.radians(b)), seen.pos[1] + d * math.cos(math.radians(b)))
        from .faces import facebook
        face = next((n for n in facebook.people if n.lower() == word), None)
        legs.append({"kind": "target", "words": ["person"] if face else [word], "label": label or target,
                     "hint_pos": goal_pos, "hint_bearing": hint_bearing if goal_pos is None else None,
                     "face": face})     # 3.7: a consented person: the detector finds people, the face says who
        visible_now = seen is not None and time.time() - seen.ts < 1.5 and len(legs) == 1
        stage = ("see" if visible_now else "gps" if legs[0]["kind"] == "gps" else
                 "doors" if legs[0]["kind"] == "door" else
                 "turn" if (goal_pos is not None or hint_bearing is not None) else "scan")
        with self._lock:
            self.target = {"word": word, "label": label or target, "lang": lang, "legs": legs, "li": 0,
                           "mode": "look", "since": time.time(), "mode_at": time.time(), "cue_at": 0.0,
                           "beep_at": 0.0, "hits": deque(maxlen=12), "seen_at": 0.0, "pending": None,
                           "said_at": 0.0, "said": None, "repeats": 0, "stop_key": None, "stairs_at": 0.0,
                           "raise_at": 0.0, "fps": 0.0, "doors_total": sum(1 for l in legs if l["kind"] == "door")}
        self.status = f"guiding to {word} ({stage})"
        print(f"[guide] start '{word}' ({stage}) | legs: {[l['kind'] for l in legs]} | you: ({x0:.1f},{y0:.1f}) "
              f"step {s0}, heading {compass.now()} | "
              + (f"last seen {time.time() - seen.ts:.0f} s ago at step {seen.step}, distance {seen.distance}"
                 if seen else "never seen by the live map")
              + f" | GPS {'yes' if g_now else 'no'} | depth {'OK' if self._depth_ok() else 'NOT working'}", flush=True)
        self.send({"type": "guide", "active": True, "label": label or target, "stage": stage})
        self._wake.set()
        threading.Thread(target=self._prewarm, args=(label or target, lang), daemon=True).start()
        return stage

    def start_place(self, place: dict, lang: str) -> str:
        """3.10: guide to a SAVED PLACE (no camera target): GPS legs while far, then homing on the step track.
        -> "gps" | "track" | "none" (no way to get there)."""
        from .places import places as _places
        legs: list[dict] = []
        g_now = gps.now()
        name = place["name"]
        if place.get("gps") and g_now:
            b, d = gps_bearing(g_now, place["gps"][:2])
            if d > max(12.0, 1.5 * max(g_now.acc, place["gps"][2] or 0)):
                legs.append({"kind": "gps", "gps": place["gps"][:2], "words": [], "label": name})
        track = _places.track_valid(place)
        if track:
            legs.append({"kind": "place", "words": [], "label": name, "hint_pos": tuple(place["pos"]),
                         "hint_bearing": None})
        elif not legs and place.get("gps") and g_now:
            legs.append({"kind": "gps", "gps": place["gps"][:2], "words": [], "label": name})
        if not legs:
            return "none"
        stage = "gps" if legs[0]["kind"] == "gps" else "track"
        with self._lock:
            self.target = {"word": name, "label": name, "lang": lang, "legs": legs, "li": 0,
                           "mode": "look", "since": time.time(), "mode_at": time.time(), "cue_at": 0.0,
                           "beep_at": 0.0, "hits": deque(maxlen=12), "seen_at": 0.0, "pending": None,
                           "said_at": 0.0, "said": None, "repeats": 0, "stop_key": None, "stairs_at": 0.0,
                           "raise_at": 0.0, "fps": 0.0, "doors_total": 0}
        self.status = f"guiding to the place {name} ({stage})"
        print(f"[guide] start place '{name}' ({stage}) | legs: {[l['kind'] for l in legs]}", flush=True)
        self.send({"type": "guide", "active": True, "label": name, "stage": stage})
        self._wake.set()
        return stage

    def _prewarm(self, label: str, lang: str) -> None:
        """3.8: voice every sentence this guidance may need NOW, in the background. Before, a sentence said
        for the first time ("Stop, the door is ahead, walk about 3 steps") was made by the cloud voice
        while the guide waited (1-6 s): the person kept turning, and the door was gone when it spoke."""
        import string
        if not self.speaker.available():
            return
        L = lang if lang in CUES["stop"] else "en"
        names = [label, DOOR_NAME.get(L, DOOR_NAME["en"])]
        if L == "en":
            names = [n if n.lower().startswith(("the ", "my ", "your ", "a ")) else "the " + n for n in names]
        values = {"x": names, "X": [n[:1].upper() + n[1:] for n in names], "obj": [label],
                  "n": [1, 2, 3, 4], "side": [SIDE_WORD["left"].get(L, "left"), SIDE_WORD["right"].get(L, "right")],
                  "dist": [""]}
        moves = []
        for k, tab in MOVE.items():
            tpl = tab.get(L, "")
            for n in (1, 2, 3, 4) if "{n}" in tpl else (1,):
                for sd in values["side"] if "{side}" in tpl else ("",):
                    moves.append(tpl.format(n=n, side=sd))
        values["move"] = list(dict.fromkeys(moves))
        texts = []
        tables = [CUES[k] for k in ("scan", "found_go", "keep", "keep1", "left", "right", "lost", "door_here",
                                    "next_door", "now_target", "keep_turning", "door_skip", "target_seen",
                                    "door_ok", "near", "near_step", "near_on", "hold", "no_picture", "no_depth", "home_walk", "face", "clear_walk", "look_ahead", "move", "avoid")
                  if k in CUES]
        for tab in tables:
            tpl = tab.get(L)
            if not tpl:
                continue
            fields = sorted({f for _, f, _, _ in string.Formatter().parse(tpl) if f})
            if any(f not in values for f in fields):
                continue
            combos = [{}]
            for f in fields:
                combos = [dict(c, **{f: v}) for c in combos for v in values[f]]
            texts += [tpl.format(**c) for c in combos]
        made = 0
        for text in dict.fromkeys(texts):
            if self.target is None:
                break
            key = hashlib.sha1(f"{L}:{text}".encode()).hexdigest()[:16]
            path = config.ANSWERS_DIR / f"cue_{key}.mp3"
            if path.exists():
                continue
            try:
                audio = self.speaker.synthesize(text, L, cache=True)
                if self.speaker.last_engine == "azure-fallback":
                    break                         # the main voice is down: don't fill the disk with stand-ins
                path.write_bytes(audio)
                made += 1
            except Exception:
                break
        if made:
            print(f"[guide] prepared {made} new guidance sentences in the background", flush=True)

    def stop_guiding(self, say_cue: str | None = None) -> None:
        with self._lock:
            t, self.target = self.target, None
        if t is None:
            return
        self.status = "idle"
        if say_cue:
            self._cue(say_cue, t, urgent=True)
        self.send({"type": "guide", "active": False})
        if t.get("torch_on"):
            self.send({"type": "torch", "on": False})   # 3.8.2: we turned the light on, we turn it off

    def repeat_now(self) -> bool:
        """3.6.2: "what's next?" / "شو بعمل هلّق؟" while guiding -> say the current instruction again (no AI)."""
        t = self.target
        if not t:
            return False
        if t.get("said"):
            name, fmt = t["said"]
            self._cue(name, t, urgent=True, **fmt)
        else:
            self._wake.set()
        t["said_at"] = time.time()
        return True

    def active(self) -> bool:
        return self.target is not None

    def summary(self) -> dict:
        t = self.target
        if not t:
            return {"status": self.status, "target": None, "stage": None, "last": self.last}
        leg = t["legs"][t["li"]]
        return {"status": self.status, "target": t["word"], "stage": f"{leg['kind']}:{t['mode']}",
                "legs_left": len(t["legs"]) - t["li"], "last": self.last}

    # ================================================================ detection
    def _detect(self, frame, words: list[str]):
        """-> list of (x_center, height, confidence, box) for the leg's words."""
        if self.fake:
            return [self.fake_hit] if self.fake_hit else []
        if frame is None or not words:
            return []
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO("yolov8s-worldv2.pt")
        if self._classes != words:
            self._model.set_classes(words)
            self._classes = list(words)
        import torch
        res = self._model.predict(frame, conf=0.15, iou=0.5, imgsz=480, verbose=False,
                                  device=0 if torch.cuda.is_available() else "cpu")[0]
        out = []
        for i in range(len(res.boxes)):
            x1, y1, x2, y2 = res.boxes.xyxyn[i].tolist()
            word = words[int(res.boxes.cls[i])] if int(res.boxes.cls[i]) < len(words) else ""
            out.append(((x1 + x2) / 2, y2 - y1, float(res.boxes.conf[i]), [x1, y1, x2, y2], word))
        return out

    def _pick(self, t: dict, leg: dict, hits: list, heading: float | None):
        """The best detection for this leg: for doors, the one closest to the hinted direction."""
        if leg["kind"] == "door":
            hits = [h for h in hits if h[2] >= DOOR_MIN_CONF and h[1] >= DOOR_MIN_H]
        else:
            hits = [h for h in hits if h[2] >= TARGET_MIN_CONF]
        if not hits:
            return None
        if leg.get("face"):
            from .faces import facebook
            f = facebook.seen.get(leg["face"])
            if not f or time.time() - f["ts"] > 2.5:
                return None                      # a person, but not confirmed to be them
            best = min(hits, key=lambda h: abs(h[0] - f["x"]))
            return best if abs(best[0] - f["x"]) < 0.15 else None
        if leg["kind"] == "door" and len(hits) > 1 and heading is not None:
            hb = self._hint(leg)
            if hb is not None:
                return min(hits, key=lambda h: abs(relative(hb, (heading + (h[0] - 0.5) * self._hfov()) % 360)))
        return max(hits, key=lambda h: h[2])

    # ================================================================ speaking
    def _cue(self, name: str, t: dict, urgent: bool = False, **fmt) -> None:
        lang = t["lang"] if t["lang"] in CUES[name] else "en"
        label = t["legs"][t["li"]]["label"] if t.get("legs") and t["li"] < len(t["legs"]) else t["label"]
        if t.get("legs") and t["li"] < len(t["legs"]) and t["legs"][t["li"]]["kind"] == "door":
            label = DOOR_NAME[lang]
        label = label or t["label"]
        if lang == "en" and not label.lower().startswith(("the ", "my ", "your ", "a ")):
            label = "the " + label
        if lang == "en" and isinstance(fmt.get("obj"), str) and fmt["obj"] and \
                not fmt["obj"].lower().startswith(("the ", "my ", "your ", "a ")) and name in ("door_skip", "target_seen"):
            fmt = dict(fmt, obj="the " + fmt["obj"])
        text = CUES[name][lang].format(x=label, X=label[:1].upper() + label[1:], **fmt)
        url = None
        key0 = hashlib.sha1(f"{lang}:{text}".encode()).hexdigest()[:16]
        if (config.ANSWERS_DIR / f"cue_{key0}.mp3").exists():
            url = f"/api/cues/{key0}.mp3"   # 3.8: already voiced (this run or an earlier one): no waiting
        elif self.speaker.available():
            try:
                audio = self.speaker.synthesize(text, lang, cache=True)
                key = key0
                if self.speaker.last_engine == "azure-fallback":
                    key = "f" + key[1:]          # 3.7.1: stand-in voice: its own file, the real one is made later
                path = config.ANSWERS_DIR / f"cue_{key}.mp3"
                if not path.exists() or self.speaker.last_engine == "azure-fallback":
                    path.write_bytes(audio)
                url = f"/api/cues/{key}.mp3"
            except Exception as e:
                print(f"[guide] voice failed, phone voice used: {e}", flush=True)
        from .arabizi import to_latn
        from .tts import PHONE_LANG
        self.send({"type": "say", "text": to_latn(text) if lang == "ar" else text, "speech": text, "audio_url": url,
                   "phone_lang": PHONE_LANG.get(lang, "en-US"), "pan": 0.0, "urgent": urgent})
        t["cue_at"] = time.time()
        x0, y0, s0 = trail.position()
        leg = t["legs"][t["li"]] if t.get("legs") and t["li"] < len(t["legs"]) else {"kind": "-"}
        print(f"[guide] says: {text} | leg {leg['kind']} {t['li'] + 1}/{len(t.get('legs', []))} mode={t['mode']} "
              f"step {s0} heading {compass.now()} pitch {compass.pitch_now()}", flush=True)

    def _say(self, t: dict, name: str, now: float, urgent: bool = False, instruction: bool = True, **fmt) -> None:
        """Say it now if allowed (urgent always), else keep it for when the gap has passed. An
        'instruction' is what gets repeated if the person doesn't move."""
        if urgent or now - t["cue_at"] >= GAP_S:
            t["pending"] = None
            self._cue(name, t, urgent=urgent, **fmt)
        else:
            t["pending"] = (name, fmt)
        if instruction:
            t["said"], t["said_at"], t["repeats"] = (name, fmt), now, 0

    def _flush(self, t: dict, now: float) -> None:
        if t["pending"] and now - t["cue_at"] >= GAP_S:
            name, fmt = t["pending"]
            t["pending"] = None
            self._cue(name, t, **fmt)

    def _lang(self, t: dict) -> str:
        return t["lang"] if t["lang"] in CUES["stop"] else "en"

    def _set_mode(self, t: dict, mode: str, now: float, **extra) -> None:
        t["mode"], t["mode_at"] = mode, now
        t.update(extra)

    # ================================================================ loop
    def run(self) -> None:
        while True:
            self._wake.wait(1.0)
            t = self.target
            if t is None:
                self._wake.clear()
                continue
            now = time.time()
            if now - t["since"] > TIMEOUT_S:
                self.stop_guiding("timeout")
                continue
            leg = t["legs"][t["li"]]
            live = self.reader.latest_frame()
            if live is None and not self.fake:
                # 3.8.2: no picture from the phone for > 3 s (Wi-Fi / stream stall): say it plainly, wait
                since = t.setdefault("nopic_at", now)
                if now - since > 3 and not t.get("nopic_said") and self.can_talk():
                    t["nopic_said"] = True
                    self._cue("no_picture", t, urgent=True)
                    print("[guide] no picture from the phone for 3 s -> waiting", flush=True)
                if now - since > 45:
                    self.stop_guiding("timeout")
                time.sleep(0.2)
                continue
            if t.pop("nopic_at", None) is not None and t.pop("nopic_said", None):
                self._set_mode(t, "look", now, looked=False)
            if live is not None and not self.fake and not t.get("torch_on") and now - t.get("light_at", 0) > 2:
                # 3.8.2: in the dark the camera sees nothing (the test: "it is very dark" + "detector: nothing").
                # Turn on the phone's flashlight for the guidance, off again when guidance ends.
                t["light_at"] = now
                try:
                    small = live[0][::16, ::16]
                    if float(small.mean()) < 50:
                        t["torch_on"] = True
                        self.send({"type": "torch", "on": True})
                        print(f"[guide] dark picture (brightness {small.mean():.0f}) -> flashlight on", flush=True)
                except Exception:
                    pass
            t0 = time.perf_counter()
            goal = t["legs"][-1]
            # 3.8: while looking for a DOOR, also look for the OBJECT itself: if it is already in view
            # (a door was counted that you didn't really go through, or you're already back in the
            # room), the remaining doors are skipped.
            extra = goal["words"] if leg["kind"] == "door" and not goal.get("face") else []
            try:
                raw = self._detect(live[0] if live is not None else None, leg["words"] + extra) \
                    if (leg["words"] + extra) else []        # 3.10: a saved place has nothing to look for
            except Exception as e:
                print(f"[guide] detector failed: {e}", flush=True)
                self.stop_guiding()
                continue
            if self.fake:
                hits, ghits = raw, []
            else:
                hits = [h for h in raw if len(h) < 5 or h[4] in leg["words"]]
                ghits = [h for h in raw if len(h) >= 5 and h[4] in extra]
            if leg["kind"] == "door":
                hits = hits + self._seg_door()   # 3.8: segmentation's door ALWAYS counts too (not only if YOLO saw nothing)
            t["fps"] = round(1 / max(0.03, time.perf_counter() - t0), 1)
            heading = compass.now()
            hit = self._pick(t, leg, hits, heading)
            raw_hit = hit
            # 3.8: confirmation by TIME, not by number of checks: at 2-3 checks per second (GPU busy with
            # depth + segmentation) "3 of the last 5" needed ~2 s of a steady view - turning slowly, the door
            # had left the picture by then
            t["hits"].append((now, hit is not None))
            if hit is not None and not self.fake and not self._confirmed(t["hits"], now):
                hit = None
            if hit is not None and live is not None:
                self._measure(live[0], hit, now)
            ghit = None
            if ghits:
                g = max(ghits, key=lambda h: h[2])
                ghit = g if g[2] >= TARGET_MIN_CONF else None
            t.setdefault("ghits", deque(maxlen=12)).append((now, ghit is not None))
            self._debug(t, leg, raw, raw_hit, hit, ghit, heading, now)
            if ghit is not None and self._confirmed(t["ghits"], now, need=3) and self.can_talk() \
                    and t["mode"] != "through":
                self._skip_to_goal(t, now)
                continue
            if not self.can_talk():
                # Yanwa is answering a question: one voice at a time. Only danger may interrupt.
                self._safety(t, leg, hit, now, only_danger=True)
                time.sleep(0.2)
                continue
            try:
                self.step(t, hit, now)
            except Exception as e:
                print(f"[guide] step failed: {e}", flush=True)
            if self.target is None:
                continue
            self.status = f"guiding to {t['word']} ({leg['kind']}: {t['mode']})"
            self.last = {"leg": f"{t['li'] + 1}/{len(t['legs'])} {leg['kind']}", "mode": t["mode"],
                         "visible": hit is not None, "x": round(hit[0], 2) if hit else None, "fps": t["fps"]}
            self._beep(t, hit, now)
            time.sleep(max(0.0, 0.16 - (time.perf_counter() - t0)))

    @staticmethod
    def _on_support(hit, d_obj, path) -> bool:
        """3.8: is the closest thing ahead the furniture the object lies on? (object close, and the 'obstacle'
        is just in front of it). Then the person has arrived: reach out."""
        if d_obj is None or d_obj > 2.0 or not path.get("ok") or path.get("dist") is None:
            return False
        if hit is not None and abs(hit[0] - 0.5) > 0.3:
            return False
        return path["dist"] <= d_obj + 0.2 and d_obj - path["dist"] <= SUPPORT_M

    @staticmethod
    def _confirmed(hist, now: float, need: int = 2) -> bool:
        recent = [v for ts, v in hist if now - ts <= CONFIRM_WINDOW_S]
        n = sum(recent)
        return n >= need and (n >= 3 or n >= 0.4 * len(recent))

    def _skip_to_goal(self, t: dict, now: float) -> None:
        """3.8: the object is in view while we were still looking for a door -> go straight to it."""
        skipped = len(t["legs"]) - 1 - t["li"]
        print(f"[guide] {t['legs'][-1]['label']} is already in view -> skipping {skipped} door(s)", flush=True)
        t["li"] = len(t["legs"]) - 1
        t["hits"].clear()
        t.get("ghits", deque()).clear()
        self._say(t, "target_seen", now, urgent=True, instruction=False, obj=t["legs"][-1]["label"])
        self._set_mode(t, "look", now, looked=False)

    def door_done(self, lang: str | None = None) -> bool:
        """3.8: "Yanwa, I'm through the door" - the person felt the door frame: trust them, next leg."""
        t = self.target
        if not t or t["legs"][t["li"]]["kind"] != "door":
            return False
        now = time.time()
        print("[guide] the person says they are through the door -> next leg", flush=True)
        self._cue("door_ok", t, urgent=True)
        self._next_leg(t, now)
        return True

    def _debug(self, t: dict, leg: dict, raw, raw_hit, hit, ghit, heading, now: float) -> None:
        """3.8: one line per second in the server window - what the guide SEES and DECIDES. This is what
        to send when guiding goes wrong."""
        if now - t.get("dbg_at", 0) < 1.0:
            return
        t["dbg_at"] = now
        def fmt(h):
            return f"{(h[4] if len(h) > 4 else '?')} {h[2]:.2f} x{h[0]:.2f} h{h[1]:.2f}"
        best = sorted(raw, key=lambda h: -h[2])[:3]
        segd = self._seg_door() if leg["kind"] == "door" else []
        _, _, steps = trail.position()
        print(f"[guide·see] leg {t['li'] + 1}/{len(t['legs'])} {leg['kind']} mode={t['mode']} "
              f"| detector: {', '.join(fmt(h) for h in best) or 'nothing'}"
              + (f" | segmentation door x{segd[0][0]:.2f}" if segd else "")
              + f" | picked: {'yes' if raw_hit else 'no'}{' (confirmed)' if hit else ''}"
              + (f" | goal in view {ghit[2]:.2f}" if ghit else "")
              + f" | depth {('%.1f s old' % (now - self.livemap.depth_at)) if self.livemap and getattr(self.livemap, 'depth_at', 0) else 'none'}"
              + f" | heading {None if heading is None else round(heading)} pitch {compass.pitch_now()} "
              f"steps {steps} turned {round(t.get('scan_turned', 0))} fps {t['fps']}", flush=True)

    def _beep(self, t: dict, hit, now: float) -> None:
        """Find-My-like sound: a slow soft tick while scanning; once in view, pings panned toward it,
        faster as it gets closer."""
        if hit is not None:
            d = self._distance(hit) or 3.0
            every = max(0.35, min(1.2, 0.25 + d * 0.25))
            if now - t["beep_at"] >= every:
                off = hit[0] - 0.5
                self.send({"type": "guide", "active": True, "label": t["label"], "beep": True, "visible": True,
                           "pan": round(off * 1.6, 2), "centred": round(max(0.0, 1 - abs(off) / 0.5), 2),
                           "stage": t["mode"]})
                t["beep_at"] = now
        elif t["mode"] in ("scan", "avoid", "face") and now - t["beep_at"] >= 1.5:
            self.send({"type": "guide", "active": True, "label": t["label"], "beep": True, "visible": False,
                       "pan": 0.0, "centred": 0.0, "stage": t["mode"]})
            t["beep_at"] = now

    # ================================================================ one decision
    def step(self, t: dict, hit, now: float) -> None:
        L = self._lang(t)
        leg = t["legs"][t["li"]]
        heading = compass.now()
        _, _, steps = trail.position()
        if hit is not None:
            t["seen_at"], t["last_x"] = now, hit[0]
            dd = self._distance(hit)
            if dd is not None:
                t["seen_d"] = dd
        # progress = a step, or the phone turned >= 10 degrees
        if steps != t.get("p_steps") or (heading is not None and t.get("p_heading") is not None
                                          and abs(relative(heading, t["p_heading"])) >= 10):
            t["p_steps"], t["p_heading"], t["progress_at"] = steps, heading, now
        t.setdefault("progress_at", now)
        self._flush(t, now)

        if not self._depth_ok() and not self.fake:
            # 3.8: the object is in view but distances aren't ready (GPU busy for a moment): still say "Stop,
            # I see it" NOW (before, nothing was said and the person turned past it), walk only once depth is back
            if hit is not None and t["mode"] in ("scan", "look", "face", "wait_ahead") and not t.get("held"):
                t["held"] = True
                self._say(t, "hold", now, urgent=True, instruction=False)
                self._set_mode(t, "wait_ahead", now)
                return
            # 3.8.2: standing still and turning on the spot needs NO distances: keep scanning (before, every
            # depth hiccup froze the scan - "turned 0" - and said "Stop and wait" in the middle of a turn)
            if t["mode"] in ("scan", "look", "face", "wait_ahead") and hit is None:
                t.pop("nodepth_at", None)
                t["_still"] = True
            # no distances = no obstacle warnings = not safe to walk a blind person anywhere:
            # "stop and wait" (video hiccup), resume by itself, give up after 30 s
        if not self._depth_ok() and not self.fake and not t.pop("_still", False):
            since = t.setdefault("nodepth_at", now)
            if now - since > 2 and not t.get("nodepth_said"):
                t["nodepth_said"] = True
                self._say(t, "no_depth", now, urgent=True, instruction=False)
            if now - since > 30:
                self.stop_guiding("timeout")
            return
        if t.pop("nodepth_at", None) is not None and t.pop("nodepth_said", None):
            self._set_mode(t, "look", now, looked=False)        # back: look again from where you are
        if t["mode"] == "wait_ahead" and t.get("held") and hit is None and now - t["mode_at"] > 6:
            t["held"] = False
            self._start_scan(t, "left" if t.get("last_x", 0.5) < 0.5 else "right", now)
            return

        # ---- 1. safety while moving (may change the mode)
        if self._safety(t, leg, hit, now):
            return

        # ---- 2. arrived?
        if hit is not None and t["mode"] != "through" and self._arrived(leg, hit):
            t["arrive_d"] = self._distance(hit)
            self._arrive(t, leg, now)
            return

        mode = t["mode"]
        # ---- 3. the modes
        if leg["kind"] == "gps":
            self._gps_leg(t, leg, heading, steps, now)
            return
        if leg["kind"] == "place":
            d = self._goal_distance(leg)
            if d is not None and d <= HOME_NEAR_M:
                self._cue("place_here", t, urgent=True)
                print(f"[guide] arrived at the place '{leg['label']}' (~{d:.1f} m by the step track)", flush=True)
                self.stop_guiding()
                return
            if mode == "walk":
                self._follow_walk(t, leg, None, steps, heading, now)
                return
            elif mode == "avoid" or mode == "face":
                pass                                  # handled below (avoid) / by _face
            else:
                self._homing(t, leg, heading, steps, now)
                return
        if mode == "look":
            if hit is not None:
                self._plan_walk(t, leg, hit, steps, now, found=False)
                return
            # 3.8.3 HOMING (path integration): where the object is = where you were when the camera saw it +
            # its direction and distance at that moment. Where you are now = steps x stride along the compass
            # heading of each step. The straight line between the two is the way back - NOT the way you came
            # (a long detour gives a short way back). Turn to face it, walk a few safe steps, recompute;
            # the camera takes over as soon as it sees the object.
            if self._homing(t, leg, heading, steps, now):
                return
            hb = self._hint(leg)
            turn = relative(hb, heading) if (hb is not None and heading is not None) else None
            if turn is not None and abs(turn) < 30 and not t.get("looked"):
                t["looked"] = True
                self._say(t, "look_ahead", now)
                self._set_mode(t, "wait_ahead", now)
                return
            self._start_scan(t, "left" if (turn is not None and turn < 0) else "right", now)
        elif mode == "wait_ahead":
            if hit is not None:
                self._plan_walk(t, leg, hit, steps, now, found=True)
            elif now - t["mode_at"] > 3.0:
                hb = self._hint(leg)
                turn = relative(hb, heading) if (hb is not None and heading is not None) else 0
                self._start_scan(t, "left" if turn < 0 else "right", now)
        elif mode == "scan":
            if hit is not None:
                self._plan_walk(t, leg, hit, steps, now, found=True)
                return
            if heading is None:
                if now - t["mode_at"] > 4 and not t.get("warned_sensors"):
                    t["warned_sensors"] = True
                    self._say(t, "no_sensors", now)
                turned = (now - t["mode_at"]) * 20        # no sensor: assume ~20 deg/s
            else:
                prev = t.get("scan_prev", heading)
                t["scan_turned"] = t.get("scan_turned", 0.0) + abs(relative(heading, prev))
                t["scan_prev"] = heading
                turned = t["scan_turned"]
            if turned > SCAN_LIMIT_DEG or now - t["mode_at"] > 35:
                self._scan_failed(t, leg, heading, steps, now)
            else:
                if now - max(t["cue_at"], t["mode_at"]) > REASSURE_S and now - t["progress_at"] < 3:
                    self._say(t, "keep_turning", now, instruction=False)
                self._repeat_if_still(t, now)
        elif mode == "walk":
            self._follow_walk(t, leg, hit, steps, heading, now)
        elif mode == "avoid":
            path = self.livemap.path_ahead(ignore=tuple(leg["words"])) if self.livemap else {"ok": True, "dist": None,
                                                                                              "visible": 3.0}
            if path["ok"] and (path["dist"] is None or path["dist"] >= CLEAR_M) and path["visible"] >= 1.2 \
                    and now - t["mode_at"] > 1.0:
                room = (path["dist"] if path["dist"] is not None else min(path["visible"], 3.0)) - MARGIN_M
                n = max(1, min(3, int(room / STRIDE_M)))
                self._say(t, "clear_walk", now, urgent=True, n=n)
                self._set_mode(t, "walk", now, w_n=n, w_steps0=steps, w_blind=True, w_side=None)
            elif now - t["mode_at"] > 30:
                self.stop_guiding("not_found")
            else:
                self._repeat_if_still(t, now)
        elif mode == "through":
            if steps - t.get("through_steps0", steps) >= 2 or now - t["mode_at"] > 10:
                self._next_leg(t, now)
            else:
                self._repeat_if_still(t, now)
        elif mode == "face":
            if hit is not None and leg["kind"] != "gps":
                self._plan_walk(t, leg, hit, steps, now, found=True)   # 3.8.3: seen while turning -> camera
                return
            self._face(t, leg, heading, steps, now)

    # ---------------------------------------------------------------- safety
    def _safety(self, t: dict, leg: dict, hit, now: float, only_danger: bool = False) -> bool:
        """-> True when a warning was given (the step stops there)."""
        L = self._lang(t)
        # 3.6.2: the step counter misses slow, careful steps, so during a walk instruction we always watch the
        # path; but if no step was felt, only an obstacle closer than when the instruction was given counts
        stepping = trail.walking()
        moving = stepping or t["mode"] == "walk"
        lv = self.livemap.last_view if self.livemap else {}
        # stairs: always announced when seen ahead (no cane)
        for o in (lv.get("objects", []) if lv and now - lv.get("ts", 0) < 1.0 else []):
            if o["label"] == "stairs" and o.get("conf", 0) >= 0.4 and abs(o["x"] - 0.5) < 0.3 \
                    and o.get("distance") and o["distance"] < 3.5 and now - t["stairs_at"] > 20:
                t["stairs_at"] = now
                self._say(t, "stairs", now, urgent=True, instruction=False, d=_metres(o["distance"], L))
                if t["mode"] == "walk":
                    self._set_mode(t, "avoid", now)
                return True
        if not moving or t["mode"] == "through":
            return False               # going through a door: its frame is close on both sides, that's expected
        path = self.livemap.path_ahead(ignore=tuple(leg["words"])) if self.livemap else {"ok": True, "dist": None}
        if not path["ok"]:
            if path["why"] in ("pointing down", "pointing up") and now - t["raise_at"] > 8 and hit is None:
                t["raise_at"] = now
                self._say(t, "raise", now, urgent=True)
                return True
            return False
        d = path["dist"]
        if d is None or d >= STOP_M:
            t["stop_key"] = None if (d is None or d > STOP_M + 0.5) else t["stop_key"]
            return False
        # the thing ahead is the door we are going to = arriving, not an obstacle
        if leg["kind"] == "door" and hit is not None and abs(hit[0] - 0.5) < 0.25:
            self._arrive(t, leg, now)
            return True
        # 3.8: walking to an object on a bed/desk, the bed/desk is "an obstacle" right where the object is:
        # that is arriving, not something to go around (the test: "Stop, a desk ahead" x10 next to the laptop)
        if leg["kind"] == "target":
            seen_recently = hit is not None or (now - t.get("seen_at", 0) < 4 and t.get("seen_d") is not None)
            d_obj = self._distance(hit) if hit is not None else t.get("seen_d")
            if seen_recently and self._on_support(hit, d_obj, path):
                t["arrive_cue"], t["arrive_d"] = "near_on", d_obj
                self._arrive(t, leg, now)
                return True
        if not stepping and d >= t.get("w_path0", 99.0) - 0.2:
            return False                 # it was already there when the instruction was given, and not closer
        # 3.8: ONE "Stop" per obstacle. Before, the obstacle's name and distance changed every picture
        # ("table 40 cm", "bed 50 cm", "sofa 40 cm" - the same bed) and each change was a new "Stop", cutting
        # the previous sentence. Now: quiet for 6 s after a Stop, unless you stepped AND it got >= 0.3 m closer.
        _, _, steps_now = trail.position()
        last = t.get("stop_info")
        if last is not None and now - last[0] < STOP_QUIET_S and not (steps_now > last[1] and d < last[2] - 0.3):
            return t["mode"] == "avoid" and now - last[0] < 1.5
        t["stop_info"] = (now, steps_now, d)
        t["stop_key"] = (path["label"], round(d * 2))
        self._say(t, "stop", now, urgent=True, instruction=False, obj=self._obj_name(path["label"], L), d=_metres(d, L))
        if not only_danger:
            side = self._free_side(t, leg, hit)
            self._say(t, "avoid", now, side=SIDE_WORD[side][L])
            self._set_mode(t, "avoid", now)
        return True

    def _free_side(self, t: dict, leg: dict, hit) -> str:
        """Which way to turn to get around: toward the landmark's hinted side if known, else the side
        of the picture with more free space."""
        heading = compass.now()
        hb = self._hint(leg)
        if hb is not None and heading is not None:
            return "left" if relative(hb, heading) < 0 else "right"
        frames = list(self.livemap.recent) if self.livemap else []
        if frames:
            cols = frames[-1]["cols"]
            left = sum((c[1] if c[1] is not None else c[2]) for c in cols[:len(cols) // 2])
            right = sum((c[1] if c[1] is not None else c[2]) for c in cols[len(cols) // 2 + 1:])
            return "left" if left > right else "right"
        return "right"

    # ---------------------------------------------------------------- walking
    def _plan_walk(self, t: dict, leg: dict, hit, steps: int, now: float, found: bool) -> None:
        """The landmark is in view: one complete instruction toward it."""
        if not self.fake and not self._depth_ok():
            # 3.8.2: never send someone walking without distances (no obstacle warnings possible)
            if not t.get("held"):
                t["held"] = True
                self._say(t, "hold" if hit is not None else "no_depth", now, urgent=True, instruction=False)
            self._set_mode(t, "wait_ahead", now)
            return
        L = self._lang(t)
        d_land = self._distance(hit)
        path = self.livemap.path_ahead(ignore=tuple(leg["words"])) if self.livemap else {"ok": True, "dist": None,
                                                                                          "visible": 3.0}
        arrive = DOOR_NEAR_M if leg["kind"] == "door" else NEAR_M
        room = (d_land - arrive) if d_land is not None else 2.0
        if path.get("ok") and path["dist"] is not None:
            room = min(room, path["dist"] - MARGIN_M)
        n = max(1, min(MAX_STEPS, int(max(0.0, room) / STRIDE_M + 0.3)))
        if leg["kind"] == "target" and self._on_support(hit, d_land, path):
            t["arrive_cue"], t["arrive_d"] = "near_on", d_land
            self._arrive(t, leg, now)
            return
        if path.get("ok") and path["dist"] is not None and path["dist"] - MARGIN_M < STRIDE_M * 0.7 and \
                (d_land is None or path["dist"] < d_land - 0.3):
            # something is right in front, between you and the landmark: get around it first
            side = self._free_side(t, leg, hit)
            self._say(t, "stop", now, urgent=True, instruction=False, obj=self._obj_name(path["label"], L),
                      d=_metres(path["dist"], L))
            self._say(t, "avoid", now, side=SIDE_WORD[side][L])
            self._set_mode(t, "avoid", now)
            return
        off = hit[0] - 0.5
        side = ("left" if off < 0 else "right") if abs(off) > CENTRED else None
        key = ("turn_walk" if side else "walk") + ("1" if n == 1 else "")
        move = MOVE[key][L].format(n=n, side=SIDE_WORD[side][L] if side else "")
        if found:
            # 3.8: no distance in this sentence: the step count already says how far, and a fixed sentence
            # is voiced in advance -> "Stop" is heard the moment the door is in view (no 1-6 s cloud wait)
            self._say(t, "found_go", now, urgent=True, dist="", move=move)
        else:
            self._say(t, "move", now, move=move)
        self._set_mode(t, "walk", now, w_n=n, w_steps0=steps, w_blind=False, w_off_since=None, w_nudge_at=now,
                       w_d0=d_land, w_path0=path["dist"] if (path.get("ok") and path["dist"] is not None) else 99.0)

    def _follow_walk(self, t: dict, leg: dict, hit, steps: int, heading, now: float) -> None:
        L = self._lang(t)
        done = steps - t["w_steps0"]
        if t["w_blind"]:
            # walking a free stretch (after an obstacle, or a GPS leg) - then look again
            if hit is not None and leg["kind"] != "gps":
                self._plan_walk(t, leg, hit, steps, now, found=True)   # 3.8.3: the camera sees it now
                return
            if done >= t["w_n"]:
                if leg["kind"] == "gps":
                    self._set_mode(t, "face", now, face_said=False)
                else:
                    self._set_mode(t, "look", now, looked=False)
                return
            self._repeat_if_still(t, now)
            return
        if hit is None:
            if now - t["seen_at"] > 3.5:
                side = "left" if t.get("last_x", 0.5) < 0.5 else "right"
                self._say(t, "lost", now, urgent=True, side=SIDE_WORD[side][L])
                self._start_scan(t, side, now, say=False)
            return
        d_now = self._distance(hit)
        seen_closer = (t.get("w_d0") is not None and d_now is not None
                       and t["w_d0"] - d_now >= max(0.45, t["w_n"] * STRIDE_M * 0.6))
        if seen_closer:
            t["progress_at"] = now           # moving even if no step was counted
        if done >= t["w_n"] or seen_closer:
            # leg finished but not arrived: the next short leg
            d_land = self._distance(hit)
            arrive = DOOR_NEAR_M if leg["kind"] == "door" else NEAR_M
            path = self.livemap.path_ahead(ignore=tuple(leg["words"])) if self.livemap else {"ok": True, "dist": None}
            room = (d_land - arrive) if d_land is not None else 1.5
            if path.get("ok") and path["dist"] is not None:
                room = min(room, path["dist"] - MARGIN_M)
            n = max(1, min(MAX_STEPS, int(max(0.0, room) / STRIDE_M + 0.3)))
            if abs(hit[0] - 0.5) > CENTRED * 1.5 or room < STRIDE_M * 0.5:
                self._plan_walk(t, leg, hit, steps, now, found=False)
                return
            self._say(t, "keep1" if n == 1 else "keep", now, n=n)
            t["w_n"], t["w_steps0"], t["w_d0"] = n, steps, d_land
            return
        # drifting off: a short nudge (at most every 3 s, only while walking)
        off = hit[0] - 0.5
        if abs(off) > 0.17:
            t["w_off_since"] = t.get("w_off_since") or now
            if now - t["w_off_since"] > 0.8 and now - t.get("w_nudge_at", 0) > 3 and trail.walking():
                t["w_nudge_at"] = now
                self._say(t, "left" if off < 0 else "right", now, instruction=False)
        else:
            t["w_off_since"] = None
        self._repeat_if_still(t, now)

    def _arrived(self, leg: dict, hit) -> bool:
        d = self._distance(hit)
        if leg["kind"] == "door":
            return (d is not None and d <= DOOR_NEAR_M and abs(hit[0] - 0.5) < 0.25) or hit[1] >= 0.9
        if leg["kind"] == "target":
            pitch = compass.pitch_now() or 0
            return ((d is not None and d <= REACH_M and abs(hit[0] - 0.5) < 0.3) or (hit[1] >= NEAR_HEIGHT and abs(hit[0] - 0.5) < CENTRED * 1.5)
                    or (d is not None and d <= 1.5 and pitch >= 35 and abs(hit[0] - 0.5) < 0.25))
        return False

    def _arrive(self, t: dict, leg: dict, now: float) -> None:
        if leg["kind"] == "door":
            _, _, steps = trail.position()
            self._say(t, "door_here", now, urgent=True)
            self._set_mode(t, "through", now, through_steps0=steps)
        else:
            hit_d = t.get("arrive_d")
            name = t.pop("arrive_cue", None) or ("near_step" if hit_d is not None and hit_d > NEAR_M else "near")
            self._cue(name, t, urgent=True)
            print(f"[guide] arrived ({name}, object at {hit_d if hit_d is None else round(hit_d, 2)} m)", flush=True)
            self.stop_guiding()

    def _next_leg(self, t: dict, now: float) -> None:
        t["li"] += 1
        t["hits"].clear()
        if t["li"] >= len(t["legs"]):
            if t["legs"][-1]["kind"] == "gps" and not t["legs"][-1].get("words"):
                self._cue("place_here", t, urgent=True)     # 3.10: a saved place reached by GPS
            self.stop_guiding()
            return
        if t["legs"][t["li"]]["kind"] == "place":
            self._set_mode(t, "look", now, looked=False)
            return
        nxt = t["legs"][t["li"]]
        self._set_mode(t, "look", now, looked=False)
        self._say(t, "next_door" if nxt["kind"] == "door" else "now_target", now, instruction=False)

    # ---------------------------------------------------------------- scanning
    def _start_scan(self, t: dict, side: str, now: float, say: bool = True) -> None:
        L = self._lang(t)
        if say:
            self._say(t, "scan", now, side=SIDE_WORD[side][L])
        self._set_mode(t, "scan", now, scan_side=side, scan_turned=0.0, scan_prev=compass.now())

    def _scan_failed(self, t: dict, leg: dict, heading, steps: int, now: float) -> None:
        """A full turn without seeing it.
        3.8:
          - a DOOR not found -> it may have been counted by mistake: skip it, look for the next door or
            the object itself (before: it gave up / looped on "keep turning");
          - the OBJECT not found -> first the step-track direction (face it, walk a few safe steps, look
            again - at most twice); "it's probably in another room" only if the step track says it's
            more than ~6 m away (in the coffee shop it said that with the laptop 4 m away, no door)."""
        t["scan_fails"] = t.get("scan_fails", 0) + 1
        hb = self._hint(leg)
        if leg["kind"] == "door":
            print(f"[guide] door {t['li'] + 1} not found after a full turn -> skipped", flush=True)
            self._say(t, "door_skip", now, urgent=True, instruction=False, obj=t["legs"][-1]["label"])
            t["li"] += 1
            t["hits"].clear()
            t["scan_fails"] = 0
            nxt = t["legs"][t["li"]]
            hb2 = self._hint(nxt)
            turn = relative(hb2, heading) if (hb2 is not None and heading is not None) else 0
            self._start_scan(t, "left" if turn < 0 else "right", now)
            return
        if hb is not None and heading is not None and t["scan_fails"] <= 2:
            self._set_mode(t, "face", now, face_bearing=hb, face_said=False)
            return
        far = self._goal_distance(leg)
        if leg["kind"] == "target" and not t.get("door_fallback") and far is not None and far > FAR_GOAL_M \
                and not any(l["kind"] == "door" for l in t["legs"][:t["li"]]):
            t["door_fallback"] = True
            t["scan_fails"] = 0
            t["legs"].insert(t["li"], {"kind": "door", "words": ["door", "doorway"], "label": None,
                                       "hint_pos": leg.get("hint_pos"), "hint_bearing": leg.get("hint_bearing")})
            t["hits"].clear()
            self._say(t, "other_room", now, urgent=True, instruction=False, obj=leg["label"])
            hb2 = self._hint(t["legs"][t["li"]])
            turn = relative(hb2, heading) if (hb2 is not None and heading is not None) else 0
            self._start_scan(t, "left" if turn < 0 else "right", now)
            return
        self.stop_guiding("not_found")

    def _homing(self, t: dict, leg: dict, heading, steps: int, now: float) -> bool:
        """3.8.3: start a homing step if we know (from the step track) where the object should be and it is
        still more than ~1.3 m away. -> True if it took over."""
        if leg["kind"] not in ("target", "place") or leg.get("hint_pos") is None or heading is None:
            return False
        d = self._goal_distance(leg)
        hb = self._hint(leg)
        if d is None or hb is None or d <= HOME_NEAR_M:
            if t.get("homing") and not t.get("home_near_said"):
                t["home_near_said"] = True
                print(f"[guide] homing: at the spot where the {leg['label']} should be (~{d or 0:.1f} m) -> look around",
                      flush=True)
            return False
        t["homing"] = True
        x0, y0, _ = trail.position()
        print(f"[guide] homing: {leg['label']} should be {d:.1f} m away, bearing {hb:.0f} (you face {heading:.0f}) "
              f"| you ({x0:.1f},{y0:.1f}) -> it ({leg['hint_pos'][0]:.1f},{leg['hint_pos'][1]:.1f})", flush=True)
        self._set_mode(t, "face", now, face_bearing=hb, face_said=False)
        self._face(t, leg, heading, steps, now)
        return True

    def _goal_distance(self, leg: dict) -> float | None:
        if leg.get("hint_pos") is None:
            return None
        x0, y0, _ = trail.position()
        return math.dist((x0, y0), leg["hint_pos"])

    def _face(self, t: dict, leg: dict, heading, steps: int, now: float) -> None:
        """Turn until facing a direction (GPS legs, or the step-track hint after a failed scan)."""
        L = self._lang(t)
        if leg["kind"] == "gps":
            g = gps.now()
            if g is None:
                return
            b, d = gps_bearing(g, leg["gps"])
            if d <= max(GPS_NEAR_M, g.acc):
                self._next_leg(t, now)
                return
            t["face_bearing"], t["gps_d"] = b, d
        if t.get("homing") and leg["kind"] != "gps":
            hb = self._hint(leg)
            if hb is not None:
                t["face_bearing"] = hb                 # the line home moves as you move: recompute it
        b = t.get("face_bearing")
        if b is None or heading is None:
            return
        turn = relative(b, heading)
        if abs(turn) <= (20 if t.get("homing") else 15):
            path = self.livemap.path_ahead(ignore=tuple(leg["words"])) if self.livemap else {"ok": True, "dist": None,
                                                                                              "visible": 3.0}
            if not path["ok"]:
                return                            # _safety asks to raise the phone if they move
            room = (path["dist"] if path["dist"] is not None else min(path["visible"], 4.0)) - MARGIN_M
            limit = 6 if leg["kind"] == "gps" else 3
            n = max(0, min(limit, int(room / STRIDE_M)))
            if t.get("homing") and leg["kind"] != "gps":
                left_m = self._goal_distance(leg) or 0.0
                n = min(n, max(1, int((left_m - 0.8) / STRIDE_M + 0.5)))   # don't walk past where it is
            if n == 0:
                self._say(t, "avoid", now, side=SIDE_WORD["right"][L])
                self._set_mode(t, "avoid", now)
                return
            if leg["kind"] == "gps":
                self._say(t, "gps_walk", now, urgent=True, m=int(round(t["gps_d"])), n=n)
            elif t.get("homing") and not t.get("face_said"):
                self._say(t, "home_walk", now, urgent=True, n=n)   # already facing it: no "stop" needed
            else:
                self._say(t, "clear_walk", now, urgent=True, n=n)
            self._set_mode(t, "walk", now, w_n=n, w_steps0=steps, w_blind=True)
            return
        if not t.get("face_said"):
            t["face_said"] = True
            self._say(t, "face", now, side=SIDE_WORD["left" if turn < 0 else "right"][L])
        else:
            self._repeat_if_still(t, now)

    def _gps_leg(self, t: dict, leg: dict, heading, steps: int, now: float) -> None:
        if t["mode"] == "walk":
            self._follow_walk(t, leg, None, steps, heading, now)
        else:
            if t["mode"] != "face":
                self._set_mode(t, "face", now, face_said=False)
            self._face(t, leg, heading, steps, now)

    def _repeat_if_still(self, t: dict, now: float) -> None:
        """No movement for ~9 s after an instruction -> say it again (twice at most)."""
        if t["said"] and now - t["progress_at"] > REPEAT_S and now - t["said_at"] > REPEAT_S and t["repeats"] < 2:
            name, fmt = t["said"]
            self._cue(name, t, **fmt)
            t["said_at"], t["repeats"] = now, t["repeats"] + 1

    # ---------------------------------------------------------------- helpers
    def _hint(self, leg: dict) -> float | None:
        """Compass bearing where the landmark probably is (from the step track - a HINT only)."""
        if leg.get("hint_pos") is not None:
            x0, y0, _ = trail.position()
            b, d = bearing_to((x0, y0), leg["hint_pos"])
            return b if d > 0.5 else None
        return leg.get("hint_bearing")

    @staticmethod
    def _hfov() -> float:
        return 39.0     # portrait iPhone main camera (see depth.fov)

    def _depth_ok(self) -> bool:
        return bool(self.livemap) and self.livemap.depth_working()

    def _seg_door(self) -> list:
        lv = self.livemap.last_view if self.livemap else {}
        if not lv or time.time() - lv.get("ts", 0) > 1.0:
            return []
        return [(o["x"], o["height"], o["conf"], o["box"]) for o in lv.get("objects", [])
                if o.get("source") == "segmentation" and o["label"] == "door"]

    def _measure(self, frame, hit, now: float) -> None:
        """3.7: SAM outline of the object (prompted with its box) -> median depth on its own pixels."""
        masker = getattr(self.livemap, "masker", None)
        ld = getattr(self.livemap, "last_depth", None)
        if masker is None or ld is None or now - self._sam_at < 0.33 or time.time() - ld[0] > 1.0:
            return
        self._sam_at = now
        try:
            import numpy as np
            m = masker.mask(frame, hit[3], ld[1].shape)
            if m is not None and m.sum() >= 4:
                self._sam = (time.time(), hit[0], float(np.median(ld[1][m])))
        except Exception as e:
            print(f"[guide] outline failed: {e}", flush=True)

    def _distance(self, hit) -> float | None:
        if hit is None:
            return None
        if self._sam and time.time() - self._sam[0] < 0.8 and abs(self._sam[1] - hit[0]) < 0.1:
            return self._sam[2]
        # 3.8: no SAM outline -> median depth in the middle of the object's own box (before: the distance of
        # whatever the live map had found near that spot - for a laptop it missed, that was the bed's)
        ld = getattr(self.livemap, "last_depth", None) if self.livemap else None
        if ld is not None and len(hit) > 3 and time.time() - ld[0] < 1.5:
            try:
                import numpy as np
                depth = ld[1]
                H, W = depth.shape[:2]
                x1, y1, x2, y2 = hit[3]
                cx1, cx2 = x1 + (x2 - x1) * 0.25, x2 - (x2 - x1) * 0.25
                cy1, cy2 = y1 + (y2 - y1) * 0.25, y2 - (y2 - y1) * 0.25
                patch = depth[int(cy1 * H):max(int(cy2 * H), int(cy1 * H) + 1), int(cx1 * W):max(int(cx2 * W), int(cx1 * W) + 1)]
                if patch.size:
                    return float(np.median(patch))
            except Exception:
                pass
        lv = self.livemap.last_view if self.livemap else {}
        if not lv or time.time() - lv.get("ts", 0) > 1.0:
            return None
        objs = [o for o in lv.get("objects", []) if o.get("distance") is not None]
        best = min(objs, key=lambda o: abs(o["x"] - hit[0]), default=None)
        return best["distance"] if best and abs(best["x"] - hit[0]) < 0.12 else None

    @staticmethod
    def _obj_name(label: str | None, lang: str) -> str:
        names = OBSTACLE_NAMES.get(label or "")
        return names.get(lang, names["en"]) if names else OBSTACLE_WORD[lang]


# Only names the detector is reliable on are spoken; anything else is "Something" (it called a chair
# an "escalator" and a monitor a "television" in the tests - a wrong name is worse than none).
OBSTACLE_NAMES = {
    "table": {"en": "A table", "ar": "طاولة", "fr": "Une table", "es": "Una mesa"},
    "desk": {"en": "A desk", "ar": "مكتب", "fr": "Un bureau", "es": "Un escritorio"},
    "chair": {"en": "A chair", "ar": "كرسي", "fr": "Une chaise", "es": "Una silla"},
    "couch": {"en": "A sofa", "ar": "كنباية", "fr": "Un canapé", "es": "Un sofá"},
    "bed": {"en": "A bed", "ar": "تخت", "fr": "Un lit", "es": "Una cama"},
    "door": {"en": "A door", "ar": "باب", "fr": "Une porte", "es": "Una puerta"},
    "person": {"en": "Someone", "ar": "حدا", "fr": "Quelqu'un", "es": "Alguien"},
    "stairs": {"en": "Stairs", "ar": "درج", "fr": "Un escalier", "es": "Escaleras"},
    "shelf": {"en": "A shelf", "ar": "رفّ", "fr": "Une étagère", "es": "Una estantería"},
    "cabinet": {"en": "A cabinet", "ar": "خزانة", "fr": "Un meuble", "es": "Un mueble"},
    "potted plant": {"en": "A plant", "ar": "زرعة", "fr": "Une plante", "es": "Una planta"},
    "trash can": {"en": "A bin", "ar": "سلّة", "fr": "Une poubelle", "es": "Una papelera"},
    "pillar": {"en": "A pillar", "ar": "عمود", "fr": "Un pilier", "es": "Una columna"},
    "pole": {"en": "A pole", "ar": "عمود", "fr": "Un poteau", "es": "Un poste"},
    "car": {"en": "A car", "ar": "سيارة", "fr": "Une voiture", "es": "Un coche"},
    "bench": {"en": "A bench", "ar": "بنك", "fr": "Un banc", "es": "Un banco"},
    "bicycle": {"en": "A bike", "ar": "بيسكليت", "fr": "Un vélo", "es": "Una bici"},
    # 3.7: names that segmentation gives
    "wall": {"en": "A wall", "ar": "حيط", "fr": "Un mur", "es": "Una pared"},
    "counter": {"en": "A counter", "ar": "كونتوار", "fr": "Un comptoir", "es": "Un mostrador"},
    "bag": {"en": "A bag", "ar": "شنطة", "fr": "Un sac", "es": "Una bolsa"},
    "glass": {"en": "Glass", "ar": "قزاز", "fr": "Une vitre", "es": "Un cristal"},
    "railing": {"en": "A railing", "ar": "درابزين", "fr": "Une rambarde", "es": "Una barandilla"},
}
