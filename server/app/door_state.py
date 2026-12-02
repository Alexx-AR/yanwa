"""3.9 - Bonus from the brief: "Warnings without being asked (closed door in front of you)".

Is a door OPEN or CLOSED? Answered with geometry, not guessed by a language model:

    closed door                    open door / doorway
    ┌──────────┐                   ┌──────────┐
    │  2.1 m   │  frame 2.1 m      │  5.8 m   │  frame 2.1 m      (depth map, metres)
    │  2.1 m   │                   │  (room   │
    │  2.1 m   │                   │  behind) │
    └──────────┘                   └──────────┘

  - The FRAME (thin strips just inside the left and right edges of the door's box) tells how far the door is.
  - The INSIDE of the box: a closed door is a flat surface at the same distance as its frame; through an open
    door you see the room behind, much farther away.
  - Segmentation adds a second vote: a closed door's leaf is labelled "door" by SegFormer (ADE20K), while an
    open doorway shows floor / wall / furniture of the next room.

    inside - frame >= 0.8 m                      -> open
    inside - frame <  0.35 m and flat (IQR small) -> closed
    in between                                    -> segmentation decides (door pixels >= 45 % -> closed)
"""
from __future__ import annotations

import numpy as np

OPEN_GAP_M = 0.8
CLOSED_GAP_M = 0.35
FLAT_IQR_M = 0.45


def door_state(depth: np.ndarray | None, box: list[float], seg: np.ndarray | None = None,
               door_ids: np.ndarray | None = None) -> tuple[str, float | None, dict]:
    """-> ("open" | "closed" | "unknown", door distance in metres, numbers for the log/dashboard)."""
    if depth is None or box is None:
        return "unknown", None, {}
    H, W = depth.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0.02 or bh <= 0.05:
        return "unknown", None, {}

    def region(a1, b1, a2, b2):
        c1, c2 = int(a1 * W), max(int(a1 * W) + 1, int(a2 * W))
        r1, r2 = int(b1 * H), max(int(b1 * H) + 1, int(b2 * H))
        return depth[max(0, r1):min(H, r2), max(0, c1):min(W, c2)]

    top, bot = y1 + bh * 0.2, y2 - bh * 0.2                # avoid the floor and the top of the frame
    left = region(x1, top, x1 + bw * 0.12, bot)
    right = region(x2 - bw * 0.12, top, x2, bot)
    inside = region(x1 + bw * 0.3, top, x2 - bw * 0.3, bot)
    if inside.size < 4 or (left.size + right.size) < 4:
        return "unknown", None, {}
    frame_d = float(np.median(np.concatenate([left.ravel(), right.ravel()])))
    in_d = float(np.median(inside))
    iqr = float(np.subtract(*np.percentile(inside, [75, 25])))
    gap = in_d - frame_d
    info = {"frame_m": round(frame_d, 2), "inside_m": round(in_d, 2), "gap_m": round(gap, 2), "iqr_m": round(iqr, 2)}

    seg_frac = None
    if seg is not None and door_ids is not None and len(door_ids):
        sh, sw = seg.shape[:2]
        s = seg[int(top * sh):max(int(top * sh) + 1, int(bot * sh)),
                int((x1 + bw * 0.3) * sw):max(int((x1 + bw * 0.3) * sw) + 1, int((x2 - bw * 0.3) * sw))]
        if s.size:
            seg_frac = float(np.isin(s, door_ids).mean())
            info["door_pixels"] = round(seg_frac, 2)

    if gap >= OPEN_GAP_M:
        state = "open"
    elif gap < CLOSED_GAP_M and iqr <= FLAT_IQR_M:
        state = "closed"
    elif seg_frac is not None:
        state = "closed" if seg_frac >= 0.45 else "open" if seg_frac <= 0.1 else "unknown"
    else:
        state = "unknown"
    return state, frame_d, info


__all__ = ["door_state"]
