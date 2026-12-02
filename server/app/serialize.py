"""Database rows -> JSON the dashboard understands (file paths become URLs)."""
from __future__ import annotations

from datetime import datetime

from . import config

_FIELDS = ("id", "session_id", "width", "height", "sharpness", "brightness", "contrast", "noise", "novelty",
           "keep_reason", "enhancements", "faces_blurred", "ocr_text", "ocr_conf", "ocr_items", "objects",
           "lat", "lon", "heading", "pinned", "caption", "caption_tags", "caption_model", "caption_ms")


def frame_json(row: dict) -> dict:
    captured: datetime = row["captured_at"]
    out = {k: row.get(k) for k in _FIELDS}
    out.update({
        "captured_at": captured.timestamp(),
        "expires_at": None if row["pinned"] else captured.timestamp() + config.RETENTION_MINUTES * 60,
        "enriched": row.get("enriched_at") is not None,
        "described": row.get("described_at") is not None,
        "image": f"/media/{row['image_path']}",
        "thumb": f"/media/{row['thumb_path']}",
        "original": f"/media/{row['original_path']}" if row.get("original_path") else None,
    })
    for extra in ("score", "distance"):
        if extra in row and row[extra] is not None:
            out[extra] = round(float(row[extra]), 4)
    return out
