"""3.6 - credit meter: what each cloud call costs, counted as it happens, with a daily limit.

Why: the AI answers, the Lebanese voice and the backup models run on student credits (Azure $100,
AWS free plan). Testing every day before the presentation must not use them up, and the demo must
never fail because the credit ran out. So every call adds its real token counts (from the API's own
reply) or characters/seconds, times the price, to a running total saved in data/usage.json.

  - The dashboard shows "$ today / $ limit" and the total since the first day.
  - Over the DAILY limit (WOL_DAILY_BUDGET_USD, default $1.00), Yanwa switches to the FREE models
    (local Ollama for answers, Azure Layla for the Lebanese voice) until midnight - nothing breaks,
    it just gets a bit less smart. Raise the limit on demo day if you want.
  - The free-tier services (Azure Speech F0: 0.5 M characters of voice and 5 hours of listening per
    month) cost $0 but are counted too, so you can see how close you are to their monthly limits.

These are ESTIMATES from list prices (Nov 2026); the official numbers are in the Azure Sponsorships
portal and the AWS Billing console (see the README).
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import date

from . import config

# USD per unit. Token prices per 1 M tokens; voice by characters; listening by seconds.
PRICES = {
    "gpt-4.1-mini": {"in": 0.40 / 1e6, "out": 1.60 / 1e6},
    "gpt-4.1-nano": {"in": 0.10 / 1e6, "out": 0.40 / 1e6},
    "gpt-4o-mini": {"in": 0.15 / 1e6, "out": 0.60 / 1e6},
    # AWS (backup models) - estimates, check the AWS pricing page
    "pixtral-large": {"in": 2.00 / 1e6, "out": 6.00 / 1e6},
    "nova-2-lite": {"in": 0.30 / 1e6, "out": 2.50 / 1e6},
    # gpt-4o-mini-tts: ~$0.015 per minute of speech; speech runs ~14 characters per second
    "gpt-4o-mini-tts": {"chars": 0.015 / (60 * 14)},
    # free tiers (F0): $0, counted against the monthly limits
    "azure-tts": {"chars": 0.0},
    "azure-stt": {"seconds": 0.0},
    "ollama": {"in": 0.0, "out": 0.0},
}
FREE_MONTHLY = {"azure-tts": ("chars", 500_000), "azure-stt": ("seconds", 5 * 3600)}


def _price_key(model: str) -> str:
    m = model.lower()
    for k in PRICES:
        if k in m:
            return k
    if "pixtral" in m:
        return "pixtral-large"
    if "nova" in m:
        return "nova-2-lite"
    return "gpt-4.1-mini" if "gpt" in m else "ollama"


class Usage:
    def __init__(self) -> None:
        self.path = config.DATA_DIR / "usage.json"
        self.daily_limit = float(os.getenv("WOL_DAILY_BUDGET_USD", "1.00"))
        self._lock = threading.Lock()
        self.data: dict = {"days": {}, "months": {}, "total_usd": 0.0}
        try:
            self.data.update(json.loads(self.path.read_text()))
        except (OSError, ValueError):
            pass
        self._dirty_at = 0.0

    def add(self, service: str, model: str = "", **units: float) -> float:
        """Record one call. units: in= / out= (tokens), chars=, seconds=. -> its cost in USD."""
        key = service if service in PRICES else _price_key(model or service)
        price = PRICES.get(key, {})
        usd = sum(price.get(u, 0.0) * float(v or 0) for u, v in units.items())
        today, month = date.today().isoformat(), date.today().isoformat()[:7]
        with self._lock:
            d = self.data["days"].setdefault(today, {"usd": 0.0, "calls": 0, "by": {}})
            d["usd"] += usd
            d["calls"] += 1
            b = d["by"].setdefault(key, {"usd": 0.0, "calls": 0})
            b["usd"] += usd
            b["calls"] += 1
            for u, v in units.items():
                b[u] = b.get(u, 0) + float(v or 0)
            m = self.data["months"].setdefault(month, {})
            for u, v in units.items():
                m[f"{key}.{u}"] = m.get(f"{key}.{u}", 0) + float(v or 0)
            self.data["total_usd"] += usd
            # keep 60 days
            for old in sorted(self.data["days"])[:-60]:
                self.data["days"].pop(old, None)
        self._save()
        return usd

    def _save(self) -> None:
        now = time.time()
        if now - self._dirty_at < 2:
            return
        self._dirty_at = now
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                text = json.dumps(self.data, indent=1)
            self.path.write_text(text)
        except OSError:
            pass

    def today_usd(self) -> float:
        return self.data["days"].get(date.today().isoformat(), {}).get("usd", 0.0)

    def over_budget(self) -> bool:
        """True = use only free models until tomorrow (the demo can't be blocked by a dead credit)."""
        return self.daily_limit > 0 and self.today_usd() >= self.daily_limit

    def summary(self) -> dict:
        today = self.data["days"].get(date.today().isoformat(), {"usd": 0.0, "calls": 0, "by": {}})
        month = self.data["months"].get(date.today().isoformat()[:7], {})
        free = {k: f"{month.get(f'{k}.{u}', 0) / lim * 100:.1f}% of the free monthly {u}"
                for k, (u, lim) in FREE_MONTHLY.items()}
        return {"today_usd": round(today["usd"], 4), "daily_limit_usd": self.daily_limit,
                "over_budget": self.over_budget(), "total_usd": round(self.data["total_usd"], 4),
                "calls_today": today["calls"],
                "by_model_today": {k: round(v["usd"], 4) for k, v in today["by"].items()},
                "free_tiers_this_month": free}


usage = Usage()
