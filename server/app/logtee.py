"""3.2 - also write the server window's output to logs/server-<date>-<time>.log, so a test session
can be looked at afterwards (or sent for help). Speech that was not for Yanwa is never printed, so
it is never in the log either. Logs older than 3 days are deleted at start-up."""
from __future__ import annotations

import sys
import time
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"


class _Tee:
    def __init__(self, stream, f) -> None:
        self.stream, self.f = stream, f

    def write(self, s):
        try:
            self.f.write(s)
            self.f.flush()
        except Exception:
            pass
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start() -> Path | None:
    try:
        LOG_DIR.mkdir(exist_ok=True)
        for old in LOG_DIR.glob("server-*.log"):
            if old.stat().st_mtime < time.time() - 3 * 86400:
                old.unlink()
        path = LOG_DIR / time.strftime("server-%Y%m%d-%H%M.log")
        f = open(path, "a", encoding="utf-8")
        sys.stdout = _Tee(sys.stdout, f)
        sys.stderr = _Tee(sys.stderr, f)
        return path
    except Exception:
        return None
