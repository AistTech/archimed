import sys
import os
from datetime import UTC, datetime

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
_LEVELS = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3}

log_func = lambda level, msg, **ctx: (
    print(
        f"[{datetime.now(UTC).isoformat()}] {level:8s} {msg}" +
        (f" {ctx}" if ctx else ""),
        file=sys.stderr if level in ("WARNING", "ERROR") else sys.stdout,
    )
    if _LEVELS.get(level, 1) >= _LEVELS.get(LOG_LEVEL, 1)
    else None
)

debug = lambda msg, **ctx: log_func("DEBUG", msg, **ctx)
info = lambda msg, **ctx: log_func("INFO", msg, **ctx)
warning = lambda msg, **ctx: log_func("WARNING", msg, **ctx)
error = lambda msg, **ctx: log_func("ERROR", msg, **ctx)