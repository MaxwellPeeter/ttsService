"""Unified logging setup for TTS Service.

Usage:
    from tts_service.utils.logging import setup_logging, set_request_id

    setup_logging()
    set_request_id("a1b2c3d4")  # injected into all subsequent log lines
"""

import contextvars
import logging
import logging.handlers
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Context variable — one per async request
_req_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("req_id", default="")


def set_request_id(req_id: str) -> None:
    """Set the request ID for the current async context."""
    if req_id:
        _req_id_ctx.set(req_id)


class RequestIDFilter(logging.Filter):
    """Inject req_id from async context into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.req_id = _req_id_ctx.get("")
        return True


class ConsoleFormatter(logging.Formatter):
    """Human-readable format with colors for terminal."""

    GREY = "\x1b[38;20m"
    YELLOW = "\x1b[33;20m"
    RED = "\x1b[31;20m"
    RESET = "\x1b[0m"

    LEVEL_FMT = {
        logging.DEBUG: GREY,
        logging.INFO: "",
        logging.WARNING: YELLOW,
        logging.ERROR: RED,
        logging.CRITICAL: RED,
    }

    def format(self, record):
        color = self.LEVEL_FMT.get(record.levelno, "")
        base = super().format(record)
        return f"{color}{base}{self.RESET}"


class JsonFormatter(logging.Formatter):
    """JSON-structured log lines for production (log aggregator friendly)."""

    def format(self, record):
        import json
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
        entry = {
            "ts": ts,
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid = getattr(record, "req_id", "")
        if rid:
            entry["req_id"] = rid
        if record.exc_info and record.exc_info[1]:
            entry["error"] = str(record.exc_info[1])
        return json.dumps(entry, ensure_ascii=False)


def setup_logging(
    level: str | int = "INFO",
    json_format: bool = False,
    file_dir: str | None = None,
    rotation: str = "midnight",
    backup_count: int = 30,
    max_bytes: int = 100 * 1024 * 1024,  # 100 MB
) -> None:
    """Configure root logger for tts_service with console + optional file output.

    Args:
        level: Log level name or int (DEBUG, INFO, WARNING, ERROR).
        json_format: If True, emit JSON to stdout. Otherwise colored console to stderr.
        file_dir: Directory for daily rotating log files. None = file output disabled.
        rotation: "midnight" for daily, "H" for hourly, or int bytes for size-based.
        backup_count: Number of rotated files to keep.
        max_bytes: Max file size before rotation (only for size-based rotation).
    """
    root = logging.getLogger("tts_service")
    root.setLevel(_resolve_level(level))
    root.handlers.clear()
    root.propagate = False

    rid_filter = RequestIDFilter()

    # Console handler
    console_fmt = "%(asctime)s | %(levelname)-7s | %(req_id)-10s | %(name)s | %(message)s"
    if json_format:
        console_h = logging.StreamHandler(sys.stdout)
        console_h.setFormatter(JsonFormatter())
    else:
        console_h = logging.StreamHandler(sys.stderr)
        console_h.setFormatter(ConsoleFormatter(fmt=console_fmt, datefmt="%H:%M:%S"))
    console_h.addFilter(rid_filter)
    root.addHandler(console_h)

    # File handler (optional)
    if file_dir:
        log_dir = Path(os.path.expandvars(file_dir))
        log_dir.mkdir(parents=True, exist_ok=True)

        if rotation == "midnight":
            file_h = logging.handlers.TimedRotatingFileHandler(
                filename=str(log_dir / "tts-service.log"),
                when="midnight",
                interval=1,
                backupCount=backup_count,
                encoding="utf-8",
            )
        elif rotation == "H":
            file_h = logging.handlers.TimedRotatingFileHandler(
                filename=str(log_dir / "tts-service.log"),
                when="H",
                interval=1,
                backupCount=backup_count,
                encoding="utf-8",
            )
        else:
            file_h = logging.handlers.RotatingFileHandler(
                filename=str(log_dir / "tts-service.log"),
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
        file_h.setFormatter(JsonFormatter())
        file_h.addFilter(rid_filter)
        root.addHandler(file_h)
        root.info("File logging enabled: %s (rotation=%s, keep=%d)", log_dir, rotation, backup_count)

    # Suppress verbose third-party loggers
    for noisy in ("uvicorn.access", "httpx", "huggingface_hub", "transformers", "kokoro"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _resolve_level(level: str | int) -> int:
    if isinstance(level, int):
        return level
    return getattr(logging, level.upper(), logging.INFO)


def get_logger(name: str) -> logging.Logger:
    """Get a child logger under tts_service namespace."""
    return logging.getLogger(f"tts_service.{name}")
