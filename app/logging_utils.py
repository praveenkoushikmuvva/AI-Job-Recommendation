"""Structured logging helpers that redact credentials and sensitive text."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

_SECRET_PATTERN = re.compile(
    r"(gsk_[A-Za-z0-9_\-]+|AIza[A-Za-z0-9_\-]+|Bearer\s+[A-Za-z0-9._\-]+|key=[A-Za-z0-9_\-]+)",
    re.IGNORECASE,
)


def redact_sensitive(value: str) -> str:
    """Mask API tokens or bearer strings before writing log output."""
    return _SECRET_PATTERN.sub("[REDACTED]", value)


class StructuredFormatter(logging.Formatter):
    """Render log records as single-line structured JSON with credential redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact_sensitive(record.getMessage()),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            for k, v in extra.items():
                if k.lower() in {"api_key", "token", "authorization", "resume_text", "password"}:
                    payload[k] = "[REDACTED]"
                elif isinstance(v, str):
                    payload[k] = redact_sensitive(v)
                else:
                    payload[k] = v
        if record.exc_info:
            payload["exc"] = redact_sensitive(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Configure and return a module logger with structured formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredFormatter())
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    return logger


def log_event(logger: logging.Logger, level: int, message: str, **fields: Any) -> None:
    """Emit a structured log line with safe extra fields."""
    logger.log(level, message, extra={"extra_fields": fields})
