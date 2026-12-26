"""Request ids and logging setup.

Every log line written while handling a request carries ``request_id``, and
the same id is forwarded to ``/predict`` as ``X-Request-ID`` so Role 4's
tracing can follow one chat turn across both services.
"""

from __future__ import annotations

import logging
import uuid
from contextvars import ContextVar

_request_id: ContextVar[str | None] = ContextVar("agent_request_id", default=None)


def current_request_id() -> str | None:
    return _request_id.get()


def set_request_id(value: str | None = None) -> str:
    """Use the caller's id when it looks safe, otherwise generate one."""
    if not value or len(value) > 64 or not all(ch.isalnum() or ch in "-_" for ch in value):
        value = uuid.uuid4().hex
    _request_id.set(value)
    return value


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = current_request_id() or "-"
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure the ``agent`` logger tree once (idempotent)."""
    logger = logging.getLogger("agent")
    logger.setLevel(level)
    if not any(getattr(h, "_agent_handler", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler._agent_handler = True  # type: ignore[attr-defined]
        handler.addFilter(_RequestIdFilter())
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s request_id=%(request_id)s %(message)s")
        )
        logger.addHandler(handler)
