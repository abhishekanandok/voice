"""Logging + live event bus.

Every important step of a call goes through ``emit()``. It
1. prints one colourised, call-tagged line to the terminal, and
2. publishes the same event to the dashboard over WebSocket (``/ws/events``).
"""

import asyncio
import sys
import time
from pathlib import Path
from typing import Any

from loguru import logger

from .config import BACKEND_DIR, get_settings

ICONS = {
    "call": "📞",
    "context": "🧠",
    "vad": "🎙️",
    "stt": "📝",
    "llm_req": "🤖→",
    "llm_res": "🤖←",
    "tool": "🔧",
    "tts": "🔊",
    "latency": "⏱️",
    "guard": "🛡️",
    "rag": "📚",
    "memory": "💾",
    "exotel": "☎️",
    "error": "❌",
    "info": "ℹ️",
}

_LINE_FMT = (
    "<green>{time:HH:mm:ss.SSS}</green> "
    "<cyan>[{extra[call_id]}]</cyan> "
    "<level>{message}</level>"
)


def setup_logging() -> None:
    settings = get_settings()
    debug = settings.log_level.upper() == "DEBUG"
    for stream in (sys.stdout, sys.stderr):  # Windows consoles: make emoji/Devanagari printable
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    logger.remove()
    logger.configure(extra={"call_id": "server"})

    def our_filter(record) -> bool:
        # Our own app logs: always. Pipecat/library internals: only warnings+, unless DEBUG.
        name = record["name"] or ""
        if name.startswith("arogya_voice"):
            return True
        return debug or record["level"].no >= logger.level("WARNING").no

    logger.add(sys.stderr, format=_LINE_FMT, level="DEBUG" if debug else "INFO", filter=our_filter, colorize=True)
    log_dir = BACKEND_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    logger.add(
        Path(log_dir) / "app.log",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | [{extra[call_id]}] {name}:{line} | {message}",
        level="DEBUG",
        rotation="20 MB",
        retention=5,
        enqueue=True,
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# Dashboard event bus (in-process pub/sub; swap for Redis pub/sub when scaling
# to more than one worker process).
# --------------------------------------------------------------------------- #
_subscribers: set[asyncio.Queue] = set()


def subscribe() -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=1000)
    _subscribers.add(q)
    return q


def unsubscribe(q: asyncio.Queue) -> None:
    _subscribers.discard(q)


def _publish(event: dict[str, Any]) -> None:
    for q in list(_subscribers):
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass


LEVEL_FOR_KIND = {"error": "ERROR", "guard": "WARNING", "latency": "SUCCESS"}


def emit(call_id: str, kind: str, message: str, **data: Any) -> None:
    """Log a call event to the terminal and push it to the dashboard."""
    icon = ICONS.get(kind, "•")
    label = kind.upper().ljust(8)
    level = LEVEL_FOR_KIND.get(kind, "INFO")
    logger.bind(call_id=call_id).opt(colors=False).log(level, f"{icon} {label} {message}")
    _publish({"ts": time.time(), "call_id": call_id, "kind": kind, "message": message, "data": data})
