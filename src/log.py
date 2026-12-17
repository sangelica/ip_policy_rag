"""Logging set-up for the whole project.

Modules only do:     logger = get_logger(__name__)
Entry points call:   setup_logging()   once, at start-up (app.py, src/mcp_server.py,
                     src/ingest.py, src/state_machine.py, and eval/conftest.py for the eval)

Everything goes to stderr, never stdout: the MCP server uses stdout for protocol messages.
Settings: argument > LOG_LEVEL / LOG_FORMAT environment variables > config.yaml `logging:`.
"""
import logging
import os
import sys
from pathlib import Path

from src.config import CONFIG

FORMATS = {
    # message only: eval logs keep lines like "RERANK 0.9123 <id>" that scripts/format_eval_log.py parses
    "plain": "%(message)s",
    # app, MCP server and later Lambda: when, how serious, which module
    "detailed": "%(asctime)s %(levelname)-7s %(name)s: %(message)s",
}

# third-party libraries that log a lot at DEBUG/INFO; kept at WARNING even when ours is DEBUG
NOISY = ("httpx", "httpx2", "httpcore", "httpcore2", "urllib3", "huggingface_hub", "chromadb",
         "sentence_transformers", "transformers", "docling", "langchain", "langgraph", "langsmith", "mcp",
         "asyncio", "watchdog", "PIL")


def setup_logging(level: str | None = None, fmt: str | None = None, file: Path | None = None) -> None:
    """Configure the root logger. Safe to call more than once: each call replaces the handlers.

    Args:
        level: DEBUG, INFO, WARNING or ERROR.
        fmt: "plain" (message only) or "detailed" (time, level, module, message).
        file: optional path; the same records are also written there, e.g. an eval run log.
    """
    cfg = CONFIG.get("logging") or {}
    level = (level or os.getenv("LOG_LEVEL") or cfg.get("level", "INFO")).upper()
    fmt = fmt or os.getenv("LOG_FORMAT") or cfg.get("format", "detailed")

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if file:
        file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(file, encoding="utf-8"))

    logging.basicConfig(level=level, format=FORMATS[fmt], handlers=handlers, force=True)
    for name in NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """A logger named after the module: pass __name__ (e.g. 'src.nodes')."""
    return logging.getLogger(name)
