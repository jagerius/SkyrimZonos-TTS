"""Logging setup for SkyrimZonos (DESIGN §10).

One :class:`~logging.handlers.RotatingFileHandler` on ``logs/skyrimzonos.log``
(10 MB × 5 rotations) plus a console stream. Everything is lazy: touching this
module writes nothing to disk — only :func:`configure_logging` (called by
``app.main()``) creates the log directory and file.
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import Config

#: Name of the rotating log file inside ``cfg.logging.dir`` (DESIGN §10).
LOG_FILENAME = "skyrimzonos.log"
#: Rotation budget required by DESIGN §10: 10 MB per file, 5 backups.
MAX_BYTES = 10 * 1024 * 1024
BACKUP_COUNT = 5
#: Line format: timestamp + level + originating module (DESIGN §10).
FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

#: Attribute marking handlers this module created, so repeat calls stay idempotent.
_CONFIGURED_MARKER = "_skyrimzonos_configured"


def configure_logging(cfg: Config) -> logging.Logger:
    """Attach rotating-file + console logging to the ``skyrimzonos`` tree.

    Idempotent: a second call replaces only the handlers this function added
    before; foreign handlers are left alone. The log directory is created on
    demand; if it cannot be written the app keeps console-only logging and
    warns instead of dying at boot.

    Args:
        cfg: loaded config; uses ``logging.dir`` (absolute, see config.PATH_FIELDS)
            and ``logging.level`` (``logging`` level name, unknown names → INFO).

    Returns:
        The ``skyrimzonos`` logger for callers such as ``app.main()``.
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, str(cfg.logging.level).upper(), logging.INFO))

    for handler in list(root.handlers):
        if getattr(handler, _CONFIGURED_MARKER, False):
            root.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(FORMAT)

    log_path = Path(cfg.logging.dir) / LOG_FILENAME
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=MAX_BYTES,
            backupCount=BACKUP_COUNT,
            encoding="utf-8",
        )
        setattr(file_handler, _CONFIGURED_MARKER, True)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError as exc:
        # Console-only fallback keeps the wrapper diagnosable without a disk.
        logging.getLogger(__name__).warning(
            "could not open log file %s: %s — falling back to console logging", log_path, exc
        )

    stream_handler = logging.StreamHandler(sys.stderr)
    setattr(stream_handler, _CONFIGURED_MARKER, True)
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    logger = logging.getLogger("skyrimzonos")
    logger.info(
        "logging to %s (level %s, rotate %d B x %d)",
        log_path,
        logging.getLevelName(root.level),
        MAX_BYTES,
        BACKUP_COUNT,
    )
    return logger
