"""~15-minute status pulse for SkyrimZonos (E3.T3.M1, DESIGN §10).

A daemon thread started by ``app.main()`` writes an *atomic* snapshot of the
process to ``logs/status.json`` (tmp file + ``os.replace``) and appends one
``puls`` line to ``logs/pulse.log`` every ``speed.heartbeat_minutes``. The
same snapshot is callable by hand through :func:`tick_once` — tests pin the
clock with ``now``, ``SZ_STATUS_DEMO=1`` makes ``main()`` tick immediately.

Each tick also prunes ``output/``: files whose mtime is older than
``speed.output_keep_hours`` are deleted, but never anything younger than
:data:`MIN_OUTPUT_AGE_S` — a slow SkyrimNet download of a just-generated WAV
must never race the cleaner (card Uwaga: the floor is not negotiable).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

from . import __version__
from .config import PROJEKT_DIR, Config, load_config
from .resources import free_vram_gb

logger = logging.getLogger(__name__)

#: Snapshot file inside ``cfg.logging.dir`` (DESIGN §8/§10).
STATUS_FILENAME = "status.json"

#: Append-only one-line-per-pulse operator preview (DESIGN §10).
PULSE_FILENAME = "pulse.log"

#: ``jobs_15m`` window: jobs finished during the last 15 minutes (DESIGN §8).
JOBS_WINDOW_S = 15 * 60

#: Hard floor for :func:`prune_output` — a mod may still be fetching a
#: just-generated WAV over its slow HTTP thread; never delete below this age.
MIN_OUTPUT_AGE_S = 10 * 60

#: Env knob: ``1`` refuses the heartbeat thread even when main() asks for it
#: (tests and dev boxes keep zero background writers).
STATUS_OFF_ENV = "SZ_STATUS_OFF"

#: Env knob: ``1`` makes main() run one :func:`tick_once` right after READY,
#: so an operator verifies the pulse files without waiting a full interval.
STATUS_DEMO_ENV = "SZ_STATUS_DEMO"

#: Thread name visible in dumps and troubleshooting.
THREAD_NAME = "sz-heartbeat"

#: Job-finish timestamps driving ``jobs_15m``; a deque under the GIL is
#: enough (append right, prune left, len read — no cross-tick invariant).
_recent_jobs: deque[float] = deque()

#: Live (thread, stop-event) pairs created by :func:`start_heartbeat_thread`.
_active: list[tuple[threading.Thread, threading.Event]] = []


def note_job_finished(now: float | None = None) -> None:
    """Record one finished job for the ``jobs_15m`` window.

    ``now`` (epoch seconds) is injectable so tests can place jobs anywhere
    in or out of the window; production callers pass nothing.
    """
    _recent_jobs.append(time.time() if now is None else float(now))


def clear_jobs() -> None:
    """Drop the whole ``jobs_15m`` history (test isolation hook)."""
    _recent_jobs.clear()


def _jobs_in_window(now: float) -> int:
    """Count recorded jobs younger than :data:`JOBS_WINDOW_S`, pruning stale ones."""
    cutoff = now - JOBS_WINDOW_S
    while _recent_jobs and _recent_jobs[0] <= cutoff:
        _recent_jobs.popleft()
    return len(_recent_jobs)


def collect_status(now: float, cfg: Config) -> dict:
    """Build the status.json payload (DESIGN §8) for instant ``now``.

    Keys: ``ts`` (ISO, UTC), ``engine_health`` (bool), ``free_vram_gb``
    (``None`` when nvidia-smi is absent), ``jobs`` (in-flight counter),
    ``jobs_15m``, ``last_error``, ``decoder``, ``version``.
    :mod:`skyrimzonos.app` is imported lazily — app imports *this* module at
    top level, so a module-level import here would be a cycle.
    """
    from . import app as app_module  # lazy: breaks the status <-> app cycle

    return {
        "ts": datetime.fromtimestamp(now, tz=UTC).isoformat(),
        "engine_health": app_module.probe_engine_health(str(cfg.engine.url)) == "ok",
        "free_vram_gb": free_vram_gb(),
        "jobs": int(app_module._jobs),
        "jobs_15m": _jobs_in_window(now),
        "last_error": app_module._last_error,
        "decoder": str(cfg.engine.decoder),
        "version": __version__,
    }


def prune_output(output_dir: str | Path, now: float, keep_hours: float) -> int:
    """Delete ``output/`` files older than ``keep_hours`` (mtime age); return count.

    :data:`MIN_OUTPUT_AGE_S` is enforced on top of ``keep_hours``: even a
    ``keep_hours=0`` run leaves everything younger than 10 minutes untouched
    (download race). A missing directory is not an error — nothing to prune.
    Unlinkable files are logged and skipped, never raised at the pulse.
    """
    keep_s = max(0.0, float(keep_hours)) * 3600.0
    directory = Path(output_dir)
    if not directory.is_dir():
        return 0
    removed = 0
    for entry in directory.iterdir():
        if not entry.is_file():
            continue
        try:
            age = now - entry.stat().st_mtime
        except OSError:
            logger.warning("porzadki output/: nie moge odczytac mtime %s", entry)
            continue
        if age > keep_s and age >= MIN_OUTPUT_AGE_S:
            try:
                entry.unlink()
            except OSError:
                logger.warning("porzadki output/: nie moge usunac %s", entry, exc_info=True)
                continue
            removed += 1
            logger.info("porzadki output/: usunieto %s (wiek %.0f s)", entry.name, age)
    return removed


def tick_once(
    now: float | None = None,
    cfg: Config | None = None,
    *,
    logs_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """One pulse: atomic status.json + ``puls`` line in pulse.log + prune output/.

    Returns the payload dict (also its on-disk content). ``now``/``cfg`` and
    the two directory overrides are injectable for deterministic tests;
    defaults come from ``load_config()`` (``logging.dir``) and the app's
    ``output/`` directory. Directories are created on demand.
    """
    cfg = load_config() if cfg is None else cfg
    now = time.time() if now is None else float(now)
    payload = collect_status(now, cfg)

    from . import app as app_module  # lazy, only for the output/ constant

    logs = Path(logs_dir) if logs_dir is not None else Path(cfg.logging.dir)
    out = Path(output_dir) if output_dir is not None else PROJEKT_DIR / app_module.OUTPUT_DIRNAME
    logs.mkdir(parents=True, exist_ok=True)

    # Atomic replace: a reader (dashboard, Stop.ps1) never sees half a file.
    tmp_path = logs / f"{STATUS_FILENAME}.{os.getpid()}.tmp"
    status_path = logs / STATUS_FILENAME
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, status_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    line = (
        f"puls ts={payload['ts']} engine_health={payload['engine_health']} "
        f"free_vram_gb={payload['free_vram_gb']} jobs={payload['jobs']} "
        f"jobs_15m={payload['jobs_15m']}\n"
    )
    with open(logs / PULSE_FILENAME, "a", encoding="utf-8") as handle:
        handle.write(line)

    prune_output(out, now=now, keep_hours=cfg.speed.output_keep_hours)
    return payload


def _pulse_loop(interval_s: float, stop: threading.Event, cfg: Config) -> None:
    """Thread body: tick every ``interval_s`` until :func:`stop_heartbeat`."""
    while not stop.wait(interval_s):
        try:
            tick_once(cfg=cfg)
        except Exception:
            # One bad pulse must never kill the pulse; log and wait for the next.
            logger.exception("pul status.json nieudany — kolejna proba za %.0f s", interval_s)


def start_heartbeat_thread(cfg: Config, interval_minutes: float | None = None) -> threading.Thread | None:
    """Start the daemon pulse thread; ``None`` when a knob disables it.

    ``speed.heartbeat_minutes`` <= 0 or ``SZ_STATUS_OFF=1`` mean *no thread*
    (tests keep zero background writers). The thread is a daemon, so it
    never blocks interpreter exit; :func:`stop_heartbeat` ends it early
    (E3.T4 shutdown contract).
    """
    interval = float(cfg.speed.heartbeat_minutes if interval_minutes is None else interval_minutes)
    if interval <= 0:
        logger.info("pul statusu wylaczony (heartbeat_minutes=%s)", interval)
        return None
    if os.environ.get(STATUS_OFF_ENV) == "1":
        logger.info("pul statusu wylaczony (%s=1)", STATUS_OFF_ENV)
        return None
    stop = threading.Event()
    thread = threading.Thread(
        target=_pulse_loop,
        args=(interval * 60.0, stop, cfg),
        name=THREAD_NAME,
        daemon=True,
    )
    _active.append((thread, stop))
    thread.start()
    logger.info("pul statusu wystartowal (co %.1f min)", interval)
    return thread


def stop_heartbeat() -> None:
    """Ask every live pulse thread to stop now (used by shutdown, E3.T4)."""
    for thread, stop in _active:
        stop.set()
    _active.clear()
