"""Free-VRAM probe gating the startup (E3.T2.M1).

The wrapper must never heat a GPU that has no room: ``nvidia-smi`` answers
how much VRAM is free and :func:`assert_free_vram` refuses the start below
``speed.min_free_vram_gb`` — before warm-up, so a full GPU never gets
warmed. Machines without nvidia-smi (CI, non-NVIDIA boxes) measure
``None``: the gate logs a WARNING and lets the start through.
``SZ_SKIP_VRAM=1`` skips the whole check (tests and dev boxes).
"""
from __future__ import annotations

import logging
import os
import socket
import subprocess
import time
from pathlib import Path

from .config import PROJEKT_DIR, Config

logger = logging.getLogger(__name__)

#: Startup query; with ``nounits`` every line is one GPU as a plain MiB
#: number (one line per installed GPU) and ALL lines are parsed (ZONOS-VRAM-1).
NVIDIA_SMI_ARGS = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]

#: nvidia-smi must answer fast or not at all — a hung driver never blocks boot.
NVIDIA_SMI_TIMEOUT_S = 5.0

#: Env knob: ``1`` skips the whole VRAM gate (conftest sets it globally).
SKIP_VRAM_ENV = "SZ_SKIP_VRAM"

#: ``nounits`` MiB are binary MiB, so GiB = MiB / 1024.
_MIB_PER_GB = 1024.0

#: Windows HIGH_PRIORITY_CLASS (winbase.h) — what ``speed.priority: "high"``
#: maps to (E3.T3.M1); the game host stays below us, never above.
HIGH_PRIORITY_CLASS = 0x80


def raise_priority(priority: str = "high") -> bool:
    """Raise this process to the Windows HIGH priority class (E3.T3.M1).

    ``priority`` names the wanted class from ``speed.priority``; only
    ``"high"`` is implemented — any other value is a documented INFO no-op.
    Non-Windows boxes (no ``ctypes.windll``) and every SetPriorityClass
    failure collapse to a WARNING and ``False``: the app never dies over
    scheduling cosmetics. Returns ``True`` only when the OS accepted the
    class for this very process.
    """
    if str(priority or "").strip().lower() != "high":
        logger.info("priorytet %r nie jest 'high' — bez zmiany klasy priorytetu", priority)
        return False
    try:
        import ctypes
        from ctypes import wintypes

        # Typed on purpose: a bare GetCurrentProcess() result is a Python int
        # that ctypes truncates to 32 bits, and SetPriorityClass then fails
        # with ERROR_INVALID_HANDLE (6) — HANDLE widths must stay 64-bit.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # Windows-only
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        ok = kernel32.SetPriorityClass(handle, HIGH_PRIORITY_CLASS)
        last_error = 0 if ok else ctypes.get_last_error()
    except (AttributeError, OSError, ValueError):
        logger.warning(
            "Podniesienie priorytetu procesu nieudane (nie-Windows lub blad kernel32) — "
            "start z priorytetem domyslnym",
            exc_info=True,
        )
        return False
    if not ok:
        logger.warning(
            "SetPriorityClass(HIGH) zwrocil zero (err=%d) — kontynuujemy z priorytetem domyslnym",
            last_error,
        )
        return False
    logger.info("priorytet procesu podniesiony do HIGH (0x%X)", HIGH_PRIORITY_CLASS)
    return True


def free_vram_gb() -> float | None:
    """Best-GPU free VRAM in GB (max over ALL cards, MiB/1024); ``None`` on failure.

    Runs :data:`NVIDIA_SMI_ARGS` (one MiB line per GPU), parses every line
    and returns the MAXIMUM — the gate asks "can any GPU host the server?",
    not "is GPU 0 idle?" (ZONOS-VRAM-1: a multi-GPU box with an idle second
    card must start even when GPU 0 is busy). Unparsable lines are skipped;
    a missing binary, non-zero exit, timeout, empty output or no parsable
    number at all mean "cannot know" and collapse to ``None`` — never raises.
    """
    try:
        completed = subprocess.run(
            NVIDIA_SMI_ARGS,
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_S,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        # Missing/hung nvidia-smi is the normal state on CI and non-NVIDIA hosts.
        logger.debug("nvidia-smi wywolanie nieudane", exc_info=True)
        return None
    values: list[float] = []
    for line in (completed.stdout or "").strip().splitlines():
        try:
            values.append(float(line))
        except ValueError:
            logger.debug("pominieta nieprawidlowa linia nvidia-smi: %r", line)
    if not values:
        return None
    return max(values) / _MIB_PER_GB


def assert_free_vram(cfg: Config) -> None:
    """Refuse the start when NO GPU has ``speed.min_free_vram_gb`` free GB.

    The verdict comes from :func:`free_vram_gb`, i.e. the *best* installed
    GPU, not just GPU 0. ``SZ_SKIP_VRAM=1`` or a falsy threshold disables
    the gate entirely; an absent nvidia-smi (:func:`free_vram_gb` returning
    ``None``) logs a WARNING and allows the start (CI boxes have no GPU).
    Below the threshold the ASCII message goes to the log (with concrete
    knobs the user can pull, ZONOS-VRAM-1) and ``SystemExit(1)`` aborts
    ``main()`` before the warm-up ever heats the decoder.
    """
    if os.environ.get(SKIP_VRAM_ENV) == "1":
        logger.info("asert VRAM pominiety (%s=1)", SKIP_VRAM_ENV)
        return
    minimum = cfg.speed.min_free_vram_gb
    if not minimum:
        logger.info("asert VRAM wylaczony (speed.min_free_vram_gb = %r)", minimum)
        return
    free = free_vram_gb()
    if free is None:
        logger.warning(
            "Brak pomiaru wolnego VRAM (nvidia-smi niedostepny) — start bez asercji, "
            "jak na maszynach bez GPU (CI)"
        )
        return
    if free < minimum:
        message = (
            f"Brak {minimum:.1f} GB wolnego VRAM (jest {free:.1f} na najlepszym GPU) — "
            "zamknij inne aplikacje uzywajace GPU albo obniz prog speed.min_free_vram_gb "
            "w config.yaml. "
            "speed.min_free_vram_gb: 0 calkowicie wylacza bramke VRAM. "
            "Jednorazowe nadpisanie progu: set SZ_SPEED__MIN_FREE_VRAM_GB=2.0 przed start.bat. "
            "Task Manager bywa optymistyczny wzgledem nvidia-smi (rezerwacje WDDM) — "
            "wiarygodniejszy jest pomiar nvidia-smi."
        )
        logger.error(message)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# E3.T4.M1 — PID files and whole-tree kill (Stop.ps1 shares this contract).
# ---------------------------------------------------------------------------

#: Directory (project-root relative) of ``<name>.pid`` files (DESIGN §10);
#: the whole ``logs/`` tree is git-ignored, so pid files never reach git.
PIDS_DIR_RELPATH = ("logs", "pids")

#: Env knob: absolute override of the pids directory (tests use a tmp dir;
#: :func:`pids_dir` and ``scripts/Stop.ps1`` honour it via ``-PidsDir``).
PIDS_DIR_ENV = "SZ_PIDS_DIR"

#: ``taskkill`` must answer at once; a hung one means the OS call is broken.
TASKKILL_TIMEOUT_S = 10.0

#: How long :func:`kill_tree` waits for the OS to release the port after
#: ``/F`` — the card fixes the budget at 2 s (connect must get refused).
KILL_PORT_CONFIRM_TIMEOUT_S = 2.0

#: Probe timeout for a single ``connect()`` port check.
PORT_PROBE_TIMEOUT_S = 0.5


def pids_dir() -> Path:
    """Return the pids directory, honouring ``SZ_PIDS_DIR`` (created lazily).

    Default ``logs/pids`` under the project root; ``SZ_PIDS_DIR`` replaces it
    wholesale (tests point it at a tmp dir, Stop.ps1 gets the same dir via
    ``-PidsDir``). Creation happens in :func:`write_pid`, not here, so a
    read-only import never touches the disk.
    """
    override = os.environ.get(PIDS_DIR_ENV)
    if override:
        return Path(override)
    return PROJEKT_DIR / Path(*PIDS_DIR_RELPATH)


def write_pid(name: str, directory: str | Path | None = None) -> Path:
    """Write ``<pids>/<name>.pid`` with this process' PID; return the path.

    ``main()`` calls it as ``write_pid("wrapper")`` right at startup so
    Stop.ps1 always has a fresh PID to aim ``taskkill /T /F`` at. The
    directory is created on demand; the write is a plain truncate-and-write
    (one short line, readers tolerate a half-written file by skipping).
    """
    target = Path(directory) if directory is not None else pids_dir()
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{name}.pid"
    path.write_text(f"{os.getpid()}\n", encoding="ascii")
    logger.info("pid %d zapisany do %s", os.getpid(), path)
    return path


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    """True when nothing on ``host:port`` accepts a connection any more.

    The card phrases the kill proof as ``connect refused``, but a Windows
    filter driver (firewall/AV stack — measured on this host, E3.T4.M1) may
    silently DROP SYNs to unbound loopback ports, so a released port shows
    up as a connect *timeout* just as often as a refusal; a live listener
    still completes the connect instantly. Free therefore means "connect
    does not succeed": refusal or timeout, never a completed handshake.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(PORT_PROBE_TIMEOUT_S)
        try:
            probe.connect((host, int(port)))
        except ConnectionRefusedError:
            return True
        except TimeoutError:
            # Driver dropped the SYN — the port is released on such hosts.
            return True
        except OSError:
            # Some other transport failure: stay conservative, call it busy.
            return False
    return False


def kill_tree(pid: int, port: int | None = None) -> bool:
    """``taskkill /PID <pid> /T /F`` (argv list, never a shell); confirm death.

    ``/T`` takes the whole child tree down (the wrapper spawns engine
    helpers — name-based kills are forbidden by the card, PID-tree only).
    With ``port`` given, the OS must release it (connect refused, see
    :func:`port_is_free`) within :data:`KILL_PORT_CONFIRM_TIMEOUT_S` or the
    kill counts as failed. Returns ``True`` only when taskkill exited 0
    *and* the port (if any) went free; every failure path is a WARNING and
    ``False`` — the caller decides whether to escalate.
    """
    try:
        completed = subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
            check=False,  # the returncode below *is* the kill verdict
            capture_output=True,
            text=True,
            timeout=TASKKILL_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        logger.warning("taskkill dla pid %d nie zostal uruchomiony", pid, exc_info=True)
        return False
    if completed.returncode != 0:
        logger.warning(
            "taskkill /PID %d /T /F wyszedl z kodem %d: %s",
            pid,
            completed.returncode,
            (completed.stdout or completed.stderr or "").strip(),
        )
        return False
    if port is not None:
        deadline = time.monotonic() + KILL_PORT_CONFIRM_TIMEOUT_S
        while not port_is_free(port):
            if time.monotonic() >= deadline:
                logger.warning("port %d nadal zajety 2 s po taskkill pid %d", port, pid)
                return False
            time.sleep(0.1)
    logger.info("drzewo pid %d zabite (taskkill /T /F)", pid)
    return True
