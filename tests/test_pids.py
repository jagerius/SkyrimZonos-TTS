"""E3.T4.M1 — PID files, kill_tree() and scripts/Stop.ps1 (v1).

Every test spawns a REAL child (``python -m http.server`` on a live port),
records it as a ``.pid`` file in a tmp ``SZ_PIDS_DIR`` and proves the kill
contract on the OS itself: ``taskkill /T /F`` exits 0, the port stops
accepting (connect refused) and no orphan python.exe survives. Stop.ps1 is
invoked exactly the way an operator would (``powershell -File``) but through
``subprocess`` — the pytest child env, not the agent's gated terminal.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from skyrimzonos import resources

#: Repo-root Stop.ps1 (same tree as the package under test).
STOP_PS = Path(__file__).resolve().parents[1] / "scripts" / "Stop.ps1"

#: How long the fake server may take to start listening.
SERVER_READY_TIMEOUT_S = 10.0

#: An int32 PID no live process can carry — the "stale pid file" fixture.
DEAD_PID = 2147483647


def _pick_free_port() -> int:
    """Ask the OS for a currently unbound port (bind to 0, then release)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_until_listening(port: int, proc: subprocess.Popen) -> None:
    """Block until the child accepts (or refuse loudly, reaping nothing)."""
    deadline = time.monotonic() + SERVER_READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"child http.server umarl przy starcie (kod {proc.returncode})")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            try:
                probe.connect(("127.0.0.1", port))
            except OSError:
                time.sleep(0.1)
                continue
        return
    proc.kill()
    pytest.fail(f"port {port} nie zostal obsluzony w {SERVER_READY_TIMEOUT_S} s")


def _spawn_http_server(pids_dir: Path, name: str = "httpserver") -> tuple[subprocess.Popen, int, Path]:
    """Live ``python -m http.server`` + ``<pids>/<name>.pid`` (wrapper-shaped).

    The pid file mirrors what ``app.main()`` writes at startup; the child
    stands in for the wrapper so Stop.ps1 gets a real taskkill target.
    """
    port = _pick_free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_until_listening(port, proc)
    pid_file = pids_dir / f"{name}.pid"
    pid_file.write_text(f"{proc.pid}\n", encoding="ascii")
    return proc, port, pid_file


@pytest.fixture()
def reaper():
    """Guarantee zero orphans: any child left alive gets kill_tree'd on teardown."""
    children: list[subprocess.Popen] = []
    yield children
    for child in children:
        if child.poll() is None:
            resources.kill_tree(child.pid)
            child.wait(timeout=10)


def test_write_pid_honours_sz_pids_dir(tmp_path, monkeypatch) -> None:
    """``SZ_PIDS_DIR`` redirects write_pid wholesale; file holds our PID."""
    pids = tmp_path / "pids"
    monkeypatch.setenv(resources.PIDS_DIR_ENV, str(pids))
    path = resources.write_pid("wrapper")
    assert path == pids / "wrapper.pid"
    assert path.read_text(encoding="ascii").strip() == str(os.getpid())


def test_kill_tree_frees_port_and_reaps_child(reaper, tmp_path) -> None:
    """Direct kill_tree(): taskkill exits 0, port refused within 2 s, no orphan."""
    proc, port, _ = _spawn_http_server(tmp_path)
    reaper.append(proc)
    assert resources.kill_tree(proc.pid, port=port) is True
    proc.wait(timeout=10)  # the OS reaped it — an orphan would hang here
    assert resources.port_is_free(port) is True


def test_kill_tree_reports_dead_pid() -> None:
    """A pid that never existed fails kill_tree (False) — Stop.ps1 routes it to ``dead:``."""
    assert resources.kill_tree(DEAD_PID) is False


def test_stop_ps1_stops_live_and_prunes_dead(reaper, tmp_path) -> None:
    """Stop.ps1 over a tmp pids dir: live child stopped, stale file pruned, exit 0.

    Report contract (frozen by the card): ``stopped: <name> <pid>`` for the
    live tree, ``dead: <name>`` for the stale file, both files removed, the
    port refused afterwards and zero orphan http.server processes.
    """
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("brak powershell.exe na tej maszynie")
    pids = tmp_path / "pids"
    pids.mkdir()
    proc, port, pid_file = _spawn_http_server(pids)
    reaper.append(proc)
    ghost = pids / "ghost.pid"
    ghost.write_text(f"{DEAD_PID}\n", encoding="ascii")

    cmd: list[str] = [
        str(powershell),
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(STOP_PS),
        "-PidsDir",
        str(pids),
    ]

    completed = subprocess.run(
        cmd,
        check=False,  # the assert on returncode below *is* the Stop.ps1 verdict
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"stopped: httpserver {proc.pid}" in completed.stdout
    assert "dead: ghost" in completed.stdout
    assert not pid_file.exists()
    assert not ghost.exists()
    proc.wait(timeout=10)  # killed for real — an orphan http.server would survive
    assert resources.port_is_free(port) is True
