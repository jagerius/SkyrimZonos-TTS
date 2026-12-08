"""E3.T3.M1: status pulse (status.json keys, output/ pruning, jobs_15m window),
Windows HIGH priority, and the heartbeat-thread startup knobs.

All pulses run against tmp dirs with an injected clock; the engine probe is
pointed at a closed port so it fails fast and deterministically, and the
nvidia-smi probe is monkeypatched wherever its real value would not matter.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from skyrimzonos import __version__, resources, status
from skyrimzonos.config import Config

#: Status keys frozen by the card (DESIGN §8 example plus E3 additions).
EXPECTED_KEYS = {
    "ts",
    "engine_health",
    "free_vram_gb",
    "jobs",
    "jobs_15m",
    "last_error",
    "decoder",
    "version",
}


@pytest.fixture(autouse=True)
def _clean_pulse_state():
    """Isolate module-level pulse state between tests (jobs window, threads)."""
    status.clear_jobs()
    status.stop_heartbeat()
    yield
    status.clear_jobs()
    status.stop_heartbeat()


def _fast_cfg(tmp_path: Path) -> Config:
    """Stock Config with a closed engine port and tmp logging dir."""
    cfg = Config()
    cfg.engine.url = "http://127.0.0.1:1"  # closed port: probe collapses in ms
    cfg.logging.dir = tmp_path / "logs"
    return cfg


def test_tick_once_writes_status_json_with_all_keys(tmp_path, monkeypatch):
    """One tick: atomic status.json carries every frozen key and prunes output/."""
    from skyrimzonos import app as app_module

    monkeypatch.setattr(status, "free_vram_gb", lambda: None)  # None is a legal value
    monkeypatch.setattr(app_module, "_jobs", 2)
    monkeypatch.setattr(app_module, "_last_error", "jakiś błąd")

    cfg = _fast_cfg(tmp_path)
    out = tmp_path / "output"
    out.mkdir()
    old = out / "job_stary.wav"
    old.write_bytes(b"x")
    old_age = time.time() - 8 * 3600
    os.utime(old, (old_age, old_age))
    fresh = out / "job_swiezy.wav"
    fresh.write_bytes(b"y")

    payload = status.tick_once(cfg=cfg, logs_dir=tmp_path / "logs", output_dir=out)

    status_path = tmp_path / "logs" / status.STATUS_FILENAME
    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert data == payload, "plik musi być dokładną zawartością zwróconego snapshotu"
    assert set(data) == EXPECTED_KEYS
    assert data["engine_health"] is False  # closed port => unreachable
    assert data["free_vram_gb"] is None
    assert data["jobs"] == 2
    assert data["jobs_15m"] == 0
    assert data["last_error"] == "jakiś błąd"
    assert data["decoder"] == cfg.engine.decoder
    assert data["version"] == __version__
    assert "T" in data["ts"] and "+00:00" in data["ts"]

    assert not old.exists(), "plik z mtime -8 h (keep 6 h) musi zniknąć"
    assert fresh.exists(), "świeży plik musi zostać nietknięty"

    pulse = (tmp_path / "logs" / status.PULSE_FILENAME).read_text(encoding="utf-8")
    assert pulse.startswith("puls ts=")


def test_prune_output_age_rules(tmp_path):
    """Keep window on mtime age; the 10-minute floor applies even at keep_hours=0."""
    out = tmp_path / "output"
    out.mkdir()
    now = time.time()

    def aged(name: str, age_s: float) -> Path:
        path = out / name
        path.write_bytes(b"a")
        os.utime(path, (now - age_s, now - age_s))
        return path

    old_8h = aged("job_8h.wav", 8 * 3600)
    young_5m = aged("job_5min.wav", 5 * 60)
    mid_15m = aged("job_15min.wav", 15 * 60)

    assert status.prune_output(out, now=now, keep_hours=6) == 1
    assert not old_8h.exists()
    assert young_5m.exists() and mid_15m.exists(), "wiek poniżej okna keep musi zostać"

    # keep_hours=0 could delete everything — the floor protects fresh downloads.
    assert status.prune_output(out, now=now, keep_hours=0) == 1
    assert not mid_15m.exists(), "15 min to już poza 10-minutową ochroną"
    assert young_5m.exists(), "pliku młodszego niż 10 min nie wolno ruszać nawet przy keep_hours=0"


def test_jobs_15m_is_a_time_window(tmp_path, monkeypatch):
    """The same recorded job counts now, and has aged out 16 minutes later."""
    monkeypatch.setattr(status, "free_vram_gb", lambda: 1.0)
    cfg = _fast_cfg(tmp_path)
    t0 = time.time()
    status.note_job_finished(now=t0)

    first = status.tick_once(now=t0, cfg=cfg, logs_dir=tmp_path / "logs")
    assert first["jobs_15m"] == 1
    assert first["free_vram_gb"] == 1.0

    second = status.tick_once(now=t0 + 16 * 60, cfg=cfg, logs_dir=tmp_path / "logs")
    assert second["jobs_15m"] == 0, "poza 15-minutowym oknem licznik musi spaść do zera"


def test_raise_priority_real_call_does_not_blow_up():
    """Card test 4: the call runs for real — on Windows HIGH must be accepted."""
    assert resources.raise_priority("normal") is False, "nie-'high' to dokumentowane no-op"

    result = resources.raise_priority()
    if sys.platform == "win32":
        assert result is True, "SetPriorityClass musi zwrócić kod niezerowy (BOOL != 0)"
        import ctypes
        from ctypes import wintypes

        # Typed HANDLE again — a bare call truncates to 32 bits and lies.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        kernel32.GetPriorityClass.restype = wintypes.DWORD
        assert kernel32.GetPriorityClass(kernel32.GetCurrentProcess()) == resources.HIGH_PRIORITY_CLASS
    else:
        assert result is False, "poza Windows: no-op z WARNING, bez wyjątku"


def test_heartbeat_thread_respects_knobs(tmp_path, monkeypatch):
    """heartbeat_minutes<=0 and SZ_STATUS_OFF=1 start no thread; otherwise a
    daemon thread pulses into cfg.logging.dir and stop_heartbeat() ends it."""
    monkeypatch.setattr(status, "free_vram_gb", lambda: None)
    cfg = _fast_cfg(tmp_path)

    cfg.speed.heartbeat_minutes = 0
    assert status.start_heartbeat_thread(cfg) is None

    monkeypatch.setenv(status.STATUS_OFF_ENV, "1")
    cfg.speed.heartbeat_minutes = 15
    assert status.start_heartbeat_thread(cfg) is None, "SZ_STATUS_OFF=1 nie startuje wątku"

    monkeypatch.delenv(status.STATUS_OFF_ENV)
    thread = status.start_heartbeat_thread(cfg, interval_minutes=1 / 60)  # 1 s
    assert thread is not None and thread.daemon, "wątek musi być daemonem (nie blokuje exitu)"

    status_path = tmp_path / "logs" / status.STATUS_FILENAME
    deadline = time.time() + 10
    while time.time() < deadline and not status_path.is_file():
        time.sleep(0.05)
    assert status_path.is_file(), "wątek musi sam zapisać status.json"

    status.stop_heartbeat()
    thread.join(timeout=5)
    assert not thread.is_alive(), "stop_heartbeat musi zakończyć pętlę pulsu"
