"""E3.T2.M1: free-VRAM gate (``resources.free_vram_gb`` / ``assert_free_vram``).

``subprocess.run`` is monkeypatched (no test box needs nvidia-smi) and the
autouse fixture clears the conftest-wide ``SZ_SKIP_VRAM=1`` so the gate is
actually exercised — the same locally-overridden-skip convention the
warm-up tests use (E3.T1.M1).
"""
from __future__ import annotations

import logging
import subprocess

import pytest

from skyrimzonos import resources
from skyrimzonos.config import Config


@pytest.fixture(autouse=True)
def _gate_active(monkeypatch):
    """conftest sets SZ_SKIP_VRAM=1 globally; every test here wants the real gate."""
    monkeypatch.delenv(resources.SKIP_VRAM_ENV, raising=False)


def _fake_run(stdout: str):
    """Stand-in ``subprocess.run`` replaying a fixed nvidia-smi stdout."""

    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=stdout, stderr="")

    return run


def _boom(cmd, **kwargs):
    raise FileNotFoundError("nvidia-smi")


# --- free_vram_gb -----------------------------------------------------------


def test_free_vram_gb_returns_max_over_multiple_gpus(monkeypatch):
    # ZONOS-VRAM-1: lines come one per GPU; the best (idle) card decides.
    monkeypatch.setattr(resources.subprocess, "run", _fake_run("1024\n8192\n512\n"))
    assert resources.free_vram_gb() == pytest.approx(8.0)  # 8192 MiB / 1024


def test_free_vram_gb_single_gpu_regression(monkeypatch):
    monkeypatch.setattr(resources.subprocess, "run", _fake_run("11010\n"))
    assert resources.free_vram_gb() == pytest.approx(11010 / 1024)


def test_free_vram_gb_skips_unparsable_lines_but_keeps_numbers(monkeypatch):
    # "N/A" appears for MIG/vGPU quirks; a parsable card must still count.
    monkeypatch.setattr(resources.subprocess, "run", _fake_run("N/A\n4096\n"))
    assert resources.free_vram_gb() == pytest.approx(4.0)


def test_free_vram_gb_none_when_binary_missing(monkeypatch):
    monkeypatch.setattr(resources.subprocess, "run", _boom)
    assert resources.free_vram_gb() is None


def test_free_vram_gb_none_on_unparsable_output(monkeypatch):
    monkeypatch.setattr(resources.subprocess, "run", _fake_run("N/A\n"))
    assert resources.free_vram_gb() is None


def test_free_vram_gb_none_on_empty_output(monkeypatch):
    monkeypatch.setattr(resources.subprocess, "run", _fake_run(""))
    assert resources.free_vram_gb() is None


def test_free_vram_gb_none_on_nonzero_exit(monkeypatch):
    def fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(resources.subprocess, "run", fail)
    assert resources.free_vram_gb() is None


# --- assert_free_vram -------------------------------------------------------


def test_below_threshold_exits_1_with_actionable_message(monkeypatch, caplog):
    monkeypatch.setattr(resources.subprocess, "run", _fake_run("2048\n"))  # 2 GiB
    cfg = Config()
    assert cfg.speed.min_free_vram_gb == 4.0  # default threshold from the card
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.resources"), pytest.raises(SystemExit) as excinfo:
        resources.assert_free_vram(cfg)
    assert excinfo.value.code == 1
    assert "Brak 4.0 GB wolnego VRAM (jest 2.0" in caplog.text
    # ZONOS-VRAM-1: the refusal must name every knob the user can pull.
    assert "speed.min_free_vram_gb" in caplog.text
    assert "speed.min_free_vram_gb: 0" in caplog.text  # 0 disables the gate
    assert "SZ_SPEED__MIN_FREE_VRAM_GB" in caplog.text  # one-shot env override


def test_above_threshold_start_passes(monkeypatch):
    monkeypatch.setattr(resources.subprocess, "run", _fake_run("8192\n"))  # 8 GiB
    assert resources.assert_free_vram(Config()) is None  # returns, no SystemExit


def test_second_gpu_above_threshold_opens_the_gate(monkeypatch):
    # ZONOS-VRAM-1: GPU 0 busy (1 GiB) but an idle 8 GiB card must open the gate.
    monkeypatch.setattr(resources.subprocess, "run", _fake_run("1024\n8192\n512\n"))
    assert resources.assert_free_vram(Config()) is None  # no SystemExit


def test_missing_nvidia_smi_warns_and_starts(monkeypatch, caplog):
    monkeypatch.setattr(resources.subprocess, "run", _boom)
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.resources"):
        resources.assert_free_vram(Config())  # must NOT raise (CI without GPU)
    assert any(record.levelno >= logging.WARNING for record in caplog.records)


def test_skip_vram_env_bypasses_gate_without_measuring(monkeypatch):
    def must_not_run(cmd, **kwargs):  # SZ_SKIP_VRAM=1 means no probe at all
        raise AssertionError("nvidia-smi nie wolno wywolac przy SZ_SKIP_VRAM=1")

    monkeypatch.setenv(resources.SKIP_VRAM_ENV, "1")
    monkeypatch.setattr(resources.subprocess, "run", must_not_run)
    resources.assert_free_vram(Config())  # below-threshold box starts on demand


def test_zero_threshold_disables_gate(monkeypatch, caplog):
    monkeypatch.setattr(resources.subprocess, "run", _fake_run("1\n"))  # ~0 GiB
    cfg = Config()
    cfg.speed.min_free_vram_gb = 0.0
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.resources"):
        resources.assert_free_vram(cfg)  # "min and ..." — falsy means off
    # The gate is off: no refusal, no warning — nothing at WARNING or above.
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
