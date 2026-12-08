"""E4.U3 — static guards for the window lifecycle scripts.

PowerShell can't be unit-tested from pytest, so these assert the structural
invariants of the E4.U3 contract on the script sources: the engine must go
through the Job Object helper, the wrapper must stay console-visible, the
script must not exit right after READY, and the headless stop path stays.
(Source files are ASCII-only by project rule — safe to read as ASCII.)
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def read(rel: str) -> str:
    # UTF-8 z fallbackiem: wiekszosc skryptow to czysty ASCII (regula PS 5.1),
    # ale Stop.ps1 (E3) ma polskie pauzy w docstringach.
    return (REPO / rel).read_text(encoding="utf-8")


def start_process_call(start: str, assign: str) -> str:
    """Pełne źródło jednego wywołania Start-Process: od jego przypisania do
    następnej instrukcji (oba wywołania są zaraz potem dopisywane do
    $startedProcesses). Dzięki temu asercje dotyczą JEDNEGO wywołania."""
    begin = start.index(assign)
    end = start.index("\n$startedProcesses", begin)
    return start[begin:end]


def test_start_ps1_runs_engine_through_job_helper_and_keeps_window() -> None:
    start = read("scripts/Start.ps1")
    # silnik TYLKO przez run_in_job.py (zamkniety Job Object = X zabija silnik)
    assert "run_in_job.py" in start
    assert "--args-file" in start and "--pid-file" in start
    # E4.U5.M1: job-holder to console-app - bez stylu Start-Process wyskakuje
    # mu wlasne okno; celowo Hidden, logi niosa przekierowania.
    holder = start_process_call(start, "$engineJob = Start-Process")
    assert "-WindowStyle Hidden" in holder
    assert "-RedirectStandardOutput" in holder
    # E4.U5.M1: wrapper dzieli konsole launchera - NoNewWindow i ZADNYCH
    # przekierowan/stylu okna w tym samym wywolaniu (PS 5.1 je wyklucza).
    wrapper = start_process_call(start, "$wrapper = Start-Process")
    assert "-NoNewWindow" in wrapper
    assert "-Redirect" not in wrapper
    assert "-WindowStyle" not in wrapper
    # (8) okno zostaje: petla zycia + porzadki w finally
    assert "while ($true)" in start
    assert "Stop-StartedProcesses" in start
    # aserta VRAM nie usuwamy — podpowiedz musi byc w komunikacie bledu
    assert "SZ_SPEED__MIN_FREE_VRAM_GB" in start


def test_launcher_scripts_keep_headless_paths_and_job_lifecycle_documented() -> None:
    start_bat = read("start.bat")
    assert "scripts\\Start.ps1" in start_bat  # cienki wrapper bez logiki
    assert "Job Object" in start_bat  # slowna dokumentacja gwarancji (karta)
    stop_bat = read("stop.bat")
    assert "scripts\\Stop.ps1" in stop_bat  # bezglowe sterowanie zostaje
    stop_ps1 = read("scripts/Stop.ps1")
    assert "*.pid" in stop_ps1 or "'*.pid'" in stop_ps1
    helper = read("scripts/run_in_job.py")
    assert "JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE" in helper
    assert "CREATE_SUSPENDED" in helper and "AssignProcessToJobObject" in helper


def test_start_ps1_passes_both_zac_decoders_when_full_present() -> None:
    """E4.U6.M1: przy gguf/zac.gguf Start podaje OBA --zac (full + keep2).

    Serwer przyjmuje --zac wielokrotnie; bez keep2_plain obok pelnego
    dekodera capabilities mogloby nie wystawic wartosci, na ktorą degradacja
    wrappera spada.
    """
    start = read("scripts/Start.ps1")
    # warunek: pelny dekoder na dysku
    assert re.search(r"if \(Test-Path -LiteralPath \$ZacGguf\)", start)
    assert re.search(r"\$engineArgs\.Add\('--zac'\)\s*;\s*\$engineArgs\.Add\(\$ZacGguf\)", start)
    assert re.search(
        r"\$engineArgs\.Add\('--zac'\)\s*;\s*\$engineArgs\.Add\(\$ZacKeep2Gguf\)", start
    )


def test_config_ps1_pins_optional_zac_gguf_expectations() -> None:
    """E4.U6.M1: config.ps1 niesie rozmiar i sha256 (lfs.oid) zac.gguf."""
    config = read("scripts/config.ps1")
    assert "$ZacGgufSize   = 2199903264" in config
    assert (
        "$ZacGgufSha256 = '9dc8e29cb681dae320bd77329c0f7a39806ad5de6c231ad111adab1a1f6774d8'"
        in config
    )
