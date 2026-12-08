"""E4.U3 — tests for scripts/run_in_job.py (Job Object child wrapper).

The window lifecycle of start.bat rests on one kernel guarantee: a process in
a Job Object with KILL_ON_JOB_CLOSE dies when the LAST job handle closes.
These tests exercise exactly that contract against the live Windows kernel
(Windows-only; skipped elsewhere). Logic lives in scripts/run_in_job.py —
imported by file path because scripts/ is not an installed package.
"""

from __future__ import annotations

import json
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="Windows Job Objects only"
)

RUN_IN_JOB_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_in_job.py"
_spec = spec_from_file_location("run_in_job_under_test", RUN_IN_JOB_PATH)
assert _spec is not None and _spec.loader is not None  # the file ships with the repo
run_in_job = module_from_spec(_spec)
_spec.loader.exec_module(run_in_job)

STILL_ACTIVE = run_in_job.STILL_ACTIVE


@pytest.fixture
def child_exit_py(tmp_path) -> Path:
    """Tiny child: announces itself on stdout, then exits with code 3."""
    script = tmp_path / "child_exit.py"
    script.write_text(
        "print('child-alive')\nimport sys\nsys.exit(3)\n", encoding="ascii"
    )
    return script


@pytest.fixture
def child_sleep_py(tmp_path) -> Path:
    """Long-lived child a test must NOT have to wait for (killed by job close)."""
    script = tmp_path / "child_sleep.py"
    script.write_text("import time\ntime.sleep(600)\n", encoding="ascii")
    return script


def write_args_file(tmp_path, args: list[str]) -> Path:
    path = tmp_path / "child-args.json"
    path.write_text(json.dumps(args), encoding="utf-8")
    return path


# ---- 1: the CLI path Start.ps1 uses: args-file, pid-file, exit code ----------


def test_main_spawns_child_writes_pid_and_propagates_exit_code(
    tmp_path, child_exit_py, capfd
) -> None:
    """Regression of the Start.ps1 contract: engine.pid = child's real PID and
    the holder's exit code mirrors the child (so the window loop notices).

    ``--exe`` and the args-file stay separate (Start.ps1 passes the exe path
    only once; the JSON file carries argv[1:]).
    """
    pid_file = tmp_path / "engine.pid"
    args_file = write_args_file(tmp_path, [str(child_exit_py)])

    code = run_in_job.main(
        [
            "--exe",
            sys.executable,
            "--args-file",
            str(args_file),
            "--pid-file",
            str(pid_file),
        ]
    )

    assert code == 3
    assert pid_file.read_text(encoding="ascii").strip().isdigit()
    out = capfd.readouterr().out
    assert "child-alive" in out  # std handles really are inherited
    assert "kill-on-close job" in out


# ---- 2: the kernel guarantee: closing the job handle kills the member --------


def test_closing_job_handle_kills_the_child(child_sleep_py) -> None:
    """KILL_ON_JOB_CLOSE proof (the 'window X = engine dies' mechanism).

    If this ever regressed, an orphaned zonos3-server would outlive the
    window again — the exact complaint behind card E4.U3.
    """
    job = run_in_job.create_kill_on_close_job()
    proc, pid = run_in_job.spawn_in_job(job, sys.executable, [str(child_sleep_py)])
    assert pid > 0
    code = subprocess_ctypes_code(proc)
    assert code == STILL_ACTIVE

    run_in_job.kernel32.CloseHandle(job)  # last handle gone => Windows kills

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if subprocess_ctypes_code(proc) != STILL_ACTIVE:
            run_in_job.kernel32.CloseHandle(proc)
            return  # killed by the kernel, as designed
        time.sleep(0.2)
    run_in_job.kernel32.TerminateProcess(proc, 1)
    run_in_job.kernel32.CloseHandle(proc)
    pytest.fail("child survived job-handle close — KILL_ON_JOB_CLOSE is not armed")


def subprocess_ctypes_code(process_handle: int) -> int:
    import ctypes

    code = ctypes.c_uint32(run_in_job.STILL_ACTIVE)
    assert run_in_job.kernel32.GetExitCodeProcess(process_handle, ctypes.byref(code))
    return int(code.value)
