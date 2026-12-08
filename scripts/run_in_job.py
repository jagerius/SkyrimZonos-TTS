"""Run one exe inside a kill-on-close Windows Job Object (E4.U3).

Purpose (card E4.U3, lifecycle of the ``start.bat`` window): the Zonos engine
(zonos3-server.exe) must die together with the launcher window — with no PID
file racing, no orphan. A Job Object with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``
gives exactly that kernel guarantee: every process in the job dies the moment
the LAST handle to the job closes, i.e. when this helper process exits for any
reason (clean exit, Ctrl+C, window close / console detach, even taskkill).

Lifecycle contract (documented here once, per the card):
  1. this process creates the job and sets KILL_ON_JOB_CLOSE;
  2. the child is created SUSPENDED, assigned to the job, then resumed
     (assignment on an already-resumed process is the documented flaky path;
     doing it while suspended is race-free);
  3. it writes the child PID to ``--pid-file`` (Stop.ps1 / kill_tree contract)
     and waits in short alertable-free poll steps so Ctrl+C (KeyboardInterrupt)
     lands between them;
  4. on ANY exit the finally-block closes the job handle -> Windows kills the
     child tree members instantly. The engine never outlives its job holder.

Std handles are inherited explicitly (STARTF_USESTDHANDLES): whatever console
(or redirected log file) this helper has, the child gets the same one.

Windows-only. No third-party deps: pure ctypes, PowerShell 5.1 friendly.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from ctypes import wintypes

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

#: Wait-flag: create the primary thread suspended (assign-to-job window).
CREATE_SUSPENDED = 0x00000004

#: Job Object information classes and limits (winbase.h / jobapi2.h).
JobObjectExtendedLimitInformation = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

#: GetExitCodeProcess sentinel for "still running".
STILL_ACTIVE = 259

#: STARTUPINFOW.dwFlags: hand our own std handles to the child.
STARTF_USESTDHANDLES = 0x00000100

#: SetPriorityClass value for HIGH_PRIORITY_CLASS (E4.T3 parity: engine High).
HIGH_PRIORITY_CLASS = 0x00000080

#: Exit code reported when the helper was interrupted (Ctrl+C semantics).
EXIT_INTERRUPTED = 130

STD_INPUT_HANDLE = -10
STD_OUTPUT_HANDLE = -11
STD_ERROR_HANDLE = -12

WAIT_TIMEOUT = 0x00000102


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD),
        ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD),
        ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD),
        ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.POINTER(ctypes.c_byte)),
        ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE),
    ]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


# Exact signatures: default restype int would truncate 64-bit handles
# (ERROR_INVALID_HANDLE pitfall proven in E3.T3.M1 for the same kernel32).
kernel32.CreateJobObjectW.restype = wintypes.HANDLE
kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
kernel32.SetInformationJobObject.restype = wintypes.BOOL
kernel32.SetInformationJobObject.argtypes = [
    wintypes.HANDLE,
    ctypes.c_int,
    ctypes.c_void_p,
    wintypes.DWORD,
]
kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
kernel32.ResumeThread.restype = wintypes.DWORD
kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
kernel32.CreateProcessW.restype = wintypes.BOOL
kernel32.CreateProcessW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.LPWSTR,
    ctypes.c_void_p,
    ctypes.c_void_p,
    wintypes.BOOL,
    wintypes.DWORD,
    ctypes.c_void_p,
    wintypes.LPCWSTR,
    ctypes.POINTER(STARTUPINFOW),
    ctypes.POINTER(PROCESS_INFORMATION),
]
kernel32.GetExitCodeProcess.restype = wintypes.BOOL
kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
kernel32.WaitForSingleObject.restype = wintypes.DWORD
kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.SetPriorityClass.restype = wintypes.BOOL
kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.GetStdHandle.restype = wintypes.HANDLE
kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
kernel32.TerminateProcess.restype = wintypes.BOOL
kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]


def _win_error(api: str) -> OSError:
    return OSError(ctypes.get_last_error(), f"{api} failed")


def create_kill_on_close_job() -> int:
    """Create an anonymous Job Object armed with KILL_ON_JOB_CLOSE.

    Returns the job handle (close it — or exit the process — and Windows
    kills every member instantly). Raises OSError on API failure.
    """
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise _win_error("CreateJobObjectW")
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = kernel32.SetInformationJobObject(
        job,
        JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        kernel32.CloseHandle(job)
        raise _win_error("SetInformationJobObject")
    return int(job)


def spawn_in_job(
    job: int, exe: str, args: list[str], high_priority: bool = False
) -> tuple[int, int]:
    """Create ``exe args`` suspended inside ``job``, then resume it.

    The child inherits this process's std handles (console or redirected
    files). Returns ``(process_handle, pid)``; caller owns both the process
    handle and — via process exit — the job kill guarantee.
    """
    cmdline = subprocess.list2cmdline([exe] + list(args))
    si = STARTUPINFOW()
    si.cb = ctypes.sizeof(STARTUPINFOW)
    si.dwFlags = STARTF_USESTDHANDLES
    si.hStdInput = kernel32.GetStdHandle(STD_INPUT_HANDLE)
    si.hStdOutput = kernel32.GetStdHandle(STD_OUTPUT_HANDLE)
    si.hStdError = kernel32.GetStdHandle(STD_ERROR_HANDLE)
    pi = PROCESS_INFORMATION()
    ok = kernel32.CreateProcessW(
        exe,
        ctypes.create_unicode_buffer(cmdline),
        None,
        None,
        True,  # bInheritHandles: required for the inherited std handles
        CREATE_SUSPENDED,
        None,
        None,
        ctypes.byref(si),
        ctypes.byref(pi),
    )
    if not ok:
        raise _win_error(f"CreateProcessW({exe})")
    try:
        if not kernel32.AssignProcessToJobObject(job, pi.hProcess):
            # No job => no kill guarantee: never release an unassigned child.
            kernel32.TerminateProcess(pi.hProcess, 1)
            raise _win_error("AssignProcessToJobObject")
        if high_priority and not kernel32.SetPriorityClass(
            pi.hProcess, HIGH_PRIORITY_CLASS
        ):
            # Priority is cosmetic; never fail the spawn over it.
            pass
    except OSError:
        kernel32.ResumeThread(pi.hThread)  # never leave the child frozen
        kernel32.CloseHandle(pi.hThread)
        raise
    kernel32.ResumeThread(pi.hThread)
    kernel32.CloseHandle(pi.hThread)
    return int(pi.hProcess), int(pi.dwProcessId)


def wait_for_exit(process_handle: int, poll_ms: int = 250) -> int | None:
    """Poll the child until it exits; returns its exit code (None: still live).

    Short WaitForSingleObject slices keep the loop responsive: Ctrl+C in the
    holder reaches Python between slices as KeyboardInterrupt.
    """
    code = wintypes.DWORD(STILL_ACTIVE)
    while True:
        result = kernel32.WaitForSingleObject(process_handle, poll_ms)
        if result == WAIT_TIMEOUT:
            continue
        if not kernel32.GetExitCodeProcess(process_handle, ctypes.byref(code)):
            raise _win_error("GetExitCodeProcess")
        return int(code.value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="run an exe inside a kill-on-close Job Object (E4.U3)"
    )
    parser.add_argument("--exe", required=True, help="absolute path of the child exe")
    parser.add_argument(
        "--args-file",
        required=True,
        help="JSON file holding the child argv list (strings); avoids PS quoting",
    )
    parser.add_argument(
        "--pid-file", default=None, help="write the child PID here (ASCII)"
    )
    parser.add_argument(
        "--high-priority", action="store_true", help="HIGH_PRIORITY_CLASS for the child"
    )
    ns = parser.parse_args(argv)

    with open(ns.args_file, encoding="utf-8") as fh:
        args = json.loads(fh.read())
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        print(
            f"run-in-job: args-file must be a JSON string list: {ns.args_file}",
            file=sys.stderr,
        )
        return 2

    job = create_kill_on_close_job()
    proc = None
    try:
        proc, pid = spawn_in_job(job, ns.exe, args, high_priority=ns.high_priority)
        if ns.pid_file:
            with open(ns.pid_file, "w", encoding="ascii", newline="\n") as fh:
                fh.write(f"{pid}\n")
        print(
            f"run-in-job: child PID {pid} in kill-on-close job; closing this window kills it",
            flush=True,
        )
        code = wait_for_exit(proc)
        return int(code) if code is not None else EXIT_INTERRUPTED
    except KeyboardInterrupt:
        print(
            "run-in-job: Ctrl+C — zamykam uchwyt jobu, Windows zabija dziecko",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_INTERRUPTED
    finally:
        if proc is not None:
            kernel32.CloseHandle(proc)
        # The ONE guarantee: last job handle closed => every member is killed.
        kernel32.CloseHandle(job)


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("run-in-job.py is Windows-only (Job Objects)")
    sys.exit(main())
