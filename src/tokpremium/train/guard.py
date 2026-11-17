"""Machine-safety checks for long training runs on a laptop.

Everything here is read-only or reversible: nothing changes power plans, fan
curves, clocks or other system settings. Keep-awake is a per-process request
that Windows drops when the process exits. On other platforms every probe
returns None ("unknown") and callers treat unknown as "don't block".
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

GiB = 2**30
IS_WINDOWS = sys.platform == "win32"


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _PowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def available_ram_gib() -> float | None:
    """Physical memory available to new allocations without paging."""
    if not IS_WINDOWS:
        return None
    st = _MemoryStatus()
    st.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return st.ullAvailPhys / GiB


def on_ac_power() -> bool | None:
    """True when plugged in, False on battery, None if Windows can't tell."""
    if not IS_WINDOWS:
        return None
    st = _PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
        return None
    return {0: False, 1: True}.get(st.ACLineStatus)


def free_disk_gib(path: str | Path) -> float:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / GiB


def gpu_temp_c() -> int | None:
    """NVIDIA GPU core temperature, via nvidia-smi (ships with the driver)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


# SetThreadExecutionState flags
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def keep_awake(on: bool) -> None:
    """Ask Windows not to sleep while this process runs (screen may still turn off).

    Undone by keep_awake(False) or automatically when the process exits.
    """
    if IS_WINDOWS:
        flags = _ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


@contextmanager
def awake():
    keep_awake(True)
    try:
        yield
    finally:
        keep_awake(False)


_PROCESS_SUSPEND_RESUME = 0x0800
_TH32CS_SNAPPROCESS = 0x2


class _ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_ulong),
        ("cntUsage", ctypes.c_ulong),
        ("th32ProcessID", ctypes.c_ulong),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", ctypes.c_ulong),
        ("cntThreads", ctypes.c_ulong),
        ("th32ParentProcessID", ctypes.c_ulong),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", ctypes.c_ulong),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


def process_tree(pid: int) -> list[int]:
    """pid and all its descendants.

    Needed because a venv's python.exe on Windows is a launcher that runs the
    real interpreter as a child: acting on the launcher alone would leave the
    training process running.
    """
    if not IS_WINDOWS:
        return [pid]
    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    snap = k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    parent_of: dict[int, int] = {}
    try:
        e = _ProcessEntry()
        e.dwSize = ctypes.sizeof(_ProcessEntry)
        ok = k32.Process32FirstW(ctypes.c_void_p(snap), ctypes.byref(e))
        while ok:
            parent_of[e.th32ProcessID] = e.th32ParentProcessID
            ok = k32.Process32NextW(ctypes.c_void_p(snap), ctypes.byref(e))
    finally:
        k32.CloseHandle(ctypes.c_void_p(snap))
    tree, frontier = [pid], [pid]
    while frontier:
        kids = [c for c, p in parent_of.items() if p in frontier and c not in tree and c != p]
        tree += kids
        frontier = kids
    return tree


def _suspend_resume(pid: int, fn: str) -> bool:
    if not IS_WINDOWS:
        return False
    ok = True
    for p in process_tree(pid):
        h = ctypes.windll.kernel32.OpenProcess(_PROCESS_SUSPEND_RESUME, False, p)
        if not h:
            ok = False
            continue
        try:
            ok &= getattr(ctypes.windll.ntdll, fn)(h) == 0
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    return ok


def suspend(pid: int) -> bool:
    """Freeze a process tree in place (no work, no lost progress) until resume()."""
    return _suspend_resume(pid, "NtSuspendProcess")


def resume(pid: int) -> bool:
    return _suspend_resume(pid, "NtResumeProcess")


def kill_tree(pid: int) -> None:
    """Kill a process and its descendants, so no orphan keeps holding the GPU."""
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
    else:
        import os
        import signal

        os.kill(pid, signal.SIGKILL)
