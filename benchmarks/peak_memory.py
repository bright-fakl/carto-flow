"""
Peak memory of one call, counted as the resident memory of the process.

The resident memory holds every allocation, whoever makes it: Python objects, numpy, numba and GEOS. The kernel keeps
its high-water mark for each process (``VmHWM``), so the measurement adds no code to the call and samples nothing.
It needs Linux; elsewhere `measure` raises `Unavailable`.

A measurement is meant for a process of its own, started for one benchmark case (see ``run.py``): memory that an
earlier call freed can stay resident and be used again without raising the high-water mark.
"""

import ctypes
import gc
from collections.abc import Callable
from pathlib import Path
from typing import Any

_STATUS = Path("/proc/self/status")
_CLEAR_REFS = Path("/proc/self/clear_refs")
_MB = 1024 * 1024

# glibc then returns large freed blocks to the system instead of keeping them for reuse (set before the process starts).
MALLOC_ENV = {"MALLOC_MMAP_THRESHOLD_": "131072", "MALLOC_TRIM_THRESHOLD_": "131072"}


class Unavailable(RuntimeError):
    """The system does not give the peak resident memory of a process."""


def _status_bytes(field: str) -> int:
    for line in _STATUS.read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) * 1024
    raise Unavailable(field)


def _release_free_memory() -> None:
    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim(0)


def measure(call: Callable[[], Any]) -> tuple[Any, dict[str, float]]:
    """Run *call* and return its result and its peak memory.

    ``peak_mb`` is the largest resident memory during the call minus the resident memory before it, and
    ``process_peak_mb`` is the largest resident memory of the whole process during the call, both in MiB.
    """
    _release_free_memory()
    try:
        _CLEAR_REFS.write_text("5")  # sets the high-water mark back to the current resident memory
        before = _status_bytes("VmRSS")
    except OSError as error:
        raise Unavailable(str(error)) from error
    result = call()
    peak = _status_bytes("VmHWM")
    return result, {"peak_mb": round(max(peak - before, 0) / _MB, 1), "process_peak_mb": round(peak / _MB, 1)}
