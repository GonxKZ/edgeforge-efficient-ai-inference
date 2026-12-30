"""Resident memory of this process, read from /proc without special permissions.

The kernel adds up what each processor has counted only from time to time, so two readings of the same
memory can differ in a megabyte or two.
"""

from pathlib import Path


def _status(field: str) -> int:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1]) * 1024
    raise KeyError(field)


def resident() -> int:
    return _status("VmRSS")


def peak() -> int:
    return _status("VmHWM")


def forget_peak() -> None:
    """Writing 5 resets the high-water mark of the process."""
    Path("/proc/self/clear_refs").write_text("5", encoding="utf-8")
