"""What the machine was doing during a build, and what rustc left behind.

The sampler runs in a thread next to the build and reads the kernel's own
counters, so a slow crate can be told apart as CPU-bound, waiting on I/O or
short of memory. The session summary says whether rustc's incremental
sessions hold object files written before the build started (reused) or
during it (rebuilt). Standard library only; the parsers take text so they are
tested without /proc.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import mmap
import os
import signal
import stat
import sys
import tempfile
import threading
import time
from pathlib import Path

INTERVAL = 0.5

CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")
MEMORY_FIELDS = ("MemTotal", "MemAvailable", "Cached", "Dirty", "Writeback", "SwapTotal", "SwapFree")
# Pressure files and the lines of each whose total is kept.
PRESSURE_FILES = {"cpu": ("some",), "io": ("some", "full"), "memory": ("some", "full")}
COLUMNS = (
    "t",
    *(f"cpu_{name}" for name in CPU_FIELDS),
    *(f"mem_{name}" for name in MEMORY_FIELDS),
    *(f"psi_{name}_{kind}" for name, kinds in PRESSURE_FILES.items() for kind in kinds),
)
# Kernel-wide paging counters: pages read from and written to disk (pgpgin and
# pgpgout are in kB), and page faults that did (major) and did not need I/O.
VMSTAT_FIELDS = ("pgpgin", "pgpgout", "pgmajfault", "pgfault")
# The /proc/diskstats fields kept, as (name, index after the device name).
DISK_FIELDS = (
    ("reads", 0),
    ("sectors_read", 2),
    ("ms_reading", 3),
    ("writes", 4),
    ("sectors_written", 6),
    ("ms_writing", 7),
    ("ms_io", 9),
)
COLUMNS = (
    *COLUMNS,
    *(f"vm_{name}" for name in VMSTAT_FIELDS),
    *(f"disk_{name}" for name, _ in DISK_FIELDS),
)

# Processes worth following: the build, its compilers and linkers, and what
# moves the cache. comm is the kernel's name, cut to 15 characters.
PROCESS_COMMS = frozenset(
    {"rustc", "cargo", "mbx", "cc", "gcc", "collect2", "ld", "ld.lld", "lld", "mold", "tar", "zstd", "git", "node"}
)
PROCESS_PREFIXES = ("build-script", "build_script")
PROCESS_COLUMNS = (
    "t",
    "pid",
    "ppid",
    "comm",
    "state",
    "majflt",
    "cpu_jiffies",
    "read_bytes",
    "write_bytes",
    "rchar",
    "wchar",
)
CMDLINE_LIMIT = 300

# Directories a session is never under, and the most the walk visits.
SKIPPED_DIRECTORIES = frozenset({"deps", "build", ".fingerprint", "registry", "cas"})
WALK_LIMIT = 50_000
SESSION_FILES = ("dep-graph.bin", "query-cache.bin", "work-products.bin")


def parse_cpu(text: str) -> list[int] | None:
    """The aggregate `cpu` line of /proc/stat, in CPU_FIELDS order."""
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] == "cpu":
            try:
                values = [int(part) for part in parts[1:]]
            except ValueError:
                return None
            # Old kernels have fewer columns; the missing ones are zero.
            return (values + [0] * len(CPU_FIELDS))[: len(CPU_FIELDS)]
    return None


def parse_meminfo(text: str) -> dict[str, int]:
    """MEMORY_FIELDS that /proc/meminfo lists, in kB."""
    found: dict[str, int] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if name in MEMORY_FIELDS:
            try:
                found[name] = int(rest.split()[0])
            except (IndexError, ValueError):
                continue
    return found


def parse_pressure(text: str) -> dict[str, int]:
    """The `total=` microseconds of each line of a /proc/pressure file."""
    found: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        for part in parts[1:]:
            if part.startswith("total="):
                try:
                    found[parts[0]] = int(part[len("total=") :])
                except ValueError:
                    pass
    return found


def parse_vmstat(text: str) -> dict[str, int]:
    """VMSTAT_FIELDS that /proc/vmstat lists."""
    found: dict[str, int] = {}
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        if name in VMSTAT_FIELDS:
            try:
                found[name] = int(value)
            except ValueError:
                continue
    return found


def parse_diskstats(text: str, disks: set[str] | frozenset[str]) -> list[int] | None:
    """DISK_FIELDS summed over the devices named in `disks`, or None when
    none of them is listed. Partitions and virtual devices are the caller's
    to leave out of `disks`, so a disk is not counted with its partitions."""
    totals = [0] * len(DISK_FIELDS)
    seen = False
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3 + max(index for _, index in DISK_FIELDS) or parts[2] not in disks:
            continue
        try:
            values = [int(parts[3 + index]) for _, index in DISK_FIELDS]
        except ValueError:
            continue
        totals = [total + value for total, value in zip(totals, values)]
        seen = True
    return totals if seen else None


def whole_disks(text: str) -> frozenset[str]:
    """The devices of /proc/diskstats that are whole disks: loop, ram and
    device-mapper devices are skipped, and a partition has no /sys/block
    entry of its own."""
    names: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        name = parts[2]
        if name.startswith(("loop", "ram", "dm-")):
            continue
        if Path("/sys/block", name).is_dir():
            names.add(name)
    return frozenset(names)


def parse_stat(text: str) -> dict[str, object] | None:
    """The fields of /proc/<pid>/stat that the probe keeps.

    comm may hold spaces and parentheses, so it is what lies between the
    first `(` and the last `)`; the numbered fields of proc(5) follow it, and
    field N is rest[N - 3].
    """
    start, end = text.find("("), text.rfind(")")
    if start < 0 or end < start:
        return None
    rest = text[end + 1 :].split()
    try:
        return {
            "comm": text[start + 1 : end],
            "state": rest[0],
            "ppid": int(rest[1]),
            "majflt": int(rest[9]),
            "cpu_jiffies": int(rest[11]) + int(rest[12]),
        }
    except (IndexError, ValueError):
        return None


def parse_io(text: str) -> dict[str, int]:
    """read_bytes, write_bytes, rchar and wchar of /proc/<pid>/io."""
    found: dict[str, int] = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if name in ("read_bytes", "write_bytes", "rchar", "wchar"):
            try:
                found[name] = int(value)
            except ValueError:
                continue
    return found


def wanted_comm(comm: str) -> bool:
    return comm in PROCESS_COMMS or comm.startswith(PROCESS_PREFIXES)


def crate_name(arguments: list[str]) -> str | None:
    """The value after --crate-name (or --crate-name=...) in rustc's arguments."""
    for index, argument in enumerate(arguments):
        if argument == "--crate-name" and index + 1 < len(arguments):
            return arguments[index + 1]
        if argument.startswith("--crate-name="):
            return argument[len("--crate-name=") :]
    return None


def read_command(pid: str, comm: str) -> dict[str, object]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        raw = b""
    arguments = raw.decode("utf-8", errors="replace").split("\0")
    return {
        "comm": comm,
        "cmdline": " ".join(arguments).strip()[:CMDLINE_LIMIT],
        "crate": crate_name(arguments) if comm == "rustc" else None,
    }


def scan_processes(elapsed: float, commands: dict[str, dict[str, object]]) -> list[list[object]]:
    """One row of PROCESS_COLUMNS for each followed process.

    Only /proc/<pid>/stat is read for every pid; io and cmdline are read for
    the matching ones, and cmdline only the first time a pid is seen. A
    process that exits mid-read is skipped.
    """
    rows: list[list[object]] = []
    try:
        names = [name for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return rows
    for pid in names:
        try:
            fields = parse_stat(Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace"))
            if fields is None or not wanted_comm(str(fields["comm"])):
                continue
            io = parse_io(read_text(f"/proc/{pid}/io") or "")
            if pid not in commands:
                commands[pid] = read_command(pid, str(fields["comm"]))
        except (OSError, ValueError):
            continue
        rows.append(
            [
                round(elapsed, 3),
                int(pid),
                fields["ppid"],
                fields["comm"],
                fields["state"],
                fields["majflt"],
                fields["cpu_jiffies"],
                io.get("read_bytes"),
                io.get("write_bytes"),
                io.get("rchar"),
                io.get("wchar"),
            ]
        )
    return rows


def read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def cpu_model(text: str | None) -> str | None:
    """The first `model name` of /proc/cpuinfo."""
    for line in (text or "").splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "model name":
            return value.strip()
    return None


def sample_row(elapsed: float, disks: frozenset[str] = frozenset()) -> list[float | int | None]:
    """One row of COLUMNS; a file that cannot be read leaves nulls."""
    cpu = parse_cpu(read_text("/proc/stat") or "") or [None] * len(CPU_FIELDS)
    meminfo = parse_meminfo(read_text("/proc/meminfo") or "")
    row: list[float | int | None] = [round(elapsed, 3), *cpu]
    row.extend(meminfo.get(name) for name in MEMORY_FIELDS)
    for name, kinds in PRESSURE_FILES.items():
        pressure = parse_pressure(read_text(f"/proc/pressure/{name}") or "")
        row.extend(pressure.get(kind) for kind in kinds)
    vmstat = parse_vmstat(read_text("/proc/vmstat") or "")
    row.extend(vmstat.get(name) for name in VMSTAT_FIELDS)
    row.extend(parse_diskstats(read_text("/proc/diskstats") or "", disks) or [None] * len(DISK_FIELDS))
    return row


class Sampler:
    """Samples the machine about every INTERVAL seconds until stop()."""

    def __init__(self, interval: float = INTERVAL) -> None:
        self.interval = interval
        self.rows: list[list[float | int | None]] = []
        self.process_rows: list[list[object]] = []
        self.commands: dict[str, dict[str, object]] = {}
        # Whole disks are looked up once; /sys does not change during a build.
        self.disks = whole_disks(read_text("/proc/diskstats") or "")
        self.started = time.monotonic()
        self.finished = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def start(self) -> "Sampler":
        self.started = time.monotonic()
        self.thread.start()
        return self

    def sample(self) -> None:
        elapsed = time.monotonic() - self.started
        try:
            self.rows.append(sample_row(elapsed, self.disks))
        except Exception:  # noqa: BLE001 - a probe must never fail a build
            pass
        try:
            self.process_rows.extend(scan_processes(elapsed, self.commands))
        except Exception:  # noqa: BLE001
            pass

    def loop(self) -> None:
        while True:
            self.sample()
            if self.finished.wait(self.interval):
                break

    def stop(self) -> dict[str, object]:
        self.finished.set()
        self.thread.join()
        # One last sample so the final interval is covered.
        self.sample()
        try:
            ticks: int | None = os.sysconf("SC_CLK_TCK")
        except (ValueError, OSError, AttributeError):
            ticks = None
        return {
            "interval": self.interval,
            "cpu_model": cpu_model(read_text("/proc/cpuinfo")),
            "clock_ticks": ticks,
            "columns": list(COLUMNS),
            "samples": self.rows,
            "disks": sorted(self.disks),
            "processes": {
                "columns": list(PROCESS_COLUMNS),
                "rows": self.process_rows,
                "commands": self.commands,
            },
        }


def file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def file_mtime_ms(path: Path, end_ns: int) -> int | None:
    try:
        return (path.stat().st_mtime_ns - end_ns) // 1_000_000
    except OSError:
        return None


def summarize_session(
    directory: Path, root: Path, label: str, start_ns: int, end_ns: int
) -> dict[str, object]:
    """One rustc session directory: state file sizes and its object files.

    Times are offsets in whole milliseconds from the build's end, so a
    negative mtime was written before the build ended, and one below
    build_start_ms before it started.
    """
    objects = 0
    object_bytes = 0
    mtimes: list[int] = []
    try:
        entries = list(os.scandir(directory))
    except OSError:
        entries = []
    for entry in entries:
        if not entry.name.endswith(".o"):
            continue
        try:
            info = entry.stat(follow_symlinks=False)
        except OSError:
            continue
        objects += 1
        object_bytes += info.st_size
        mtimes.append((info.st_mtime_ns - end_ns) // 1_000_000)
    return {
        "root": label,
        "path": str(directory.relative_to(root)),
        "crate": directory.parent.name,
        **{name.removesuffix(".bin").replace("-", "_") + "_bytes": file_size(directory / name) for name in SESSION_FILES},
        # rustc writes the dependency graph last, so this is when it finished.
        "dep_graph_mtime_ms": file_mtime_ms(directory / "dep-graph.bin", end_ns),
        "objects": objects,
        "object_bytes": object_bytes,
        "build_start_ms": (start_ns - end_ns) // 1_000_000,
        "object_mtimes_ms": sorted(mtimes),
    }


def find_sessions(
    roots: dict[str, Path], start_ns: int, end_ns: int, limit: int = WALK_LIMIT
) -> dict[str, object]:
    """Summaries of every session directory under the labelled roots.

    Symlinks are not followed, the directories in SKIPPED_DIRECTORIES are
    not entered, and the walk stops after `limit` directories (truncated).
    """
    sessions: list[dict[str, object]] = []
    visited = 0
    truncated = False
    for label, root in roots.items():
        if not root.is_dir():
            continue
        for current, directories, files in os.walk(root, followlinks=False):
            visited += 1
            if visited > limit:
                truncated = True
                break
            directories[:] = [name for name in directories if name not in SKIPPED_DIRECTORIES]
            if "dep-graph.bin" in files:
                sessions.append(summarize_session(Path(current), root, label, start_ns, end_ns))
        if truncated:
            break
    return {"truncated": truncated, "directories_visited": min(visited, limit), "sessions": sessions}


# ---------------------------------------------------------------------------
# Page-cache census: which files are in memory before and after a build.

CENSUS_FILE_LIMIT = 200_000
_PROT_NONE = 0
_MAP_SHARED = 1


def _libc():
    """libc with mmap, munmap and mincore typed, or None where unavailable."""
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        return libc
    except (OSError, AttributeError):
        return None


def resident_bytes(libc, path: str, size: int) -> int | None:
    """How many bytes of the file are in the page cache, or None.

    The file is mapped PROT_NONE and only asked about with mincore, so its
    contents are never read and the census does not warm what it measures.
    """
    if size == 0 and libc is not None:
        return 0
    pages = resident_pages(libc, path, size)
    if pages is None:
        return None
    return min(size, sum(byte & 1 for byte in pages) * mmap.PAGESIZE)


def resident_pages(libc, path: str, size: int) -> bytes | None:
    """mincore's vector for the file, one byte per page whose low bit says
    the page is in the page cache, or None. Read as resident_bytes reads it."""
    if libc is None:
        return None
    if size == 0:
        return b""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return None
    try:
        address = libc.mmap(None, size, _PROT_NONE, _MAP_SHARED, fd, 0)
        if address is None or address == ctypes.c_void_p(-1).value:
            return None
        try:
            page = mmap.PAGESIZE
            pages = (size + page - 1) // page
            vector = ctypes.create_string_buffer(pages)
            if libc.mincore(address, size, vector) != 0:
                return None
            return vector.raw[:pages]
        finally:
            libc.munmap(address, size)
    finally:
        os.close(fd)


def cache_census(groups: dict[str, list[Path]], top: int = 25) -> dict[str, object]:
    """Bytes of each labelled group of roots that are in the page cache now.

    Regular files only, symlinks not followed, each inode counted once (the
    first group to reach it keeps it), at most CENSUS_FILE_LIMIT files in all.
    A root may be a directory or a single file. `files` is the table
    census_delta compares, keyed by (device, inode) with the path relative to
    the root's parent; it is not meant for the record. `top` is accepted for
    symmetry with census_delta and unused: the diff does the ranking.
    """
    libc = _libc()
    table: dict[tuple[int, int], dict[str, object]] = {}
    totals: dict[str, dict[str, int | None]] = {}
    truncated = False
    mincore_failed = False

    def visit(label: str, root: Path, path: str, info: os.stat_result) -> None:
        nonlocal mincore_failed
        key = (info.st_dev, info.st_ino)
        if key in table:
            return
        resident = resident_bytes(libc, path, info.st_size)
        if resident is None and info.st_size:
            mincore_failed = True
        table[key] = {
            "group": label,
            "path": os.path.relpath(path, root.parent),
            "size": info.st_size,
            "resident": resident,
        }
        total = totals[label]
        total["files"] += 1  # type: ignore[operator]
        # mincore answers "resident" for a file the caller neither owns nor
        # could write, so such files are counted: their figure means nothing.
        if info.st_uid != os.getuid() and not os.access(path, os.W_OK):
            total["unverifiable_files"] += 1  # type: ignore[operator]
        total["bytes"] += info.st_size  # type: ignore[operator]
        if resident is not None and total["resident_bytes"] is not None:
            total["resident_bytes"] += resident  # type: ignore[operator]
        elif resident is None:
            total["resident_bytes"] = None

    for label, roots in groups.items():
        totals[label] = {"files": 0, "bytes": 0, "resident_bytes": 0, "unverifiable_files": 0}
        for root in roots:
            if truncated:
                break
            try:
                root_info = os.lstat(root)
            except OSError:
                continue
            if stat.S_ISREG(root_info.st_mode):
                visit(label, root, str(root), root_info)
                continue
            for current, directories, files in os.walk(root, followlinks=False):
                for name in files:
                    if len(table) >= CENSUS_FILE_LIMIT:
                        truncated = True
                        break
                    path = os.path.join(current, name)
                    try:
                        info = os.lstat(path)
                    except OSError:
                        continue
                    if stat.S_ISREG(info.st_mode):
                        visit(label, root, path, info)
                if truncated:
                    break
    return {
        "groups": totals,
        "truncated": truncated,
        "mincore_available": libc is not None and not mincore_failed,
        "files": table,
    }


def census_delta(before: dict[str, object], after: dict[str, object], top: int = 25) -> dict[str, object]:
    """Group totals before and after, and the files the build pulled in.

    `grown` is the `top` files whose resident bytes grew most; `cold` is the
    `top` largest files that were under half resident before the build, so
    what a cold start would have to read. Paths are relative to the root's
    parent, so the group's own directory name leads.
    """
    old: dict = before["files"]  # type: ignore[assignment]
    new: dict = after["files"]  # type: ignore[assignment]

    def entry(key, was: int | None, now: int | None) -> dict[str, object]:
        record = new.get(key) or old[key]
        return {
            "group": record["group"],
            "path": record["path"],
            "size": record["size"],
            "resident_before": was,
            "resident_after": now,
        }

    grown = []
    for key, record in new.items():
        was = (old.get(key) or {}).get("resident")
        now = record["resident"]
        if now is None:
            continue
        growth = now - (was or 0)
        if growth > 0:
            grown.append((growth, key, was, now))
    grown.sort(key=lambda item: -item[0])
    cold = [
        (record["size"], key)
        for key, record in old.items()
        if record["resident"] is not None and record["size"] > 0 and record["resident"] * 2 < record["size"]
    ]
    cold.sort(key=lambda item: -item[0])
    return {
        "before": before["groups"],
        "after": after["groups"],
        "truncated": bool(before["truncated"] or after["truncated"]),
        "mincore_available": bool(before["mincore_available"] and after["mincore_available"]),
        "grown": [entry(key, was, now) for _, key, was, now in grown[:top]],
        "cold_before": [
            entry(key, old[key]["resident"], (new.get(key) or {}).get("resident")) for _, key in cold[:top]
        ],
    }


def read_through(roots: list[Path], skipped: frozenset[str] = frozenset({"src", "doc", "man"})) -> dict[str, object]:
    """Read every regular file under the roots once, in order, and time it.

    This is the experiment for a cold toolchain: a sequential read brings the
    compiler into the page cache before anything runs it, where rustc would
    otherwise fault it in a few pages at a time.
    """
    started = time.perf_counter()
    files = 0
    total = 0
    for root in roots:
        for current, directories, names in os.walk(root, followlinks=False):
            directories[:] = sorted(name for name in directories if name not in skipped)
            for name in sorted(names):
                path = os.path.join(current, name)
                try:
                    if not stat.S_ISREG(os.lstat(path).st_mode):
                        continue
                    with open(path, "rb", buffering=0) as handle:
                        while True:
                            chunk = handle.read(1 << 20)
                            if not chunk:
                                break
                            total += len(chunk)
                    files += 1
                except OSError:
                    continue
    return {"files": files, "bytes": total, "seconds": round(time.perf_counter() - started, 3)}


def resident_ranges(
    roots: list[Path], gap_pages: int = 32, skipped: frozenset[str] = frozenset({"src", "doc", "man"})
) -> dict[str, object]:
    """Which byte ranges of the files under the roots are in the page cache.

    Recorded after a first build, this is the map of what the compiler read:
    a later job reads only those ranges back (warm) instead of the whole
    toolchain. Resident runs separated by at most `gap_pages` cold pages
    become one range, since reading a short gap costs less than another read
    call and the kernel reads ahead across it anyway. The walk is
    read_through's: regular files, no symlinks, `skipped` directories left
    out. Without mincore the map has no files.
    """
    page = mmap.PAGESIZE
    libc = _libc()
    files: list[dict[str, object]] = []
    total = resident_total = 0
    if libc is None:
        return {"page_size": page, "files": files, "bytes": 0, "resident_bytes": 0}
    paths: list[str] = []
    for root in roots:
        for current, directories, names in os.walk(root, followlinks=False):
            directories[:] = [name for name in directories if name not in skipped]
            paths.extend(os.path.abspath(os.path.join(current, name)) for name in names)
    for path in sorted(paths):
        try:
            info = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            continue
        vector = resident_pages(libc, path, info.st_size)
        if not vector:
            continue
        resident = [index for index, byte in enumerate(vector) if byte & 1]
        if not resident:
            continue
        runs: list[list[int]] = []
        for index in resident:
            if runs and index - runs[-1][1] - 1 <= gap_pages:
                runs[-1][1] = index
            else:
                runs.append([index, index])
        ranges = [
            [first * page, min(info.st_size, (last + 1) * page) - first * page] for first, last in runs
        ]
        files.append({"path": path, "size": info.st_size, "ranges": ranges})
        total += sum(length for _, length in ranges)
        resident_total += min(info.st_size, len(resident) * page)
    return {"page_size": page, "files": files, "bytes": total, "resident_bytes": resident_total}


WARM_CHUNK = 1 << 20


def warm(map_path: Path, out_path: Path) -> dict[str, object]:
    """Read the ranges a resident_ranges map lists, in order, then write
    what was read to out_path.

    Meant to run in the background while a job restores its cache or starts
    its build, so the compiler's pages are in memory before rustc faults them
    in a few at a time. A file that is gone, cannot be read or has another
    size than the map says is skipped: its pages would not be the compiler
    the map was recorded from. The result is written to a temporary file and
    renamed, so a reader never sees half of it.
    """
    started_ns = time.time_ns()
    started = time.perf_counter()
    result: dict[str, object] = {"files": 0, "ranges": 0, "bytes": 0, "skipped_files": 0}
    try:
        entries = json.loads(Path(map_path).read_text(encoding="utf-8")).get("files") or []
    except (OSError, ValueError, AttributeError) as error:
        entries = []
        result["error"] = f"unreadable map {map_path}: {error}"
    for entry in entries:
        try:
            fd = os.open(entry["path"], os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except (OSError, KeyError, TypeError):
            result["skipped_files"] += 1  # type: ignore[operator]
            continue
        try:
            if os.fstat(fd).st_size != entry.get("size"):
                result["skipped_files"] += 1  # type: ignore[operator]
                continue
            for offset, length in entry.get("ranges") or []:
                end = offset + length
                while offset < end:
                    chunk = os.pread(fd, min(WARM_CHUNK, end - offset), offset)
                    if not chunk:
                        break
                    offset += len(chunk)
                    result["bytes"] += len(chunk)  # type: ignore[operator]
                result["ranges"] += 1  # type: ignore[operator]
            result["files"] += 1  # type: ignore[operator]
        except (OSError, TypeError, ValueError):
            result["skipped_files"] += 1  # type: ignore[operator]
        finally:
            os.close(fd)
    result["seconds"] = round(time.perf_counter() - started, 3)
    result["started_ns"] = started_ns
    result["finished_ns"] = time.time_ns()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{out_path.name}.", dir=out_path.parent)
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump(result, stream)
        stream.write("\n")
    os.replace(temporary, out_path)
    return result


# The restore sampler: a separate process started before job B's timer and
# stopped when the build step begins, so it sees the cache action's restore.
# It keeps fewer columns than Sampler and scans no processes, so a sample is
# three small reads of /proc, four times a second.
RESTORE_INTERVAL = 0.25
RESTORE_CPU_FIELDS = ("user", "nice", "system", "idle", "iowait")
RESTORE_MEMORY_FIELDS = ("MemAvailable", "Cached", "Dirty", "Writeback")
# (name, index after the device name) of /proc/diskstats, per whole disk.
# in_flight is the I/Os in progress at the moment of the sample.
RESTORE_DISK_FIELDS = (
    ("sectors_read", 2),
    ("sectors_written", 6),
    ("ms_writing", 7),
    ("in_flight", 8),
    ("ms_io", 9),
)
SECTOR_BYTES = 512
# The longest a sampler runs when nothing stops it: a measure job's timeout.
RESTORE_MAX_SECONDS = 1800.0


def parse_disk_rows(text: str, disks: set[str] | frozenset[str]) -> dict[str, list[int]]:
    """RESTORE_DISK_FIELDS of each device of /proc/diskstats named in disks."""
    found: dict[str, list[int]] = {}
    need = 3 + max(index for _, index in RESTORE_DISK_FIELDS)
    for line in text.splitlines():
        parts = line.split()
        if len(parts) <= need or parts[2] not in disks:
            continue
        try:
            found[parts[2]] = [int(parts[3 + index]) for _, index in RESTORE_DISK_FIELDS]
        except ValueError:
            continue
    return found


def restore_columns(disks: list[str]) -> list[str]:
    """The column names of a restore sample over the given whole disks."""
    return [
        "t",
        *(f"cpu_{name}" for name in RESTORE_CPU_FIELDS),
        *(f"mem_{name}" for name in RESTORE_MEMORY_FIELDS),
        *(f"disk_{disk}_{name}" for disk in disks for name, _ in RESTORE_DISK_FIELDS),
    ]


def restore_row(elapsed: float, disks: list[str], stat_text: str, meminfo: str, diskstats: str) -> list[float | int | None]:
    """One row of restore_columns(disks) from the three files' text; a value
    a file does not list is null."""
    cpu = parse_cpu(stat_text) or [None] * len(CPU_FIELDS)
    memory = parse_meminfo(meminfo)
    per_disk = parse_disk_rows(diskstats, set(disks))
    row: list[float | int | None] = [round(elapsed, 3)]
    row.extend(cpu[CPU_FIELDS.index(name)] for name in RESTORE_CPU_FIELDS)
    row.extend(memory.get(name) for name in RESTORE_MEMORY_FIELDS)
    for disk in disks:
        row.extend(per_disk.get(disk) or [None] * len(RESTORE_DISK_FIELDS))
    return row


def sample_summary(probe: dict[str, object]) -> dict[str, object]:
    """What a restore sample says in a few numbers.

    seconds is the span from the first to the last sample. peak_dirty_kib and
    peak_writeback_kib are the largest values seen, in kB as /proc/meminfo
    gives them. Per disk: MiB read and written over the span and the mean
    write rate. cpu is the share of the span's jiffies spent in user (with
    nice), system, iowait and idle, out of those five.
    """
    columns = list(probe.get("columns") or [])
    samples = [row for row in probe.get("samples") or [] if isinstance(row, list) and len(row) == len(columns)]
    summary: dict[str, object] = {"samples": len(samples)}
    if len(samples) < 1:
        return summary

    def column(name: str) -> list[float | int | None]:
        if name not in columns:
            return []
        index = columns.index(name)
        return [row[index] for row in samples]

    def spread(name: str) -> int | float | None:
        values = [value for value in column(name) if value is not None]
        return values[-1] - values[0] if len(values) >= 2 else None

    times = [value for value in column("t") if value is not None]
    seconds = times[-1] - times[0] if len(times) >= 2 else 0.0
    summary["seconds"] = round(seconds, 3)
    for name, key in (("mem_Dirty", "peak_dirty_kib"), ("mem_Writeback", "peak_writeback_kib")):
        values = [value for value in column(name) if value is not None]
        summary[key] = max(values) if values else None
    available = [value for value in column("mem_MemAvailable") if value is not None]
    summary["min_available_kib"] = min(available) if available else None
    disks: dict[str, dict[str, object]] = {}
    for disk in probe.get("disks") or []:
        written = spread(f"disk_{disk}_sectors_written")
        read = spread(f"disk_{disk}_sectors_read")
        flight = [value for value in column(f"disk_{disk}_in_flight") if value is not None]
        written_mib = None if written is None else round(written * SECTOR_BYTES / 2**20, 1)
        disks[str(disk)] = {
            "read_mib": None if read is None else round(read * SECTOR_BYTES / 2**20, 1),
            "written_mib": written_mib,
            "mean_write_mib_s": round(written_mib / seconds, 1) if written_mib is not None and seconds > 0 else None,
            "ms_writing": spread(f"disk_{disk}_ms_writing"),
            "ms_io": spread(f"disk_{disk}_ms_io"),
            "peak_in_flight": max(flight) if flight else None,
        }
    summary["disks"] = disks
    deltas = {name: spread(f"cpu_{name}") for name in RESTORE_CPU_FIELDS}
    if all(value is not None for value in deltas.values()):
        total = sum(deltas.values())  # type: ignore[arg-type]
        if total > 0:
            summary["cpu"] = {
                "user": round((deltas["user"] + deltas["nice"]) / total, 3),  # type: ignore[operator]
                "system": round(deltas["system"] / total, 3),  # type: ignore[operator]
                "iowait": round(deltas["iowait"] / total, 3),  # type: ignore[operator]
                "idle": round(deltas["idle"] / total, 3),  # type: ignore[operator]
            }
    return summary


def write_atomically(out_path: Path, data: object) -> None:
    """Write data as JSON to a temporary file beside out_path, then rename it."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{out_path.name}.", dir=out_path.parent)
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump(data, stream)
        stream.write("\n")
    os.replace(temporary, out_path)


def sample_until(
    out_path: Path, stop_file: Path, interval: float = RESTORE_INTERVAL, max_seconds: float = RESTORE_MAX_SECONDS
) -> dict[str, object]:
    """Sample every interval until stop_file exists, max_seconds pass or the
    process gets SIGTERM, then write the samples and their summary to
    out_path. The last sample is taken when the stop is seen, so the stop is
    at most one interval late."""
    disks = sorted(whole_disks(read_text("/proc/diskstats") or ""))
    stopped = threading.Event()
    reason = {"why": "stop file"}

    def terminate(signum: int, frame: object) -> None:
        reason["why"] = "signal"
        stopped.set()

    signal.signal(signal.SIGTERM, terminate)
    started_ns = time.time_ns()
    started = time.monotonic()
    rows: list[list[float | int | None]] = []
    while True:
        elapsed = time.monotonic() - started
        try:
            rows.append(
                restore_row(
                    elapsed,
                    disks,
                    read_text("/proc/stat") or "",
                    read_text("/proc/meminfo") or "",
                    read_text("/proc/diskstats") or "",
                )
            )
        except Exception:  # noqa: BLE001 - a probe must never fail a job
            pass
        if stopped.is_set():
            break
        if stop_file.exists():
            break
        if elapsed >= max_seconds:
            reason["why"] = "max seconds"
            break
        if stopped.wait(interval):
            # Take one more sample at the signal, then stop.
            continue
    result: dict[str, object] = {
        "interval": interval,
        "started_ns": started_ns,
        "stopped_ns": time.time_ns(),
        "stop_reason": reason["why"],
        "disks": disks,
        "columns": restore_columns(disks),
        "samples": rows,
    }
    result["summary"] = sample_summary(result)
    write_atomically(out_path, result)
    return result


def main(argv: list[str]) -> int:
    """`probe.py warm --map <pages.json> --out <result.json>` or
    `probe.py sample --out <result.json> --stop-file <path>`; the module is
    otherwise imported by hosted.py and does nothing on import."""
    parser = argparse.ArgumentParser(description="Read the pages a resident_ranges map lists, or sample a restore.")
    commands = parser.add_subparsers(dest="command", required=True)
    warming = commands.add_parser("warm")
    warming.add_argument("--map", required=True)
    warming.add_argument("--out", required=True)
    sampling = commands.add_parser("sample")
    sampling.add_argument("--out", required=True)
    sampling.add_argument("--stop-file", required=True)
    sampling.add_argument("--interval", type=float, default=RESTORE_INTERVAL)
    sampling.add_argument("--max-seconds", type=float, default=RESTORE_MAX_SECONDS)
    args = parser.parse_args(argv)
    if args.command == "sample":
        sample_until(Path(args.out), Path(args.stop_file), args.interval, args.max_seconds)
        return 0
    warm(Path(args.map), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
