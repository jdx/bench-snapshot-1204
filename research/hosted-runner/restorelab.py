"""The runner's disk, and how fast it takes a restore apart.

Usage:
  restorelab.py disk-facts --out FILE [--workspace DIR] [--dd-mib N] [--no-sudo]
  restorelab.py experiments --out FILE --target DIR --cargo-home DIR --tool-dir DIR
                            --lab DIR [--mnt DIR] [--minutes N] [--min-free-gib N] [--no-sudo]

disk-facts records what the hosted runner's disks are (lsblk, df, the
kernel's dirty-page limits, each disk's queue settings, the Azure VM size) and
times a 1 GiB write with dd on the workspace's filesystem and on /mnt. It runs
before job B's timer.

experiments runs after job B's build. It packs what the changed action saves
(the target, Cargo's registry and git checkouts, the action's tool directory)
into one zstd tar and into two (target, and the rest), then times taking them
apart: decompressing only, listing, extracting on the workspace's disk, each
half alone, both halves at once, on /mnt, with the kernel's dirty-page limits
raised, and the full extract again at the end. Each experiment starts from a
dropped page cache with the archives read back into it, so the archive's
reads cost nothing and the writes are what is measured.

Nothing here fails the job: every step records its error and goes on. Steps
that need root use `sudo -n` and are recorded as "skipped: needs root" when it
asks for a password. Standard library only; run with `python3 -I`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import probe  # noqa: E402

DIRTY_SYSCTLS = (
    "dirty_ratio",
    "dirty_background_ratio",
    "dirty_bytes",
    "dirty_background_bytes",
    "dirty_expire_centisecs",
    "dirty_writeback_centisecs",
)
QUEUE_FILES = ("scheduler", "rotational", "read_ahead_kb", "nr_requests")
VM_SIZE_URL = "http://169.254.169.254/metadata/instance/compute/vmSize?api-version=2021-02-01&format=text"
# The name every directory this script creates carries, and the only names
# it deletes.
LAB_NAME = "hosted-restore-lab"
SCRATCH_PREFIX = "extract-"
DD_PREFIX = ".hosted-restore-dd-"
# @actions/cache compresses with `zstdmt --long=30` and extracts with
# `unzstd --long=30`.
ZSTD_COMPRESS = ("zstd", "-T0", "--long=30", "-q")
ZSTD_DECOMPRESS = ("zstd", "-d", "--long=30", "-q", "-c")
NEEDS_ROOT = "skipped: needs root"
GIB = 1 << 30
MIB = 1 << 20


# ---------------------------------------------------------------- pure parts


def parse_df(text: str) -> list[dict[str, object]]:
    """The rows of `df -B1 --output=source,fstype,size,avail,target`."""
    rows: list[dict[str, object]] = []
    for line in text.splitlines()[1:]:
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        source, fstype, size, avail, target = parts
        try:
            rows.append(
                {"source": source, "fstype": fstype, "size": int(size), "avail": int(avail), "target": target}
            )
        except ValueError:
            continue
    return rows


def parse_dd_seconds(text: str) -> float | None:
    """The seconds GNU dd reports on its last line: `N bytes (...) copied, S s, R MB/s`."""
    for line in reversed(text.splitlines()):
        if "copied," not in line:
            continue
        for part in line.split("copied,", 1)[1].split(","):
            words = part.split()
            if len(words) == 2 and words[1] == "s":
                try:
                    return float(words[0])
                except ValueError:
                    return None
    return None


def mib_per_s(byte_count: int | None, seconds: float | None) -> float | None:
    if not byte_count or not seconds or seconds <= 0:
        return None
    return round(byte_count / MIB / seconds, 1)


def tool_members(entries: list[str], incremental: bool) -> list[str]:
    """What the changed action keeps of its tool directory, as names under
    it: every top-level entry but mbx-cache, and of mbx-cache only
    incremental (reduceMbxCacheToIncremental)."""
    members = sorted(name for name in entries if name != "mbx-cache")
    if incremental:
        members.append("mbx-cache/incremental")
    return members


def relative_to_root(path: Path) -> str:
    """A member name for `tar -C /`: the absolute path without its leading /."""
    text = str(path)
    if not text.startswith("/"):
        raise ValueError(f"{path} is not absolute")
    return text.lstrip("/")


def restore_sysctl_writes(original: dict[str, int]) -> list[tuple[str, int]]:
    """The writes that put the dirty limits back as they were. The kernel
    keeps a ratio or a byte count for each limit, and writing one zeroes the
    other, so a nonzero `_bytes` was what was set and is written back;
    otherwise the ratio is."""
    writes: list[tuple[str, int]] = []
    for ratio, absolute in (
        ("dirty_background_ratio", "dirty_background_bytes"),
        ("dirty_ratio", "dirty_bytes"),
    ):
        if original.get(absolute):
            writes.append((absolute, int(original[absolute])))
        elif ratio in original:
            writes.append((ratio, int(original[ratio])))
    return writes


def inside(root: Path, path: Path) -> bool:
    """Whether path is a direct child of root whose name this script makes."""
    return (
        path.parent == root
        and root.name == LAB_NAME
        and root.is_absolute()
        and (path.name.startswith(SCRATCH_PREFIX) or path.name == "archives")
    )


# ------------------------------------------------------------ shell helpers


def run(command: list[str], timeout: float = 60.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, check=False
    )


def sudo(command: list[str], allowed: bool, timeout: float = 120.0) -> tuple[bool, str]:
    """Run command as root without a password; (ran, error)."""
    if not allowed:
        return False, NEEDS_ROOT
    try:
        result = run(["sudo", "-n", *command], timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"{NEEDS_ROOT}: {error}"
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        if "password" in message.lower():
            return False, NEEDS_ROOT
        return False, f"sudo {' '.join(command)} exited {result.returncode}: {message[-300:]}"
    return True, ""


def read_sysctls() -> dict[str, int]:
    values: dict[str, int] = {}
    for name in DIRTY_SYSCTLS:
        text = probe.read_text(f"/proc/sys/vm/{name}")
        try:
            values[name] = int((text or "").strip())
        except ValueError:
            continue
    return values


def device_of(path: str | Path) -> int | None:
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def free_bytes(path: str | Path) -> int | None:
    try:
        stats = os.statvfs(path)
    except OSError:
        return None
    return stats.f_bavail * stats.f_frsize


def write_json(path: Path, data: object) -> None:
    probe.write_atomically(path, data)


# --------------------------------------------------------------- disk facts


def dd_test(directory: Path, mib: int, as_root: bool, sudo_allowed: bool) -> dict[str, object]:
    """Write mib MiB of zeros with fdatasync into directory and time it."""
    scratch = directory / f"{DD_PREFIX}{os.getpid()}"
    command = ["dd", "if=/dev/zero", f"of={scratch}", "bs=1M", f"count={mib}", "conv=fdatasync"]
    result: dict[str, object] = {"directory": str(directory), "mib": mib, "as_root": as_root}
    started = time.perf_counter()
    try:
        if as_root:
            if not sudo_allowed:
                return {**result, "error": NEEDS_ROOT}
            completed = run(["sudo", "-n", *command], timeout=600)
        else:
            completed = run(command, timeout=600)
        seconds = time.perf_counter() - started
        if completed.returncode != 0:
            message = completed.stderr.strip()
            if as_root and "password" in message.lower():
                return {**result, "error": NEEDS_ROOT}
            return {**result, "error": f"dd exited {completed.returncode}: {message[-300:]}"}
        reported = parse_dd_seconds(completed.stderr)
        result.update(
            {
                "seconds": round(seconds, 3),
                "dd_seconds": reported,
                "mib_s": mib_per_s(mib * MIB, seconds),
                "dd_mib_s": mib_per_s(mib * MIB, reported),
            }
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        result["error"] = str(error)
    finally:
        if scratch.name.startswith(DD_PREFIX) and scratch.parent == directory:
            if as_root:
                sudo(["rm", "-f", "--", str(scratch)], sudo_allowed)
            else:
                try:
                    scratch.unlink()
                except FileNotFoundError:
                    pass
                except OSError as error:
                    result["cleanup_error"] = str(error)
    return result


def disk_facts(workspace: Path, dd_mib: int, sudo_allowed: bool) -> dict[str, object]:
    facts: dict[str, object] = {"cpu_model": probe.cpu_model(probe.read_text("/proc/cpuinfo"))}
    try:
        facts["lsblk"] = json.loads(run(["lsblk", "-b", "-J", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,ROTA,MODEL"]).stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        facts["lsblk"] = {"error": str(error)}
    paths = {
        "root": "/",
        "mnt": "/mnt",
        "workspace": str(workspace),
        "runner_temp": os.environ.get("RUNNER_TEMP", ""),
        "home": os.environ.get("HOME", ""),
    }
    df: dict[str, object] = {}
    for label, path in paths.items():
        if not path or not os.path.isdir(path):
            continue
        try:
            rows = parse_df(run(["df", "-B1", "--output=source,fstype,size,avail,target", path]).stdout)
            df[label] = {"path": path, **(rows[0] if rows else {"error": "no df row"})}
        except (OSError, subprocess.TimeoutExpired) as error:
            df[label] = {"path": path, "error": str(error)}
    facts["df"] = df
    facts["sysctl"] = read_sysctls()
    disks = sorted(probe.whole_disks(probe.read_text("/proc/diskstats") or ""))
    facts["queues"] = {
        disk: {name: (probe.read_text(f"/sys/block/{disk}/queue/{name}") or "").strip() for name in QUEUE_FILES}
        for disk in disks
    }
    try:
        vm = run(["curl", "-s", "-m", "2", "-H", "Metadata:true", VM_SIZE_URL], timeout=10)
        facts["vm_size"] = vm.stdout.strip() if vm.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        facts["vm_size"] = ""
    dd: dict[str, object] = {"workspace": dd_test(workspace, dd_mib, False, sudo_allowed)}
    mnt = Path("/mnt")
    if mnt.is_dir() and device_of(mnt) is not None and device_of(mnt) != device_of(workspace):
        dd["mnt"] = dd_test(mnt, dd_mib, True, sudo_allowed)
    else:
        dd["mnt"] = {"error": "skipped: /mnt is missing or on the workspace's device"}
    facts["dd"] = dd
    return facts


# --------------------------------------------------------------- experiments


def walk_totals(roots: list[Path]) -> dict[str, int]:
    """Bytes of regular files and entries (files, links, directories) under roots."""
    totals = {"bytes": 0, "files": 0, "entries": 0}
    for root in roots:
        if root.is_symlink() or root.is_file():
            totals["entries"] += 1
            if root.is_file() and not root.is_symlink():
                totals["files"] += 1
                totals["bytes"] += root.stat().st_size
            continue
        for directory, names, files in os.walk(root):
            totals["entries"] += 1 + len(files)
            for name in files:
                path = os.path.join(directory, name)
                try:
                    info = os.lstat(path)
                except OSError:
                    continue
                if os.path.isfile(path) and not os.path.islink(path):
                    totals["files"] += 1
                    totals["bytes"] += info.st_size
            # Symlinked directories are listed in names, not walked.
            totals["entries"] += sum(1 for name in names if os.path.islink(os.path.join(directory, name)))
    return totals


def components(target: Path, cargo_home: Path, tool_dir: Path) -> dict[str, list[Path]]:
    """What the changed action saves, per top-level component."""
    found: dict[str, list[Path]] = {}
    if target.is_dir():
        found["target"] = [target]
    if (cargo_home / "registry").is_dir():
        found["registry"] = [cargo_home / "registry"]
    if (cargo_home / "git").is_dir():
        found["git"] = [cargo_home / "git"]
    if tool_dir.is_dir():
        names = [entry.name for entry in tool_dir.iterdir()]
        members = tool_members(names, (tool_dir / "mbx-cache" / "incremental").is_dir())
        found["tool"] = [tool_dir / name for name in members]
    return found


def make_archive(members: list[Path], archive: Path) -> dict[str, object]:
    """tar the members, named relative to /, through zstd into archive."""
    manifest = archive.with_suffix(".list")
    manifest.write_text("".join(relative_to_root(path) + "\n" for path in members), encoding="utf-8")
    started = time.perf_counter()
    command = [
        "tar",
        "--posix",
        "-cf",
        str(archive),
        "-C",
        "/",
        "--files-from",
        str(manifest),
        "--use-compress-program",
        " ".join(ZSTD_COMPRESS),
    ]
    completed = run(command, timeout=900)
    result: dict[str, object] = {"seconds": round(time.perf_counter() - started, 3)}
    if completed.returncode not in (0, 1):
        # tar exits 1 when a file changed while it read it, which is no reason
        # to give up the archive.
        result["error"] = f"tar exited {completed.returncode}: {completed.stderr.strip()[-500:]}"
    if archive.is_file():
        result["bytes"] = archive.stat().st_size
    return result


def read_into_cache(paths: list[Path]) -> float:
    """Read each file once so its pages are cached; the seconds it took."""
    started = time.perf_counter()
    for path in paths:
        with open(path, "rb", buffering=0) as stream:
            while stream.read(8 * MIB):
                pass
    return round(time.perf_counter() - started, 3)


def dirty_kib() -> dict[str, int | None]:
    memory = probe.parse_meminfo(probe.read_text("/proc/meminfo") or "")
    return {"dirty_kib": memory.get("Dirty"), "writeback_kib": memory.get("Writeback")}


def spawn(command: list[str], stdin: object, stdout: object) -> subprocess.Popen:
    """Start command with its stderr in an unnamed file, not a pipe: nothing
    reads a pipe while the process runs, and a full one would stop it."""
    errors = tempfile.TemporaryFile()
    process = subprocess.Popen(command, stdin=stdin, stdout=stdout, stderr=errors)
    process.errors = errors  # type: ignore[attr-defined]
    return process


def start_pipeline(archive: Path, consumer: list[str] | None) -> list[tuple[str, subprocess.Popen]]:
    """zstd -d of archive into consumer's stdin, or into /dev/null."""
    if consumer is None:
        return [("zstd", spawn([*ZSTD_DECOMPRESS, str(archive)], subprocess.DEVNULL, subprocess.DEVNULL))]
    zstd = spawn([*ZSTD_DECOMPRESS, str(archive)], subprocess.DEVNULL, subprocess.PIPE)
    tar = spawn(consumer, zstd.stdout, subprocess.DEVNULL)
    assert zstd.stdout is not None
    zstd.stdout.close()
    return [("zstd", zstd), ("tar", tar)]


def reap(processes: list[tuple[str, subprocess.Popen]]) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Wait for each process with wait4, for its own CPU time; the
    user and system seconds per program name, summed, and the errors."""
    cpu: dict[str, dict[str, float]] = {}
    errors: list[str] = []
    for name, process in processes:
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        stderr = ""
        stream = getattr(process, "errors", None)
        if stream is not None:
            stream.seek(0)
            stderr = stream.read().decode("utf-8", "replace")
            stream.close()
        entry = cpu.setdefault(name, {"user_s": 0.0, "system_s": 0.0})
        entry["user_s"] = round(entry["user_s"] + usage.ru_utime, 3)
        entry["system_s"] = round(entry["system_s"] + usage.ru_stime, 3)
        if process.returncode != 0:
            errors.append(f"{name} exited {process.returncode}: {stderr.strip()[-300:]}")
    return cpu, errors


def remove_tree(path: Path) -> None:
    """Delete a scratch tree, making read-only directories writable first."""

    def retry(function, failed, info):  # type: ignore[no-untyped-def]
        try:
            os.chmod(os.path.dirname(failed), 0o700)
            os.chmod(failed, 0o700)
        except OSError:
            pass
        function(failed)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry)
    else:  # pragma: no cover
        shutil.rmtree(path, onerror=retry)


class Lab:
    """The experiments' state: where they write, what they have done."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.out = Path(args.out)
        self.lab = Path(args.lab).resolve()
        if self.lab.name != LAB_NAME:
            raise SystemExit(f"--lab must end in {LAB_NAME}, not {self.lab}")
        self.mnt = Path(args.mnt) if args.mnt else None
        self.sudo_allowed = not args.no_sudo
        self.deadline = time.monotonic() + args.minutes * 60
        self.min_free = int(args.min_free_gib * GIB)
        self.started = time.monotonic()
        self.result: dict[str, object] = {
            "kind": "restore-experiments",
            "zstd": list(ZSTD_COMPRESS),
            "minutes": args.minutes,
            "min_free_gib": args.min_free_gib,
            "experiments": [],
        }
        self.archives: dict[str, Path] = {}
        self.uncompressed: dict[str, int] = {}
        self.mnt_lab: Path | None = None

    def save(self) -> None:
        self.result["seconds"] = round(time.monotonic() - self.started, 3)
        try:
            write_json(self.out, self.result)
        except OSError as error:
            print(f"could not write {self.out}: {error}", file=sys.stderr)

    def build_archives(self, target: Path, cargo_home: Path, tool_dir: Path) -> None:
        found = components(target, cargo_home, tool_dir)
        sizes: dict[str, object] = {}
        for name, paths in found.items():
            sizes[name] = {"paths": [str(path) for path in paths], **walk_totals(paths)}
        self.result["components"] = sizes
        if "target" not in found:
            raise RuntimeError(f"no target directory at {target}")
        directory = self.lab / "archives"
        directory.mkdir(parents=True, exist_ok=True)
        rest = [path for name, paths in found.items() if name != "target" for path in paths]
        plans = {"full": [path for paths in found.values() for path in paths], "target": found["target"], "rest": rest}
        archives: dict[str, object] = {}
        for name, members in plans.items():
            if not members:
                archives[name] = {"error": "nothing to pack"}
                continue
            path = directory / f"{name}.tar.zst"
            archives[name] = make_archive(members, path)
            if path.is_file() and "error" not in archives[name]:  # type: ignore[operator]
                self.archives[name] = path
        self.result["archives"] = archives
        totals = {name: int(sizes[name]["bytes"]) for name in sizes}  # type: ignore[index]
        self.uncompressed = {
            "full": sum(totals.values()),
            "target": totals.get("target", 0),
            "rest": sum(value for name, value in totals.items() if name != "target"),
        }
        self.result["uncompressed_bytes"] = self.uncompressed
        self.save()

    def scratch(self, root: Path, name: str) -> Path:
        return Path(tempfile.mkdtemp(prefix=f"{SCRATCH_PREFIX}{name}-", dir=root))

    def prepare(self, archives: list[Path]) -> dict[str, object]:
        """sync, drop the page cache, then read the archives back into it."""
        started = time.perf_counter()
        os.sync()
        prepared: dict[str, object] = {"sync_s": round(time.perf_counter() - started, 3)}
        dropped, error = sudo(["sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"], self.sudo_allowed)
        prepared["caches_dropped"] = dropped
        if error:
            prepared["drop_caches"] = error
        prepared["archive_read_s"] = read_into_cache(archives)
        return prepared

    def experiment(self, name: str, archives: list[str], mode: str, root: Path | None = None) -> None:
        """Run one experiment and record it, whatever happens."""
        entry: dict[str, object] = {"name": name, "archives": archives, "mode": mode}
        self.result["experiments"].append(entry)  # type: ignore[union-attr]
        try:
            self._experiment(entry, archives, mode, root)
        except Exception as error:  # noqa: BLE001 - a failed experiment leaves the others
            entry["error"] = f"{type(error).__name__}: {error}"
        self.save()
        print(json.dumps({key: entry.get(key) for key in ("name", "wall_s", "sync_after_s", "error", "skipped")}))

    def _experiment(self, entry: dict[str, object], archives: list[str], mode: str, root: Path | None) -> None:
        if time.monotonic() > self.deadline:
            entry["skipped"] = "time limit"
            return
        missing = [name for name in archives if name not in self.archives]
        if missing:
            entry["skipped"] = f"no {' or '.join(missing)} archive"
            return
        entry["uncompressed_bytes"] = sum(self.uncompressed.get(name, 0) for name in archives)
        paths = [self.archives[name] for name in archives]
        scratches: list[Path] = []
        if mode == "extract":
            root = root or self.lab
            free = free_bytes(root)
            entry["free_bytes"] = free
            entry["directory"] = str(root)
            if free is None or free < self.min_free:
                entry["skipped"] = f"less than {self.min_free / GIB:g} GiB free in {root}"
                return
        entry.update(self.prepare(paths))
        processes: list[tuple[str, subprocess.Popen]] = []
        started = time.perf_counter()
        try:
            for path in paths:
                if mode == "decompress":
                    processes.extend(start_pipeline(path, None))
                elif mode == "list":
                    processes.extend(start_pipeline(path, ["tar", "-tf", "-"]))
                else:
                    assert root is not None
                    scratch = self.scratch(root, entry["name"])  # type: ignore[arg-type]
                    scratches.append(scratch)
                    processes.extend(start_pipeline(path, ["tar", "-xf", "-", "-C", str(scratch)]))
            cpu, errors = reap(processes)
            entry["wall_s"] = round(time.perf_counter() - started, 3)
            entry["mib_s"] = mib_per_s(int(entry["uncompressed_bytes"]), float(entry["wall_s"]))  # type: ignore[arg-type]
            entry["cpu"] = cpu
            if errors:
                entry["error"] = "; ".join(errors)
            entry.update(dirty_kib())
            synced = time.perf_counter()
            os.sync()
            entry["sync_after_s"] = round(time.perf_counter() - synced, 3)
        finally:
            for _, process in processes:
                if process.returncode is None:
                    process.kill()
                    try:
                        os.waitpid(process.pid, 0)
                    except ChildProcessError:
                        pass
                    process.returncode = -9
            removed = time.perf_counter()
            for scratch in scratches:
                if inside(scratch.parent, scratch) and scratch.parent in (self.lab, self.mnt_lab):
                    remove_tree(scratch)
            if scratches:
                entry["remove_s"] = round(time.perf_counter() - removed, 3)

    def mnt_root(self) -> tuple[Path | None, str]:
        """A lab directory on /mnt owned by this user, when /mnt is another
        block device than the workspace's."""
        if self.mnt is None or not self.mnt.is_dir():
            return None, "skipped: no /mnt"
        if device_of(self.mnt) == device_of(self.lab):
            return None, "skipped: /mnt is on the workspace's device"
        root = self.mnt / LAB_NAME
        made, error = sudo(["mkdir", "-p", "--", str(root)], self.sudo_allowed)
        if not made:
            return None, error
        owned, error = sudo(["chown", f"{os.getuid()}:{os.getgid()}", "--", str(root)], self.sudo_allowed)
        if not owned:
            return None, error
        self.mnt_lab = root
        return root, ""

    def dirty_raised(self) -> None:
        if time.monotonic() > self.deadline:
            self.result["experiments"].append(  # type: ignore[union-attr]
                {"name": "extract-dirty-raised", "archives": ["full"], "mode": "extract", "skipped": "time limit"}
            )
            self.save()
            return
        original = read_sysctls()
        self.result["sysctl_before"] = original
        entry_note: dict[str, object] = {}
        raised, error = sudo(
            ["sysctl", "-w", "vm.dirty_background_ratio=50", "vm.dirty_ratio=80"], self.sudo_allowed
        )
        try:
            if not raised:
                self.result["experiments"].append(  # type: ignore[union-attr]
                    {"name": "extract-dirty-raised", "archives": ["full"], "mode": "extract", "skipped": error}
                )
                self.save()
                return
            entry_note["sysctl_during"] = read_sysctls()
            self.experiment("extract-dirty-raised", ["full"], "extract")
            self.result["experiments"][-1].update(entry_note)  # type: ignore[index]
        finally:
            if raised:
                writes = restore_sysctl_writes(original)
                restored, error = sudo(
                    ["sysctl", "-w", *(f"vm.{name}={value}" for name, value in writes)], self.sudo_allowed
                )
                self.result["sysctl_restored"] = restored
                if error:
                    self.result["sysctl_restore_error"] = error
                self.result["sysctl_after"] = read_sysctls()
            self.save()

    def cleanup(self) -> None:
        archives = self.lab / "archives"
        if inside(self.lab, archives) and archives.is_dir():
            remove_tree(archives)
        for root in (self.lab, self.mnt_lab):
            if root is None or root.name != LAB_NAME:
                continue
            for child in list(root.iterdir()) if root.is_dir() else []:
                if inside(root, child):
                    remove_tree(child)
        try:
            self.lab.rmdir()
        except OSError:
            pass
        if self.mnt_lab is not None:
            sudo(["rmdir", "--", str(self.mnt_lab)], self.sudo_allowed)


def experiments(args: argparse.Namespace) -> int:
    lab = Lab(args)
    try:
        lab.lab.mkdir(parents=True, exist_ok=True)
        lab.build_archives(Path(args.target), Path(args.cargo_home), Path(args.tool_dir))
        lab.experiment("decompress", ["full"], "decompress")
        lab.experiment("untar-null", ["full"], "list")
        lab.experiment("extract", ["full"], "extract")
        lab.experiment("extract-target", ["target"], "extract")
        lab.experiment("extract-rest", ["rest"], "extract")
        lab.experiment("extract-parallel", ["target", "rest"], "extract")
        mnt, why = lab.mnt_root()
        if mnt is None:
            lab.result["experiments"].append(  # type: ignore[union-attr]
                {"name": "extract-mnt", "archives": ["full"], "mode": "extract", "skipped": why}
            )
        else:
            lab.experiment("extract-mnt", ["full"], "extract", mnt)
        lab.dirty_raised()
        lab.experiment("extract-last", ["full"], "extract")
    except Exception as error:  # noqa: BLE001 - never fail the job
        lab.result["error"] = f"{type(error).__name__}: {error}"
    finally:
        try:
            lab.cleanup()
        except Exception as error:  # noqa: BLE001
            lab.result["cleanup_error"] = f"{type(error).__name__}: {error}"
        lab.save()
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    facts = commands.add_parser("disk-facts")
    facts.add_argument("--out", required=True)
    facts.add_argument("--workspace", default=os.environ.get("GITHUB_WORKSPACE", os.getcwd()))
    facts.add_argument("--dd-mib", type=int, default=1024)
    facts.add_argument("--no-sudo", action="store_true", help="treat every root step as needing a password")
    lab = commands.add_parser("experiments")
    for flag in ("--out", "--target", "--cargo-home", "--tool-dir", "--lab"):
        lab.add_argument(flag, required=True)
    lab.add_argument("--mnt", default="/mnt")
    lab.add_argument("--minutes", type=float, default=12.0)
    lab.add_argument("--min-free-gib", type=float, default=6.0)
    lab.add_argument("--no-sudo", action="store_true", help="treat every root step as needing a password")
    args = parser.parse_args(argv)
    if args.command == "disk-facts":
        try:
            result = disk_facts(Path(args.workspace), args.dd_mib, not args.no_sudo)
        except Exception as error:  # noqa: BLE001 - never fail the job
            result = {"error": f"{type(error).__name__}: {error}"}
        write_json(Path(args.out), result)
        print(json.dumps(result, indent=2))
        return 0
    return experiments(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
