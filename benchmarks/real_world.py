#!/usr/bin/env python3
"""Build a pinned real-world project through the situations CI actually hits.

`measure_builds.py` measures this workspace against itself, which answers
"did mbx regress" but not "what does mbx do to somebody else's build". This
driver clones a pinned third-party subject and runs the same Cargo invocation
under raw cargo, mbx, and kache across scenarios drawn from the live hk and
mise cache workflows: a warm store with a fresh target, the next commit on the
branch, a second worktree, and a one-line edit rebuilt in place.

Every timing is wall clock around one build, the way CI experiences it. A
timed scenario is repeated (`--trials`) and reports the median trial with
every trial's timing beside it, because a scenario whose tools finish within
the run-to-run spread has not measured a difference between them. The registry
is fetched once up front and shared, so no cell is timed while it downloads
crates. Toolchains are pinned per subject: a runner-image Rust bump changes
every invocation digest at once, which reads as a cache that stopped working. See `benchmarks/README.md`.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# Pinned subjects. `parent` and `child` are adjacent real commits: seeding at
# the parent and building the child is the push-to-push CI case, so the pair
# has to be a genuine source change rather than two arbitrary revisions.
SUBJECTS: dict[str, dict[str, object]] = {
    "aube": {
        "description": "jdx/aube, a 15-crate Rust workspace with C dependencies",
        "url": "https://github.com/jdx/aube.git",
        # The child changes aube-resolver, so the next-commit build recompiles
        # it and every workspace crate that depends on it rather than a single
        # leaf. The pair postdates aube#1994; older commits race in the
        # primer build script when the contention scenario builds them side by
        # side.
        #
        # Both commits predate aube#2006 (c95323df), so every fresh clone
        # compiles a different aube-resolver and no cache restores it or the
        # crates above it. Move the pair to that commit and its successor once
        # one exists; until then --parent measures the no-change case there.
        "parent": "48b859b13cf05663f622e55426ea3902162bd5b7",
        "child": "478121b5d9475b9ef710022009d6cebf6bd573a3",
        "args": ["build", "--locked"],
        # Most of the workspace depends on aube-util, so an edit here rebuilds
        # a chain of crates. The binary's own main.rs is a thin shim and would
        # rebuild in about a second.
        "edit": "crates/aube-util/src/lib.rs",
    },
    "hk": {
        "description": "jdx/hk, a mid-size Rust CLI with C dependencies",
        "url": "https://github.com/jdx/hk.git",
        "parent": "27bb615768b85c9ac88e2abf8895219b44462871",
        "child": "fc29ead1456ba7c1f62826c284126410a4014b00",
        # No toolchain: the build uses whichever compiler the runner provides,
        # the way a user's build does. `toolchain` in the result records which
        # one that was, so a comparison can check it before trusting a delta
        # across runs.
        "args": ["build", "--locked"],
        # The edit scenario appends a comment here. Named per subject so a
        # moved pin fails instead of editing some other crate.
        "edit": "src/main.rs",
    },
    "mise": {
        "description": "jdx/mise, a large Rust CLI workspace with C dependencies",
        "url": "https://github.com/jdx/mise.git",
        # Adjacent commits. The child changes src/cli/install.rs in the top
        # crate and an e2e test, and leaves Cargo.lock alone.
        "parent": "809489d68c0f7a0c2eca0dd55d3757f6072b072b",
        "child": "603ddb87b8d49e82e0284da29f2daadc251fd9dd",
        "args": ["build", "--locked"],
        "edit": "src/main.rs",
    },
    "fnox": {
        "description": "jdx/fnox, a 3-crate Rust workspace with C dependencies",
        "url": "https://github.com/jdx/fnox.git",
        # The child changes fnox-core (temp_file_secrets.rs) and the top
        # crate (src/commands/get.rs, set.rs), and leaves Cargo.lock alone.
        # The default features need libudev-dev (ctap-hid-fido2 -> hidapi).
        "parent": "1f0b91a30b3dba59a2288a38eb03cbbe7e63236a",
        "child": "ce9fb35dc25e732ac44f4516bfe64058a68ca97c",
        "args": ["build", "--locked"],
        "edit": "src/main.rs",
    },
    "usage": {
        "description": "jdx/usage, a 26-member Rust workspace",
        "url": "https://github.com/jdx/usage.git",
        # The child changes usage-lib and the cli crate (cli/src/cli/lint.rs)
        # and leaves Cargo.lock alone. A virtual workspace: the build covers
        # every member, benches/shadows/* included.
        "parent": "45c7e4cbbb5421d909ec546e89ed7ca8e15c896a",
        "child": "033f7d005dcf4a00e4a2d909c30142d7ca8f4ee3",
        "args": ["build", "--locked"],
        "edit": "cli/src/main.rs",
    },
    "pitchfork": {
        "description": "jdx/pitchfork, a single-crate Rust CLI with C dependencies",
        "url": "https://github.com/jdx/pitchfork.git",
        # The child changes src/pitchfork_toml.rs, src/proxy/hostname.rs and
        # src/template.rs, and leaves Cargo.lock alone. Its build.rs has
        # rerun-if-changed=ui/dist, a git-ignored directory the script itself
        # writes, so a second build in one checkout recompiles the crate.
        "parent": "c59821f2c45300c8b3b04e283b1aa19cfb16dda5",
        "child": "2d53d59281729d877e9165b1c39148a5cc606b81",
        "args": ["build", "--locked"],
        "edit": "src/main.rs",
    },
    "mr-boxington": {
        "description": "jdx/mr-boxington, a 7-crate Rust workspace with C dependencies",
        "url": "https://github.com/jdx/mr-boxington.git",
        # The child changes crates/mbx/src/build_script.rs (and its tests and
        # docs) and leaves Cargo.lock alone.
        "parent": "488673f3c125c52537e1b1be2343b92d81b433c6",
        "child": "66cd662e6835f2b6d36f07a80f6444e60cba8a49",
        "args": ["build", "--locked"],
        "edit": "crates/mbx/src/main.rs",
    },
}

TOOLS = (
    "cargo",
    "cargo-target",
    "mbx-sequential",
    "mbx-unscheduled",
    "mbx-released",
    "mbx",
    "mbx-archive",
    "mbx-shared",
    "mbx-publish",
    "mbx-publish-lazy",
    "mbx-publish-background",
    "kache",
    "kache-executables",
)

# Runner rows that can no longer run. Both drove the file form of incremental
# archive reuse with the binary under test (`mbx cache import-incremental`,
# `export-incremental`, MBX_INCREMENTAL_ARCHIVE), and that form is gone: the
# `mbx-shared` row replaces them. They stay in TOOLS, so the other scenarios
# can still run `mbx`, but the runner scenario refuses them by name.
REMOVED_RUNNER_TOOLS: dict[str, str] = {
    "mbx": (
        "the runner row `mbx` ran `mbx cache import-incremental`, which the binary under "
        "test no longer has; use `mbx-shared`"
    ),
    "mbx-archive": (
        "the runner row `mbx-archive` needs MBX_INCREMENTAL_ARCHIVE and `mbx cache "
        "export-incremental`, which the binary under test no longer has; use `mbx-shared`"
    ),
}

# Both run kache the same way and differ only in KACHE_CACHE_EXECUTABLES.
# "kache-executables" is kache's default on Linux and the row to quote as
# kache; "kache" turns that default off. See the comment where the variable
# is set.
KACHE_TOOLS = ("kache", "kache-executables")

# The first three run the same binary. The contention scenario separates the
# current sequential lint shape, the proposed parallel shape, and a parallel
# control with the machine-wide scheduler off. Everywhere else they would just
# measure mbx repeatedly. `mbx-released` runs a separately installed release
# (--mbx-released), so the runner scenario can show what the version a user
# can install today does beside the one under test. `mbx-publish` runs the
# same binary as `mbx` with the eager-publish prototype switched on, and
# `mbx-publish-lazy` the same again with job B's import left to the build.
# `mbx-publish-background` is the lazy row with the import started by the
# session as job B's build starts. `mbx-archive` is the row for the shipped
# form of that idea: one setting, MBX_INCREMENTAL_ARCHIVE, that does all of it
# with the binary under test (--mbx). `mbx-shared` is its replacement: the
# binary under test with CI's own environment and no mbx setting, so the state
# travels in the cache's results (`shared_incremental`, on by default in CI).
# The three prototype rows need a binary
# that still has their switches, so they run the one named by --mbx-prototype.
MBX_TOOLS = (
    "mbx",
    "mbx-archive",
    "mbx-shared",
    "mbx-sequential",
    "mbx-unscheduled",
    "mbx-released",
    "mbx-publish",
    "mbx-publish-lazy",
    "mbx-publish-background",
)

# The rows that set the prototype switches. They run the binary named by
# --mbx-prototype, and the runner scenario leaves them out without it.
PROTOTYPE_TOOLS = ("mbx-publish", "mbx-publish-lazy", "mbx-publish-background")

# The row that hands both jobs the archive in MBX_INCREMENTAL_ARCHIVE. Its job A
# exports with no path argument, and job B runs no import step: the build's
# session imports the archive when the build starts.
ARCHIVE_TOOLS = ("mbx-archive",)

# Rows whose job B does not run `mbx cache import-incremental`: its build is
# handed the archive in MBX_LAZY_INCREMENTAL_ARCHIVE and imports it only when
# a compile needs private state.
LAZY_IMPORT_TOOLS = ("mbx-publish-lazy", "mbx-publish-background")

# Every row whose job B leaves the incremental archive to its build.
BUILD_IMPORT_TOOLS = (*LAZY_IMPORT_TOOLS, *ARCHIVE_TOOLS)

# Lazy rows whose job B also sets MBX_BACKGROUND_INCREMENTAL_IMPORT: the
# session imports when the build starts, whether or not a compile needs it.
BACKGROUND_IMPORT_TOOLS = ("mbx-publish-background",)

# What each row of the runner scenario carries from job A to job B, in the
# order it is saved and restored. A fresh CI runner keeps nothing else, so this
# is the whole difference between the rows. The mbx store is saved without its
# `incremental/` directory: that state travels in the archive mbx writes
# itself, which is the feature the row exists to measure. Saving it inside the
# store as well would carry it twice and leave the import nothing to restore.
RUNNER_PERSISTS: dict[str, tuple[str, ...]] = {
    "cargo": (),
    "cargo-target": ("target",),
    "kache": ("store",),
    "kache-executables": ("store",),
    "mbx-released": ("store",),
    # Nothing but the store: the state travels in its results.
    "mbx-shared": ("store",),
    # The two rows main() refuses (REMOVED_RUNNER_TOOLS). Kept so the trial
    # code and its tests still describe what they did.
    "mbx": ("store", "incremental"),
    "mbx-archive": ("store", "incremental"),
    "mbx-publish": ("store", "incremental"),
    "mbx-publish-lazy": ("store", "incremental"),
    "mbx-publish-background": ("store", "incremental"),
}

# The two follow-up jobs the runner scenario restores job A's state into. Job A
# always builds the parent commit; "no-change" builds it again, as a rerun or a
# second workflow on the same push does, and "next-commit" builds the child,
# as the next push does.
RUNNER_CASES: tuple[tuple[str, str], ...] = (
    ("no-change", "parent"),
    ("next-commit", "child"),
)


def subject_for_run(
    subject: dict[str, object],
    scenarios: tuple[str, ...],
    parent: str | None,
    child: str | None,
    repository: str | None,
) -> dict[str, object]:
    """The subject with the revisions and repository a run was started with.

    Raises ValueError with the message for the option that cannot be honoured.
    """
    subject = dict(subject)
    for option, value in (("--parent", parent), ("--child", child)):
        if value is not None and not re.fullmatch(r"[0-9a-f]{40}", value):
            raise ValueError(f"{option} takes a full lowercase commit hash")
    if child is not None and parent is None:
        raise ValueError("--child needs --parent")
    if parent is not None:
        if scenarios != ("runner",):
            raise ValueError("--parent works only with --scenarios runner")
        subject["parent"] = parent
        subject["child"] = child
    if repository is not None:
        subject["url"] = repository
    return subject


def runner_cases(subject: dict[str, object]) -> tuple[tuple[str, str], ...]:
    """The runner cases this subject has a revision for.

    A run started with --parent and no --child has no child: nothing follows
    that revision yet, so only the case that builds the parent again can run.
    """
    return tuple((case, revision) for case, revision in RUNNER_CASES if subject.get(revision))

# Overlapping compilation jobs from the check, lint, and test stages a Rust CI
# pipeline commonly stacks on one large runner. Two Cargo processes barely
# press a 30-vCPU machine; six distinct workloads create enough overlap to test
# whether the machine-wide pool helps without manufacturing identical jobs.
# Parallel cells need separate targets so Cargo's target lock does not
# serialize them; the sequential reference retains one shared target to show
# the shape a non-parallel job already gets.
CONTENTION_JOBS: tuple[tuple[str, list[str]], ...] = (
    ("check-default", ["check", "--locked"]),
    ("check-all", ["check", "--all-features", "--all-targets", "--locked"]),
    ("clippy-default", ["clippy", "--locked"]),
    ("clippy-all", ["clippy", "--all-features", "--all-targets", "--locked"]),
    ("test-default", ["test", "--no-run", "--locked"]),
    (
        "test-all",
        ["test", "--all-features", "--all-targets", "--no-run", "--locked"],
    ),
)

# Which tools each scenario asks for, and whether it publishes a timing.
#
# `repeatable` is what --trials multiplies. Every scenario here is a timing
# that needs a spread to be read against, and every one of them gets it.
# cargo appears only where a no-cache baseline is meaningful: in "warm" it
# would just repeat its cold number.
SCENARIOS: dict[str, dict[str, object]] = {
    "warm": {
        "tools": ("mbx", "kache"),
        "description": (
            "warm store, fresh target -- CI restoring the same commit; "
            "plain Cargo has no cache to restore"
        ),
        "repeatable": True,
    },
    "worktree": {
        "tools": ("cargo", "mbx", "kache"),
        "description": (
            "first build in a second git worktree at the same commit, with a warm "
            "local store and each tool's default target placement"
        ),
        "baseline": "uncached baseline",
        "repeatable": True,
    },
    "commit": {
        "tools": ("cargo", "mbx", "kache"),
        "description": (
            "cache tools warmed at the parent commit, build the child -- "
            "Cargo is the uncached push-to-push baseline"
        ),
        "baseline": "uncached baseline",
        "repeatable": True,
    },
    "edit": {
        "tools": ("cargo", "mbx", "kache"),
        "description": (
            "one line changed and rebuilt in place, incremental on -- "
            "the local edit loop in its steady state, where Cargo is the "
            "thing to beat"
        ),
        # Everywhere else cargo is a control with no cache to help it. Here
        # it keeps its target and incremental state, and is the thing to beat.
        "baseline": "incremental rebuild",
        "repeatable": True,
    },
    "contention": {
        "tools": ("mbx-sequential", "mbx-unscheduled", "mbx"),
        "description": (
            "six overlapping check, Clippy, and test jobs -- sequential for context, "
            "then parallel with and without mbx's machine-wide compiler limit"
        ),
        "kind": "contention",
        "repeatable": True,
    },
    "runner": {
        "tools": (
            "cargo",
            "cargo-target",
            "kache",
            "kache-executables",
            "mbx-released",
            "mbx-shared",
            "mbx-publish",
            "mbx-publish-lazy",
            "mbx-publish-background",
        ),
        "description": (
            "two CI jobs on fresh runners: job A builds the parent commit and "
            "saves what the row persists, job B restores it on a clean machine "
            "and builds the same commit or the next one"
        ),
        "baseline": "uncached baseline",
        "kind": "runner",
        "repeatable": True,
    },
}


class Skipped(Exception):
    """A cell could not run for a reason that is not a benchmark failure."""


class MachineSampler:
    """What the whole machine was doing while a batch of builds ran.

    Cargo bounds the compilers *it* starts; nothing bounds the compilers of
    the job next to it, which is the problem the machine-wide scheduler
    exists to solve. So the measurement has to be taken from outside every
    build -- how many real compilers existed at once, and how close the
    machine came to running out of memory while they did.
    """

    INTERVAL = 0.05

    def __init__(self) -> None:
        self.peak_compilers = 0
        self.min_available_bytes: int | None = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self) -> MachineSampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _sample(self) -> None:
        while not self._stop.is_set():
            compilers = count_compilers()
            if compilers is not None:
                self.peak_compilers = max(self.peak_compilers, compilers)
            available = available_memory_bytes()
            if available is not None:
                self.min_available_bytes = (
                    available
                    if self.min_available_bytes is None
                    else min(self.min_available_bytes, available)
                )
            self.samples += 1
            self._stop.wait(self.INTERVAL)


def count_compilers() -> int | None:
    """Real compiler processes running anywhere on this machine, or None.

    Counted by what the process actually is rather than by what started it:
    a shim is invoked under its own name and execs nothing, so matching the
    `rustc` executable itself is what separates the compilations from the
    wrappers in front of them. Cargo's target-info and stdin probes carry
    `--crate-name` too and compile nothing, so `--print` and a standalone
    stdin argument are excluded just as the scheduler excludes them.
    """
    try:
        listing = subprocess.run(
            ["ps", "-Ao", "args="], text=True, capture_output=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if listing.returncode != 0:
        return None
    count = 0
    for line in listing.stdout.splitlines():
        arguments = line.split()
        has_crate_name = any(
            argument == "--crate-name" or argument.startswith("--crate-name=")
            for argument in arguments
        )
        if not arguments or (
            not has_crate_name
            or any(argument.startswith("--print") for argument in arguments)
            or "-" in arguments
        ):
            continue
        executable = arguments[0]
        if Path(executable).name in ("rustc", "rustc.exe"):
            count += 1
    return count


def available_memory_bytes() -> int | None:
    """Memory the machine could still hand out, on hosts that report it.

    `MemAvailable` counts reclaimable memory rather than free pages alone,
    which is the number that says whether another compiler would fit. Only
    Linux publishes it, and Linux is what CI runs; elsewhere the scenario
    reports concurrency without the memory column rather than guessing.
    """
    try:
        with open("/proc/meminfo", encoding="utf-8") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def rust_release(version: str | None) -> str | None:
    """The bare release out of a `rustc 1.97.1 (8bab26f4f 2026-07-14)` line.

    Nothing pins the compiler any more, so the published `toolchain` is read
    back from the one that ran rather than written down in advance.
    """
    if version is None:
        return None
    parts = version.split()
    return parts[1] if len(parts) > 1 else None


def filesystem(path: Path) -> dict[str, object]:
    """The filesystem the timed builds run on, and whether it can clone.

    Every store and every target directory in a run lives under one scratch
    tree, so one answer describes them all. It is worth recording because a
    cache hit costs whatever putting the bytes in place costs: on a filesystem
    that can clone a reflink writes nothing, and on one that cannot the restore
    either links the object or copies every byte. Two runs on the same runner
    profile can land on different filesystems and produce numbers that are not
    comparable, with nothing in the results saying so.
    """
    described: dict[str, object] = {"path": str(path)}
    # Every probe below is best effort. This is a note about the run, not part
    # of it, and a runner missing `findmnt` or `df` must not lose an hour of
    # measurements to a description of where they happened.
    if sys.platform == "linux":
        probe = describe_with(
            ["findmnt", "--noheadings", "--target", str(path), "--output", "SOURCE,FSTYPE,OPTIONS"]
        )
        if probe:
            source, _, rest = probe.partition(" ")
            fstype, _, options = rest.strip().partition(" ")
            described.update({"source": source, "type": fstype, "options": options.strip()})
    else:
        probe = describe_with(["df", "-P", str(path)])
        if probe:
            described["df"] = probe.splitlines()[-1]
    described["clones"] = clones_supported(path)
    return described


def describe_with(command: list[str]) -> str | None:
    """Run one description probe, or nothing when it cannot run."""
    try:
        probe = subprocess.run(command, text=True, capture_output=True, check=False)
    except OSError:
        return None
    return probe.stdout.strip() if probe.returncode == 0 and probe.stdout.strip() else None


def clones_supported(path: Path) -> bool | None:
    """Whether a copy-on-write clone works here, answered by doing one.

    Asked of the filesystem rather than of the platform: a Linux runner may be
    on ext4 or on XFS with reflink, and the same kernel gives opposite answers.

    Linux only, and deliberately. `cp --reflink=always` fails when it cannot
    clone, which is the whole question; macOS `cp -c` quietly copies instead
    and still exits zero, so asking it there would report support that is not
    there. A wrong answer in the published results is worse than none, and the
    benchmark runs on Linux.
    """
    if sys.platform != "linux":
        return None
    probe = Path(tempfile.mkdtemp(dir=path))
    try:
        source = probe / "source"
        source.write_bytes(b"clone probe")
        return (
            subprocess.run(
                ["cp", "--reflink=always", str(source), str(probe / "destination")],
                capture_output=True,
                check=False,
            ).returncode
            == 0
        )
    except OSError:
        # No `cp`, or a directory that cannot be written. Either way this is a
        # note about the run, not a reason to lose it.
        return None
    finally:
        shutil.rmtree(probe, ignore_errors=True)


def sha256_of(path: Path) -> str:
    """The SHA-256 of a file, hex, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_binaries(
    runner: Runner, tools: tuple[str, ...]
) -> dict[str, dict[str, str]]:
    """The binary each mbx row of the run used, by path and SHA-256.

    Rows without a binary are left out: they were skipped, or are not mbx.
    """
    found: dict[str, dict[str, str]] = {}
    for tool in tools:
        if tool not in MBX_TOOLS:
            continue
        binary, _flag = runner.mbx_binary(tool)
        if binary is not None:
            found[tool] = {"path": str(binary), "sha256": sha256_of(binary)}
    return found


def select_tools(requested: tuple[str, ...], mbx_prototype: Path | None) -> tuple[str, ...]:
    """The requested rows, without the prototype rows when there is no prototype binary.

    The prototype rows need a binary that still has their switches. Without
    --mbx-prototype they are left out of the run rather than failed.
    """
    if mbx_prototype is not None:
        return requested
    return tuple(tool for tool in requested if tool not in PROTOTYPE_TOOLS)


def tool_version(
    command: str, *, checkout: Path | None = None, environment: dict[str, str] | None = None
) -> str | None:
    """What the executable used by a build reports about itself."""
    executable = shutil.which(command)
    if executable is None:
        return None
    for flag in ("--version", "-V"):
        try:
            return (
                subprocess.check_output(
                    [executable, flag], text=True, cwd=checkout, env=environment
                )
                .strip()
                .splitlines()[0]
            )
        except (subprocess.CalledProcessError, OSError):
            continue
    return None


def is_mise_shim(path: str | Path) -> bool:
    """Whether an executable is one of mise's shims rather than a tool binary."""
    parent = Path(path).parent
    return parent.name == "shims" and "mise" in parent.parts


class UnusableKache(Exception):
    """kache is on PATH only as something a build cannot run."""


def resolve_kache(explicit: Path | None) -> Path | None:
    """The kache binary to run, as an absolute path, or None if there is none.

    A mise shim is not good enough. It picks a version from the configuration
    of whatever directory it runs in, and the builds run inside the subject's
    checkout, whose configuration does not name kache. A mise shim in the
    command that started this script can also drop an install directory a
    caller put first on PATH, so the shim is what PATH finds. Both turn into
    a kache build that fails at its first rustc call.

    A shim that cannot be traced to a binary raises UnusableKache. kache is
    optional outside the runner scenario, so the caller skips its rows with
    that reason instead of stopping a run that also measures other tools.
    """
    if explicit is not None:
        resolved = explicit.resolve()
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise SystemExit(f"--kache {explicit} is not an executable file")
        return resolved
    found = shutil.which("kache")
    if found is None:
        return None
    if not is_mise_shim(found):
        return Path(found).resolve()
    try:
        located = subprocess.run(
            ["mise", "which", "kache"], text=True, capture_output=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        located = ""
    if located and not is_mise_shim(located) and Path(located).is_file():
        return Path(located).resolve()
    raise UnusableKache(
        f"kache on PATH is the mise shim {found}, which selects no version here; "
        "pass --kache with the path to the kache binary"
    )


def git_environment() -> dict[str, str]:
    """Prevent an outer Git invocation from redirecting a checkout command."""
    environment = os.environ.copy()
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
    ):
        environment.pop(name, None)
    return environment


def git(*args: str | Path, cwd: Path | None = None) -> None:
    # --quiet goes right after the subcommand, never after a revision, where
    # checkout would read it as a pathspec. A clone per cell would otherwise
    # bury the phase progress this prints between builds.
    subcommand, *rest = [str(arg) for arg in args]
    subprocess.run(
        ["git", subcommand, "--quiet", *rest], cwd=cwd, env=git_environment(), check=True
    )


def clone(subject: dict[str, object], revision: str, destination: Path) -> None:
    """Materialize the subject at one revision.

    A full clone is fetched once into a cache and every checkout is created
    from it, so the network is touched once per invocation rather than once
    per cell.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    git("clone", "--no-checkout", "--shared", str(subject["mirror"]), destination)
    git("checkout", "--detach", revision, cwd=destination)


def worktree(source: Path, revision: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "worktree", "add", "--quiet", "--detach", str(destination), revision],
        cwd=source,
        env=git_environment(),
        check=True,
    )


class Runner:
    """Runs one build and reports what the cache did with it."""

    def __init__(
        self,
        output: Path,
        cargo_home: Path,
        mbx: Path | None,
        mbx_released: Path | None = None,
        kache: Path | None = None,
        kache_unusable: str | None = None,
        mbx_prototype: Path | None = None,
    ) -> None:
        self.output = output
        self.cargo_home = cargo_home
        self.mbx = mbx
        self.mbx_released = mbx_released
        self.mbx_prototype = mbx_prototype
        self.kache = kache
        # Why kache rows are skipped although PATH has a kache; see resolve_kache.
        self.kache_unusable = kache_unusable

    def kache_binary(self) -> str | None:
        """The kache executable every kache build, stats call, and stop uses.

        main() resolves it once to a real binary (see resolve_kache), so a
        build never depends on what PATH a subprocess or the checkout's tool
        configuration happens to give it.
        """
        if self.kache is not None:
            return str(self.kache)
        if self.kache_unusable is not None:
            return None
        return shutil.which("kache")

    def base_environment(
        self,
        subject: dict[str, object],
        target: Path,
        local: bool = False,
        default_target: bool = False,
    ) -> dict[str, str]:
        environment = os.environ.copy()
        environment.update(
            {
                "CARGO_HOME": str(self.cargo_home),
                # Off for the CI scenarios, matching what CI sets. The edit
                # loop turns it on, because a developer's rebuild has it on.
                "CARGO_INCREMENTAL": "1" if local else "0",
                "CARGO_TERM_COLOR": "never",
            }
        )
        if default_target:
            environment.pop("CARGO_TARGET_DIR", None)
        else:
            environment["CARGO_TARGET_DIR"] = str(target)
        if subject.get("toolchain") is not None:
            environment["RUSTUP_TOOLCHAIN"] = str(subject["toolchain"])
        # A wrapper inherited from the caller's shell would silently cache the
        # supposedly uncached baseline.
        for variable in ("RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"):
            environment.pop(variable, None)
        if local:
            # The edit loop is the one scenario about a developer's machine,
            # and it has to look like one. mbx reads CI to decide policy: with
            # it set, learned incremental reuse is off (policy.rs), because a
            # runner has no earlier state to build on and never edits code.
            # Leaving it set would measure the loop with the feature that
            # makes the loop fast deliberately disabled, on a machine nobody
            # edits code on. Cleared for every tool, not just mbx.
            for variable in ("CI", "GITHUB_ACTIONS"):
                environment.pop(variable, None)
        return environment

    def mbx_binary(self, tool: str) -> tuple[Path | None, str]:
        """The binary one mbx row runs, and the flag that names it."""
        if tool == "mbx-released":
            return self.mbx_released, "--mbx-released"
        if tool in PROTOTYPE_TOOLS:
            return self.mbx_prototype, "--mbx-prototype"
        return self.mbx, "--mbx"

    def invocation(
        self,
        *,
        tool: str,
        cell: str,
        subject: dict[str, object],
        checkout: Path,
        target: Path,
        store: Path,
        args: list[str] | None = None,
        toolchain: str | None = None,
        local: bool = False,
        default_target: bool = False,
        ci_runner: bool = False,
        incremental_archive: Path | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        """The command and environment one cell runs the subject under.

        Shared by the single-build scenarios and the contention batch, so a
        parallel job is started exactly the way a lone one is -- otherwise the
        two shapes could drift and the comparison between them would stop
        meaning anything.
        """
        environment = self.base_environment(subject, target, local, default_target)
        if toolchain is not None:
            environment["RUSTUP_TOOLCHAIN"] = toolchain
        # A directly invoked Cargo can otherwise find a different rustc via
        # mise's PATH shim. Resolve both binaries the same way for every row,
        # including the mbx row it is compared against.
        environment["RUSTC"] = self.real_rust_tool("rustc", checkout, environment)
        args = list(subject["args"]) if args is None else args  # type: ignore[arg-type]
        if ci_runner:
            runner_environment(tool, environment, incremental_archive)

        if tool in ("cargo", "cargo-target"):
            environment["MBX_DISABLE"] = "1"
            return [self.real_rust_tool("cargo", checkout, environment), *args], environment
        if tool in MBX_TOOLS:
            binary, flag = self.mbx_binary(tool)
            if binary is None:
                raise Skipped(f"no mbx binary was given ({flag})")
            environment.update(
                {
                    "MBX_CACHE_DIR": str(store),
                    "MBX_STATS_REPORT": str(self.output / f"{cell}-stats.json"),
                }
            )
            # The scheduler is on by default, so the unscheduled variant is
            # the one that has to say so. Both name it explicitly: an
            # inherited MBX_SCHEDULER would otherwise decide the comparison
            # the scenario exists to make.
            environment["MBX_SCHEDULER"] = "0" if tool == "mbx-unscheduled" else "1"
            return [str(binary), *args], environment
        if tool in KACHE_TOOLS:
            kache = self.kache_binary()
            if kache is None:
                raise Skipped(self.kache_unusable or "kache is not on PATH")
            environment.update(
                {
                    "MBX_DISABLE": "1",
                    "RUSTC_WRAPPER": kache,
                    "KACHE_CACHE_DIR": str(store),
                    "KACHE_RUNTIME_DIR": str(store.parent / f"{store.name}-runtime"),
                    # The benchmark measures local caching; a remote would
                    # measure a network instead, and mbx is run local-only too.
                    "KACHE_LOCAL_ONLY": "1",
                }
            )
            return [self.real_rust_tool("cargo", checkout, environment), *args], environment
        raise ValueError(f"unknown tool {tool}")

    @staticmethod
    def real_rust_tool(name: str, checkout: Path, environment: dict[str, str]) -> str:
        # A developer may have installed mbx as a transparent cargo shim on
        # PATH. The raw Cargo baseline and kache row must bypass that shim.
        # Prefer rustup in the subject checkout so its toolchain file is
        # honored. System Rust installations can use their binaries on PATH.
        if shutil.which("rustup") is not None:
            return subprocess.check_output(
                ["rustup", "which", name],
                cwd=checkout,
                env=environment,
                text=True,
            ).strip()
        if environment.get("RUSTUP_TOOLCHAIN"):
            raise Skipped("a requested Rust toolchain requires rustup")
        resolved = shutil.which(name)
        if resolved is None:
            raise Skipped(f"{name} is not on PATH")
        return resolved

    def stop_kache(self, *, subject: dict[str, object], checkout: Path, store: Path) -> None:
        """Stop the daemon for this cell before its scratch directory is removed."""
        kache = self.kache_binary()
        if kache is None:
            # The trial was skipped before any daemon could start.
            return
        environment = self.base_environment(subject, checkout / "target", default_target=True)
        environment.update(
            {
                "KACHE_CACHE_DIR": str(store),
                "KACHE_RUNTIME_DIR": str(store.parent / f"{store.name}-runtime"),
                "KACHE_LOCAL_ONLY": "1",
            }
        )
        subprocess.run(
            [kache, "daemon", "stop"],
            cwd=checkout,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )

    def run(
        self,
        *,
        tool: str,
        cell: str,
        subject: dict[str, object],
        checkout: Path,
        target: Path,
        store: Path,
        toolchain: str | None = None,
        local: bool = False,
        fresh_target: bool = True,
        default_target: bool = False,
        keep_daemon: bool = False,
        ci_runner: bool = False,
        incremental_archive: Path | None = None,
    ) -> dict[str, object]:
        """Run one build and return its timing plus whatever the tool reported."""
        # Every scenario but the edit loop starts from a fresh target, as a CI
        # runner does. The edit loop rebuilds in the one its seed produced.
        if fresh_target:
            shutil.rmtree(target, ignore_errors=True)
        extra: dict[str, object] = {}
        command, environment = self.invocation(
            tool=tool,
            cell=cell,
            subject=subject,
            checkout=checkout,
            target=target,
            store=store,
            toolchain=toolchain,
            local=local,
            default_target=default_target,
            ci_runner=ci_runner,
            incremental_archive=incremental_archive,
        )
        # Recorded rather than assumed: the runner scenario's gate checks that
        # its Cargo rows really ran with no wrapper in front of rustc.
        extra["rustc_wrapper"] = environment.get("RUSTC_WRAPPER")
        if tool in KACHE_TOOLS and ci_runner:
            # The one setting that tells the two kache rows apart, recorded so
            # the gate can check each row ran the configuration it is named for.
            extra["kache_cache_executables"] = environment.get("KACHE_CACHE_EXECUTABLES")

        started = time.perf_counter_ns()
        completed = subprocess.run(
            command,
            cwd=checkout,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        duration_ns = time.perf_counter_ns() - started
        # The wall clock when the build exited. What follows here for some
        # tools (kache's two stats calls and stopping its daemon) is this
        # harness's bookkeeping, and a caller timing up to the end of the
        # build must stop here, for every tool alike.
        build_finished_ns = time.time_ns()

        log = self.output / f"{cell}.log"
        log.write_text(
            f"$ {' '.join(command)}\n\n{completed.stdout}\n{completed.stderr}", encoding="utf-8"
        )
        if completed.returncode != 0:
            if tool in KACHE_TOOLS and not keep_daemon:
                self.stop_kache(subject=subject, checkout=checkout, store=store)
            raise RuntimeError(f"{cell}/{tool} build failed; see {log}")

        if tool in MBX_TOOLS:
            report = self.output / f"{cell}-stats.json"
            if report.is_file():
                extra["stats"] = json.loads(report.read_text(encoding="utf-8"))
            extra["summary"] = completed.stderr.strip().splitlines()[-8:]
        elif tool in KACHE_TOOLS:
            # kache's stats output is prose we do not own; record it verbatim
            # rather than parsing a format that is free to change.
            stats = subprocess.run(
                [self.kache_binary() or "kache", "stats"],
                cwd=checkout,
                env=environment,
                text=True,
                capture_output=True,
            )
            extra["summary"] = stats.stdout.strip().splitlines()
            if ci_runner:
                # The runner scenario keeps kache's store between jobs, and a
                # summary over the last day would count job A's events as
                # job B's. The latest session is this build alone. Kept as
                # kache printed it, for the same reason as the prose above.
                last = subprocess.run(
                    [self.kache_binary() or "kache", "stats", "--last-build", "--json"],
                    cwd=checkout,
                    env=environment,
                    text=True,
                    capture_output=True,
                )
                try:
                    report = json.loads(last.stdout).get("report", {})
                    # The whole report carries every event and a trace, over
                    # half a megabyte a build. The totals are what a reader
                    # checks a timing against.
                    extra["kache_last_build"] = {
                        key: report[key]
                        for key in ("meta", "summary", "timing", "storage")
                        if key in report
                    }
                except (json.JSONDecodeError, AttributeError):
                    extra["kache_last_build"] = {"unparsed": last.stdout, "stderr": last.stderr}
            # Each cell points kache at its own runtime directory. The
            # worktree seed keeps that daemon running for the timed build;
            # other calls stop it before their scratch tree is removed.
            if not keep_daemon:
                self.stop_kache(subject=subject, checkout=checkout, store=store)

        # An edit that invalidated nothing would render as a very fast
        # rebuild, so the gate needs to know whether a compiler ran at all.
        extra["recompiled"] = "Compiling " in completed.stderr
        # How many units Cargo found stale and handed to rustc or its wrapper.
        # Under a cache a handed-over unit may still be restored rather than
        # compiled, so this is Cargo's view, not the compiler's. The runner
        # scenario reports it so a restored target that Cargo still rebuilt
        # shows as what it was.
        extra["cargo_compiling_lines"] = completed.stderr.count("Compiling ")
        if tool in ("cargo", "cargo-target"):
            # Clearing the wrapper variables is not proof they were the only
            # way in. A `cargo` that is itself an mbx shim, as on a developer's
            # own machine, gives the baseline the cache it is the control for.
            extra["wrapped"] = "mbx[" in completed.stderr
        return {
            "tool": tool,
            "wall_duration_ns": duration_ns,
            "build_finished_ns": build_finished_ns,
            **extra,
        }

    def mbx_command(
        self,
        *,
        tool: str,
        cell: str,
        subject: dict[str, object],
        checkout: Path,
        target: Path,
        store: Path,
        args: list[str],
        incremental_archive: Path | None = None,
    ) -> dict[str, object]:
        """Run one mbx subcommand, such as an incremental export, and time it.

        Built from the same invocation as the build beside it, so the command
        sees the same cache directory, toolchain, and CI policy the build did.
        Anything else and an export could read a different checkout's state.
        """
        command, environment = self.invocation(
            tool=tool,
            cell=cell,
            subject=subject,
            checkout=checkout,
            target=target,
            store=store,
            args=args,
            ci_runner=True,
            incremental_archive=incremental_archive,
        )
        # A cache command is not a build, and a stats report it might leave
        # would be read as one.
        environment.pop("MBX_STATS_REPORT", None)
        started = time.perf_counter_ns()
        completed = subprocess.run(
            command, cwd=checkout, env=environment, text=True, capture_output=True
        )
        duration_ns = time.perf_counter_ns() - started
        log = self.output / f"{cell}.log"
        log.write_text(
            f"$ {' '.join(command)}\n\n{completed.stdout}\n{completed.stderr}", encoding="utf-8"
        )
        if completed.returncode != 0:
            raise RuntimeError(f"{cell}/{tool} `{' '.join(args)}` failed; see {log}")
        return {"duration_ns": duration_ns, "stdout": completed.stdout, "log": str(log)}

    def run_batch(
        self,
        *,
        tool: str,
        cell: str,
        subject: dict[str, object],
        checkout: Path,
        work: Path,
        store: Path,
        permits: int,
    ) -> dict[str, object]:
        """Start every CI job at once and measure what the machine did.

        The batch is timed end to end rather than per job: what a developer
        waiting on CI experiences is when the last one finishes, and what the
        machine experiences is all of them at their overlap.
        """
        jobs = []
        prepared_targets: set[Path] = set()
        for name, args in CONTENTION_JOBS:
            # This is the before/after the real lint job experiences. Its
            # sequential commands reuse one Cargo target. Concurrent Cargo
            # processes instead need separate targets or Cargo's directory
            # lock turns the allegedly parallel run back into a serial one.
            target_name = "shared" if tool == "mbx-sequential" else name
            target = work / f"target-{cell}-{target_name}"
            if target not in prepared_targets:
                shutil.rmtree(target, ignore_errors=True)
                prepared_targets.add(target)
            command, environment = self.invocation(
                tool=tool,
                cell=f"{cell}-{name}",
                subject=subject,
                checkout=checkout,
                target=target,
                store=store,
                args=args,
            )
            if tool in MBX_TOOLS:
                # Stated rather than left to the default, so the bound the
                # scenario checks is the bound it asked for -- mbx counts the
                # CPUs it can actually use, which a container may limit.
                environment["MBX_SCHEDULER_CPUS"] = str(permits)
            jobs.append((name, command, environment))

        # Straight to files rather than pipes. A pipe holds 64KiB, and these
        # jobs are only read after they are all started, so a chatty one would
        # block on a full buffer instead of compiling -- which would land in
        # the timing as though the machine had been busy.
        logs = {name: self.output / f"{cell}-{name}.log" for name, _ in CONTENTION_JOBS}
        started = time.perf_counter_ns()
        with MachineSampler() as sampler:
            running = []
            for name, command, environment in jobs:
                handle = logs[name].open("w", encoding="utf-8")
                handle.write(f"$ {' '.join(command)}\n\n")
                handle.flush()
                process = subprocess.Popen(
                    command,
                    cwd=checkout,
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
                running.append((name, process, handle))
                if tool == "mbx-sequential":
                    # Wait here rather than in the common loop below so the
                    # next Cargo process cannot overlap this one.
                    process.wait()
            finished = []
            for name, process, handle in running:
                returncode = process.wait()
                handle.close()
                finished.append((name, returncode))
        duration_ns = time.perf_counter_ns() - started

        job_results = []
        for name, returncode in finished:
            if returncode != 0:
                raise RuntimeError(f"{cell}/{tool} job {name} failed; see {logs[name]}")
            job_results.append({"job": name})

        result: dict[str, object] = {
            "tool": tool,
            "wall_duration_ns": duration_ns,
            "jobs": job_results,
            "peak_compilers": sampler.peak_compilers,
            "min_available_bytes": sampler.min_available_bytes,
            "permits": permits if tool == "mbx" else None,
            "samples": sampler.samples,
        }
        if tool in MBX_TOOLS:
            # One report per job; the batch's hits are their sum, since the
            # jobs shared a store and each one's hits are real restorations.
            # Summed across the batch rather than reported per job: the
            # scenario's unit is the batch, and six jobs sharing one store
            # restore between them whatever the batch restored. The
            # materialization counters come along for the same reason they are
            # published everywhere else -- six overlapping restores that copied
            # every byte cost something a run should be able to say.
            summed: dict[str, int] = {}
            for name, _ in CONTENTION_JOBS:
                report = self.output / f"{cell}-{name}-stats.json"
                if not report.is_file():
                    continue
                job = json.loads(report.read_text(encoding="utf-8"))
                for field in ("hits", *PUBLISHED_MATERIALIZATION):
                    if field in job:
                        summed[field] = summed.get(field, 0) + int(job[field])
            result["stats"] = {"hits": 0, **summed}
        return result


# What the checked-in results file keeps from each mbx stats report. The full
# report is in the run's own output directory; the published file is reviewed
# by a person in a pull request, so it carries what a reader needs to judge the
# timing beside it and nothing else.
# How a restore put the bytes there. A warm scenario is almost entirely this,
# and the three mechanisms do not cost remotely the same: a clone or a link
# writes nothing, a copy writes every restored byte. Published because a run
# that quietly copied looks exactly like one that did not, and the difference
# is most of the number beside it.
PUBLISHED_MATERIALIZATION = (
    "reflinked_output_files",
    "reflinked_output_bytes",
    "hardlinked_output_files",
    "hardlinked_output_bytes",
    "copied_output_files",
    "copied_output_bytes",
)

PUBLISHED_STATS = (
    "lookups",
    "hits",
    "misses",
    "unconsulted",
    "predictions_loaded",
    "restored_output_files",
    "restored_output_bytes",
    *PUBLISHED_MATERIALIZATION,
    # Incremental state carried in cached results (stats version 6).
    "shared_state_restored_compilations",
    "shared_state_fetched_bytes",
    "shared_state_fetch_duration_ns",
    "shared_state_unpacked_bytes",
    "shared_state_unpack_duration_ns",
    "shared_state_packed_units",
    "shared_state_packed_bytes",
    "shared_state_pack_duration_ns",
)

# What a contention cell publishes beyond its timing: the machine measurements
# are the point of that scenario, not a detail of it.
PUBLISHED_CONTENTION = ("peak_compilers", "min_available_bytes", "permits")

# Every trial's timing. The page needs the spread to decide whether the gap
# between two tools means anything.
PUBLISHED_TRIALS = ("trials", "wall_durations_ns")

# The edit scenario's discarded first edit. It is not the loop, which is why it
# is not the timing, but it is what the loop costs to get into.
PUBLISHED_EDIT = ("warmup_wall_duration_ns",)

# The runner scenario's split of a CI job: the job B headline is restore plus
# build, and the page needs both halves and what was carried to read it.
PUBLISHED_RUNNER = (
    "case",
    "job_a_wall_duration_ns",
    "save_duration_ns",
    "archive_bytes",
    "restore_duration_ns",
    "job_b_wall_duration_ns",
)


class Progress:
    """Durable progress lines for long-running benchmark logs."""

    def __init__(self, total: int, width: int = 24) -> None:
        self.total = total
        self.width = width
        self.completed = 0
        self.started = 0.0

    def bar(self) -> str:
        filled = self.width * self.completed // self.total
        percent = 100 * self.completed // self.total
        return (
            f"[{'#' * filled}{'-' * (self.width - filled)}] "
            f"{self.completed}/{self.total} ({percent}%)"
        )

    def preparing(self) -> None:
        print(f"{self.bar()} preparing benchmark subject", file=sys.stderr, flush=True)

    def start(self, cell: str) -> None:
        self.started = time.perf_counter()
        print(f"{self.bar()} running {cell}", file=sys.stderr, flush=True)

    def finish(self, cell: str, outcome: str = "completed") -> None:
        elapsed = time.perf_counter() - self.started
        self.completed += 1
        print(
            f"{self.bar()} {outcome} {cell} in {elapsed:.1f}s",
            file=sys.stderr,
            flush=True,
        )


def publishable(result: dict[str, object]) -> dict[str, object]:
    """Strip a run down to what the documentation site publishes."""
    scenarios = []
    for scenario in result["scenarios"]:  # type: ignore[index]
        cells = []
        for cell in scenario["results"]:
            trimmed: dict[str, object] = {
                "tool": cell["tool"],
                "wall_duration_ns": cell["wall_duration_ns"],
            }
            for field in (
                PUBLISHED_CONTENTION + PUBLISHED_TRIALS + PUBLISHED_EDIT + PUBLISHED_RUNNER
            ):
                if field in cell:
                    trimmed[field] = cell[field]
            stats = cell.get("stats")
            if isinstance(stats, dict):
                trimmed["stats"] = {
                    field: stats[field] for field in PUBLISHED_STATS if field in stats
                }
                if scenario["scenario"] == "worktree":
                    for field in ("compiler", "wrapper_phases_ns", "bypasses"):
                        if field in stats:
                            trimmed["stats"][field] = stats[field]
            cells.append(trimmed)
        scenarios.append({**scenario, "results": cells})
    return {**result, "scenarios": scenarios}


def hits(cell: dict[str, object]) -> int:
    stats = cell.get("stats")
    if isinstance(stats, dict):
        return int(stats.get("hits", 0))
    return 0


def restored_files(cell: dict[str, object]) -> int:
    stats = cell.get("stats")
    if isinstance(stats, dict):
        return int(stats.get("restored_output_files", 0))
    return 0


def touch_source(subject: dict[str, object], checkout: Path, marker: str) -> None:
    """Make the one-line source change the edit loop is built around.

    A trailing comment is enough: rustc recompiles the crate for any change to
    the file, and a larger edit would measure a different amount of the
    subject's own code every time the pinned revision moves.
    """
    source = checkout / str(subject["edit"])
    if not source.is_file():
        raise RuntimeError(f"{subject['edit']} is not in the pinned checkout")
    with source.open("a", encoding="utf-8") as handle:
        handle.write(f"\n// mbx benchmark edit {marker}\n")


# What the `mbx-shared` row removes from the environment it inherits: every mbx
# setting about incremental compilation. CI's own defaults decide the row.
SHARED_ROW_UNSET = (
    "MBX_SHARED_INCREMENTAL",
    "MBX_EAGER_INCREMENTAL",
    "MBX_LEARNED_INCREMENTAL",
    "MBX_INCREMENTAL",
    "MBX_VERIFY",
)

# The setting that turns on eager reuse, lookup before compile, and the session's
# import of the archive it names, and that `mbx cache export-incremental` writes
# to when given no path.
ARCHIVE_SETTING = "MBX_INCREMENTAL_ARCHIVE"


def runner_environment(
    tool: str, environment: dict[str, str], incremental_archive: Path | None = None
) -> dict[str, str]:
    """Give one row of the runner scenario the environment its CI job has.

    Every row is a CI job, so every row gets `CI` whatever the caller's shell
    had: mbx reads it to choose its CI policy, and a run from a developer's
    terminal would otherwise measure the laptop policy on a pretend runner.

    `incremental_archive` is the archive a row hands its build. Job B of a lazy
    row gets one, and both jobs of the `mbx-archive` row do, since that row's
    one setting also decides where job A exports. Every other build runs
    without one.
    """
    environment["CI"] = "true"
    # Only the publish rows publish. Removed first, so a caller's shell that
    # has the switch set cannot turn it on for the row it is compared against.
    environment.pop("MBX_EAGER_PUBLISH", None)
    # Likewise only the lazy row's job B imports during its build.
    environment.pop("MBX_LAZY_INCREMENTAL_ARCHIVE", None)
    environment.pop("MBX_BACKGROUND_INCREMENTAL_IMPORT", None)
    # Only the archive row names an archive in the setting that replaced the
    # prototype switches, so a caller's value reaches no row.
    environment.pop(ARCHIVE_SETTING, None)
    # Only `mbx-shared` runs with the carried-state setting left to CI's own
    # default, so a caller's value cannot turn it on or off for another row.
    environment.pop("MBX_SHARED_INCREMENTAL", None)
    if tool == "mbx-shared":
        # What a CI job has: CI=true and no mbx incremental setting at all.
        # The build's defaults turn the feature on, and that is the row.
        for name in SHARED_ROW_UNSET:
            environment.pop(name, None)
    elif tool == "mbx-archive":
        # The setting turns on eager reuse itself, so MBX_EAGER_INCREMENTAL is
        # removed rather than set: this row measures the one setting alone, and
        # a caller's value cannot stand in for it.
        environment.pop("MBX_EAGER_INCREMENTAL", None)
        if incremental_archive is not None:
            environment[ARCHIVE_SETTING] = str(incremental_archive)
    elif tool == "cargo-target":
        # The "just cache target/" job leaves Cargo's defaults alone, and the
        # dev profile compiles workspace crates incrementally. Forcing that off
        # would throw away the state that makes a restored target worth having.
        environment.pop("CARGO_INCREMENTAL", None)
    elif tool == "mbx":
        # "Carry state between CI runners" requires eager reuse on both the
        # exporting and the importing build: CI turns learned reuse off, so
        # without it the imported state goes unused.
        environment["MBX_EAGER_INCREMENTAL"] = "1"
    elif tool in ("mbx-publish", *LAZY_IMPORT_TOOLS):
        # The eager-publish prototype: the same eager reuse, but each eager
        # unit looks itself up first and stores what it compiled, so job B
        # can restore job A's workspace crates instead of recompiling them.
        environment["MBX_EAGER_INCREMENTAL"] = "1"
        environment["MBX_EAGER_PUBLISH"] = "1"
        if tool in LAZY_IMPORT_TOOLS and incremental_archive is not None:
            environment["MBX_LAZY_INCREMENTAL_ARCHIVE"] = str(incremental_archive)
            if tool in BACKGROUND_IMPORT_TOOLS:
                environment["MBX_BACKGROUND_INCREMENTAL_IMPORT"] = "1"
    elif tool == "mbx-released":
        # The released row is the store alone. Stated, so an inherited setting
        # cannot quietly give it incremental state it has no archive for.
        environment["MBX_EAGER_INCREMENTAL"] = "0"
    elif tool in KACHE_TOOLS:
        # kache (2.4.0 and 2.5.0) caches executables on Linux unless this
        # variable says otherwise, and kache-action leaves it unset unless its
        # `cache-executables` input is true (that input's default of false
        # does not turn the caching off). So "kache-executables" behaves as
        # kache's default and as the action's, checked by running each version
        # with the variable unset, and "kache" is a variant with executables left
        # out. An earlier comment here had the two the wrong way round.
        environment["KACHE_CACHE_EXECUTABLES"] = "1" if tool == "kache-executables" else "0"
    return environment


def pack_commands(
    source: Path, archive: Path, exclude: tuple[str, ...] = ()
) -> tuple[list[str], list[str]]:
    """The tar and zstd commands one directory is saved with.

    tar piped through `zstd -T0` at its default level, the same for every
    row, so the archive sizes and save times compare tools rather than
    compressors. Exclusions are anchored at the
    top of the directory, so only the named top-level entries are left out.
    """
    tar = ["tar", "-C", str(source), *(f"--exclude=./{name}" for name in exclude), "-cf", "-", "."]
    return tar, ["zstd", "-T0", "-q", "-f", "-o", str(archive)]


def unpack_commands(archive: Path, destination: Path) -> tuple[list[str], list[str]]:
    """The zstd and tar commands one saved directory is restored with."""
    return ["zstd", "-d", "-q", "-c", str(archive)], ["tar", "-C", str(destination), "-xf", "-"]


def pipeline(first: list[str], second: list[str], log: Path) -> int:
    """Run `first | second`, fail if either side failed, and return the wall time.

    Both sides write their diagnostics to one log, which is where a failed
    save or restore points.
    """
    with log.open("w", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(first)} | {' '.join(second)}\n\n")
        handle.flush()
        started = time.perf_counter_ns()
        producer = subprocess.Popen(first, stdout=subprocess.PIPE, stderr=handle)
        consumer = subprocess.Popen(second, stdin=producer.stdout, stderr=handle)
        # Closed here so the producer sees a broken pipe if the consumer dies,
        # rather than blocking forever on a reader that is gone.
        assert producer.stdout is not None
        producer.stdout.close()
        consumer.wait()
        producer.wait()
        duration_ns = time.perf_counter_ns() - started
    if producer.returncode != 0 or consumer.returncode != 0:
        raise RuntimeError(f"`{first[0]} | {second[0]}` failed; see {log}")
    return duration_ns


def wipe(path: Path, root: Path) -> None:
    """Remove one tree the scenario created, and refuse anything outside root.

    A fresh runner is modelled by deleting what the last one left. The paths
    are computed, so each is checked against the scratch root before anything
    is removed, and a removal that left something behind fails the trial
    rather than letting job B start from state it should not have.
    """
    resolved = path.resolve()
    scratch = root.resolve()
    if resolved == scratch or scratch not in resolved.parents:
        raise RuntimeError(f"refusing to remove {resolved}: it is not inside {scratch}")
    if not resolved.exists() and not resolved.is_symlink():
        return
    refused: list[str] = []
    if resolved.is_dir() and not resolved.is_symlink():

        def writable_then_retry(function, failed: str, _: BaseException) -> None:
            # A cache store keeps finished entries read-only so nothing edits
            # them in place, and a read-only directory cannot have its entries
            # removed. Only paths rmtree is already walking inside the
            # checked tree reach this.
            for path in {Path(failed).parent, Path(failed)}:
                if path == resolved or resolved in path.parents:
                    with contextlib.suppress(OSError):
                        path.chmod(path.lstat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
            try:
                function(failed)
            except OSError as error:
                refused.append(f"{failed}: {error.strerror}")

        shutil.rmtree(resolved, onexc=writable_then_retry)
    else:
        resolved.unlink()
    if resolved.exists():
        # Name what stayed, so a failure can be told apart: an entry that
        # could not be made writable, or one a process added during the walk.
        shown = "; ".join(refused[:3]) or "nothing reported an error"
        more = f" (and {len(refused) - 3} more)" if len(refused) > 3 else ""
        raise RuntimeError(
            f"could not remove {resolved}, so job B would not start clean: {shown}{more}"
        )


def count_files(path: Path) -> int:
    """Regular files under path, the measure of whether a restore restored anything."""
    if not path.is_dir():
        return 0
    return sum(1 for entry in path.rglob("*") if entry.is_file() and not entry.is_symlink())


_IMPORTED = re.compile(r"imported incremental state for (\d+) units")
_KEPT = re.compile(r"kept the existing state of (\d+) units")


def parse_import(stdout: str) -> dict[str, object]:
    """What `mbx cache import-incremental` said it restored.

    Read from its printed summary because that is the command's only report.
    "imported nothing" is its wording for an archive from another checkout
    path or another state format, both of which succeed and restore nothing.
    """
    restored = _IMPORTED.search(stdout)
    kept = _KEPT.search(stdout)
    return {
        "restored_units": int(restored.group(1)) if restored else 0,
        "kept_units": int(kept.group(1)) if kept else 0,
        "imported_nothing": "imported nothing" in stdout,
    }


# Where a build that imported lazily records what that import did, in its
# checkout's directory under the store's `incremental/`.
LAZY_IMPORT_MARKER = "lazy-import.json"
# The same record under the name the shipped setting writes it with.
ARCHIVE_IMPORT_MARKER = "archive-import.json"


def import_marker(tool: str) -> str:
    """The marker file name the binary behind one row writes."""
    return LAZY_IMPORT_MARKER if tool in PROTOTYPE_TOOLS else ARCHIVE_IMPORT_MARKER


def shared_state_report(stats: object) -> dict[str, object] | None:
    """What one build's stats say about the incremental state its results carried.

    Hits, misses and every `shared_state_*` field of the stats report (stats
    version 6), copied as the build wrote them, so a trial shows whether state
    was found and unpacked without reading the whole report. None for a build
    with no stats.
    """
    if not isinstance(stats, dict):
        return None
    report: dict[str, object] = {
        key: stats[key] for key in ("version", "hits", "misses") if key in stats
    }
    report.update({key: value for key, value in stats.items() if key.startswith("shared_state_")})
    return report


def lazy_import_report(root: Path, marker_name: str = LAZY_IMPORT_MARKER) -> dict[str, object]:
    """What job B's lazy import did, from the marker the build left.

    A store holds one checkout here, so at most one marker. None means no
    compile needed private state, and nothing was imported.
    """
    markers = sorted(root.glob(f"*/{marker_name}"))
    if len(markers) > 1:
        raise RuntimeError(f"{root} holds {len(markers)} {marker_name} markers, expected one")
    if not markers:
        return {"ran": False}
    marker = json.loads(markers[0].read_text())
    return {
        "ran": True,
        # No compiler with private state starts before the marker is
        # written, so this time separates what the import wrote from what
        # rustc wrote, whoever imported.
        "marker_mtime_ns": markers[0].stat().st_mtime_ns,
        "outcome": marker.get("outcome"),
        # A marker from before the field was added was written by a compile.
        "importer": marker.get("importer") or "compile",
        "error": marker.get("error"),
        "restored_units": int(marker.get("restored_units") or 0),
        "restored_bytes": int(marker.get("restored_bytes") or 0),
        "skipped_units": int(marker.get("skipped_units") or 0),
        "skipped_bytes": int(marker.get("skipped_bytes") or 0),
        "duration_ns": int(marker.get("duration_ns") or 0),
    }


def session_files(root: Path) -> dict[tuple[int, int], tuple[str, str, int, int]]:
    """Every file in a rustc session directory under root, keyed by inode.

    rustc starts a compile from the newest finished session of its unit by
    hard-linking that session's files into a new one, and deletes the old
    session afterwards. A file that keeps its inode while moving to a new
    session directory is therefore proof that rustc picked the earlier state
    up. Each value is the session's parent directory (unit and crate), the
    file's path, and its size and modification time, so an inode the
    filesystem recycled for an unrelated file cannot pass for a link.
    """
    found: dict[tuple[int, int], tuple[str, str, int, int]] = {}
    if not root.is_dir():
        return found
    for path in root.rglob("*"):
        parts = path.relative_to(root).parts
        sessions = [index for index, part in enumerate(parts[:-1]) if part.startswith("s-")]
        if not sessions:
            continue
        try:
            status = path.lstat()
        except OSError:
            continue
        if not stat.S_ISREG(status.st_mode):
            continue
        owner = "/".join(parts[: sessions[0]])
        found[(status.st_dev, status.st_ino)] = (
            owner,
            "/".join(parts),
            status.st_size,
            status.st_mtime_ns,
        )
    return found


def reused_session_files(
    before: dict[tuple[int, int], tuple[str, str, int, int]],
    after: dict[tuple[int, int], tuple[str, str, int, int]],
) -> int:
    """Files rustc carried from a session present before the build into a new one."""
    reused = 0
    for inode, (owner, path, size, mtime) in after.items():
        earlier = before.get(inode)
        if earlier is None:
            continue
        earlier_owner, earlier_path, earlier_size, earlier_mtime = earlier
        if (
            earlier_owner == owner
            and earlier_path != path
            and earlier_size == size
            and earlier_mtime == mtime
        ):
            reused += 1
    return reused


def archived_sessions(archive: Path) -> set[str]:
    """Every session directory an incremental archive holds.

    Each is named as it lands under a checkout's state directory:
    `blake3/<unit>/<crate>/<session>`.
    """
    unpack = subprocess.Popen(
        ["zstd", "-d", "-q", "-c", str(archive)], stdout=subprocess.PIPE
    )
    listing = subprocess.run(
        ["tar", "-tf", "-"], stdin=unpack.stdout, text=True, capture_output=True, check=False
    )
    assert unpack.stdout is not None
    unpack.stdout.close()
    if unpack.wait() != 0 or listing.returncode != 0:
        raise RuntimeError(f"could not list {archive}: {listing.stderr.strip()}")
    sessions: set[str] = set()
    for line in listing.stdout.splitlines():
        parts = [part for part in line.split("/") if part not in ("", ".")]
        found = [index for index, part in enumerate(parts[:-1]) if part.startswith("s-")]
        if found:
            sessions.add("/".join(parts[: found[0] + 1]))
    return sessions


def carried_from_lazy_import(
    after: dict[tuple[int, int], tuple[str, str, int, int]],
    imported_sessions: set[str],
    marker_mtime_ns: int,
) -> int:
    """Files a lazy import wrote that rustc then carried into a new session.

    A lazy row has no state before its build, so there is no earlier inode to
    compare with, as `reused_session_files` does. The evidence is instead in
    what the build left. A file older than the marker was written by the
    import, because every compile waits for the marker before starting rustc.
    The import writes only into the sessions the archive names, so such a
    file in any other session was hard-linked there by rustc starting from
    the imported one. A copy would carry a newer time and not count.
    """
    carried = 0
    for _owner, path, _size, mtime in after.values():
        parts = path.split("/")
        session = next(index for index, part in enumerate(parts) if part.startswith("s-"))
        # Without the checkout's directory, as the archive names it.
        if mtime < marker_mtime_ns and "/".join(parts[1 : session + 1]) not in imported_sessions:
            carried += 1
    return carried


def load_average() -> list[float] | None:
    """The machine's 1, 5, and 15 minute load, recorded beside each job."""
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except OSError:
        return None


def runner_store_excludes(tool: str) -> tuple[str, ...]:
    """The top-level entries of a row's store that job A does not save.

    The mbx store's `incremental/` holds the checkout's private rustc state.
    The archive rows carry it in mbx's own archive, `mbx-shared` carries it in
    the cache's results, and `mbx-released` carries none; see RUNNER_PERSISTS.
    Saving the directory as well would hand job B state the row does not claim
    to carry. Other stores are saved whole.
    """
    return ("incremental",) if tool in MBX_TOOLS else ()


def runner_save(
    *,
    tool: str,
    cell: str,
    subject: dict[str, object],
    runner: Runner,
    archives: Path,
    checkout: Path,
    target: Path,
    store: Path,
) -> dict[str, dict[str, object]]:
    """Job A's cache step: pack what this row persists, each item timed."""
    archives.mkdir(parents=True, exist_ok=True)
    saved: dict[str, dict[str, object]] = {}
    for item in RUNNER_PERSISTS[tool]:
        archive = archives / f"{item}.tar.zst"
        if item == "incremental":
            done = runner.mbx_command(
                tool=tool,
                cell=f"{cell}-export",
                subject=subject,
                checkout=checkout,
                target=target,
                store=store,
                # The archive row's setting names the file, so its export is
                # given no path and has to find the setting's.
                args=(
                    ["cache", "export-incremental"]
                    if tool in ARCHIVE_TOOLS
                    else ["cache", "export-incremental", str(archive)]
                ),
                incremental_archive=archive if tool in ARCHIVE_TOOLS else None,
            )
            saved[item] = {
                "archive": archive,
                "save_ns": done["duration_ns"],
                "output": str(done["stdout"]).strip().splitlines(),
            }
        else:
            source = target if item == "target" else store
            if not source.is_dir():
                raise RuntimeError(f"{cell}/{tool}: job A left no {item} at {source} to save")
            exclude = runner_store_excludes(tool) if item == "store" else ()
            saved[item] = {
                "archive": archive,
                "save_ns": pipeline(
                    *pack_commands(source, archive, exclude),
                    log=runner.output / f"{cell}-save-{item}.log",
                ),
            }
        saved[item]["bytes"] = archive.stat().st_size
    return saved


def runner_restore(
    *,
    tool: str,
    cell: str,
    subject: dict[str, object],
    runner: Runner,
    saved: dict[str, dict[str, object]],
    checkout: Path,
    target: Path,
    store: Path,
) -> dict[str, dict[str, object]]:
    """Job B's cache step: unpack each saved item in order, each timed."""
    restored: dict[str, dict[str, object]] = {}
    for item, archive in saved.items():
        path = Path(str(archive["archive"]))
        if item == "incremental" and tool in BUILD_IMPORT_TOOLS:
            # Left where job A saved it for job B's build to import, so
            # whatever the import costs is inside that build's time.
            restored[item] = {"restore_ns": 0, "lazy": True}
        elif item == "incremental":
            # After the store, so the import lands in the cache directory the
            # build will use, as the documented workflow orders it.
            done = runner.mbx_command(
                tool=tool,
                cell=f"{cell}-import",
                subject=subject,
                checkout=checkout,
                target=target,
                store=store,
                args=["cache", "import-incremental", str(path)],
            )
            restored[item] = {
                "restore_ns": done["duration_ns"],
                "output": str(done["stdout"]).strip().splitlines(),
                "import": parse_import(str(done["stdout"])),
            }
        else:
            destination = target if item == "target" else store
            destination.mkdir(parents=True, exist_ok=True)
            restore_ns = pipeline(
                *unpack_commands(path, destination),
                log=runner.output / f"{cell}-restore-{item}.log",
            )
            restored[item] = {
                "restore_ns": restore_ns,
                # Counted after the timing stops; the count is evidence, not
                # part of what a runner waits for.
                "restored_files": count_files(destination),
            }
    return restored


# What the runner scenario keeps from each build beside its timing.
RUNNER_BUILD_FIELDS = (
    "stats",
    "summary",
    "kache_last_build",
    "recompiled",
    "cargo_compiling_lines",
    "wrapped",
    "rustc_wrapper",
    "kache_cache_executables",
)


def runner_build_report(
    tool: str, job_a: dict[str, object], job_b: dict[str, object]
) -> dict[str, object]:
    """What a runner trial keeps from its two builds, beside its timings.

    Job B's RUNNER_BUILD_FIELDS at the top level, where validate_runner reads
    them, job A's under "job_a", and for `mbx-shared` the carried-state counters
    of both builds (shared_state_report). The hosted-runner harness builds its
    trials with this too, so both read the same fields.
    """
    report: dict[str, object] = {
        "job_a": {field: job_a[field] for field in RUNNER_BUILD_FIELDS if field in job_a},
        **{field: job_b[field] for field in RUNNER_BUILD_FIELDS if field in job_b},
    }
    if tool == "mbx-shared":
        report["shared_state"] = shared_state_report(job_b.get("stats"))
        report["job_a_shared_state"] = shared_state_report(job_a.get("stats"))
    return report


def runner_trial(
    tool: str,
    cell: str,
    subject: dict[str, object],
    runner: Runner,
    work: Path,
) -> list[dict[str, object]]:
    """One row through two fresh-runner CI jobs, once per case of the subject.

    Job A builds the parent from nothing and saves. Each job B then starts from
    a wiped checkout, target, and store at the same checkout path, restores the
    saved archives, and builds. Job A is shared by both cases: both follow-up
    jobs restore the same save, which is what two jobs after one push would do,
    and it halves the cold builds the scenario costs.
    """
    if tool not in RUNNER_PERSISTS:
        raise ValueError(f"the runner scenario has no row for {tool}")
    # GitHub runners check out at one fixed path on every run, and rustc's
    # incremental state is only reused at the path it was built at.
    checkout = work / f"checkout-{cell}"
    target = checkout / "target"
    store = work / f"store-{cell}"
    # kache's runtime directory, named as Runner.invocation names it. It holds
    # sockets and session events, which a fresh runner does not have either.
    runtime = work / f"store-{cell}-runtime"
    archives = work / f"archives-{cell}"
    # Where the archive row's job A exports and its job B imports from.
    archive_row = archives / "incremental.tar.zst" if tool in ARCHIVE_TOOLS else None
    build = {
        "tool": tool,
        "subject": subject,
        "checkout": checkout,
        "target": target,
        "store": store,
        "ci_runner": True,
    }

    load_a = load_average()
    clone(subject, str(subject["parent"]), checkout)
    job_a = runner.run(
        cell=f"{cell}-job-a",
        incremental_archive=archive_row,
        **build,  # type: ignore[arg-type]
    )
    saved = runner_save(
        tool=tool,
        cell=f"{cell}-job-a",
        subject=subject,
        runner=runner,
        archives=archives,
        checkout=checkout,
        target=target,
        store=store,
    )

    cases: list[dict[str, object]] = []
    for case, revision in runner_cases(subject):
        for path in (checkout, store, runtime):
            wipe(path, work)
        load_b = load_average()
        clone(subject, str(subject[revision]), checkout)
        restored = runner_restore(
            tool=tool,
            cell=f"{cell}-{case}",
            subject=subject,
            runner=runner,
            saved=saved,
            checkout=checkout,
            target=target,
            store=store,
        )
        before = session_files(store / "incremental")
        incremental_archive = (
            Path(str(saved["incremental"]["archive"])) if tool in BUILD_IMPORT_TOOLS else None
        )
        job_b = runner.run(
            cell=f"{cell}-{case}",
            fresh_target=False,
            incremental_archive=incremental_archive,
            **build,  # type: ignore[arg-type]
        )
        after = session_files(store / "incremental")

        restore_ns = sum(int(item["restore_ns"]) for item in restored.values())  # type: ignore[call-overload]
        archives_report: dict[str, dict[str, object]] = {}
        for item, archive in saved.items():
            archives_report[item] = {
                "bytes": archive["bytes"],
                "save_ns": archive["save_ns"],
                **{key: value for key, value in restored[item].items()},
            }
            if "output" in archive:
                archives_report[item]["save_output"] = archive["output"]
        result: dict[str, object] = {
            "tool": tool,
            "case": case,
            "revision": subject[revision],
            # The headline: what job B waits for between checkout and a
            # finished build.
            "wall_duration_ns": restore_ns + int(job_b["wall_duration_ns"]),  # type: ignore[call-overload]
            "job_a_wall_duration_ns": job_a["wall_duration_ns"],
            "save_duration_ns": sum(int(item["save_ns"]) for item in saved.values()),  # type: ignore[call-overload]
            "archive_bytes": sum(int(item["bytes"]) for item in saved.values()),  # type: ignore[call-overload]
            "restore_duration_ns": restore_ns,
            "job_b_wall_duration_ns": job_b["wall_duration_ns"],
            "archives": archives_report,
            "load_average": {"job_a": load_a, "job_b": load_b},
            "reused_session_files": reused_session_files(before, after),
            # What the row's store holds after job B, top level only, so a
            # store that grew a managed target or other surprise is visible.
            "store_entries": sorted(path.name for path in store.iterdir()) if store.is_dir() else [],
            **runner_build_report(tool, job_a, job_b),
        }
        if tool in BUILD_IMPORT_TOOLS:
            lazy = lazy_import_report(store / "incremental", import_marker(tool))
            result["lazy_import"] = lazy
            # Nothing was there before the build to compare inodes with.
            result["reused_session_files"] = (
                carried_from_lazy_import(
                    after,
                    archived_sessions(Path(str(saved["incremental"]["archive"]))),
                    int(lazy["marker_mtime_ns"]),  # type: ignore[call-overload]
                )
                if lazy["ran"]
                else 0
            )
        elif "incremental" in restored:
            result["import"] = restored["incremental"]["import"]
        cases.append(result)
    return cases


def run_runner_scenario(
    tools: tuple[str, ...],
    subject: dict[str, object],
    runner: Runner,
    work: Path,
    progress: Progress,
    trials: int,
) -> dict[str, object]:
    """Every row of the runner scenario, each case reduced to its median trial.

    Unlike the other scenarios, a failing mbx or Cargo row is recorded rather
    than raised. One pass of this scenario is most of an hour, and one row's
    failure must not throw away the rows that finished; validate() still
    fails the run for it, so a broken harness cannot publish.

    Trials are interleaved: trial 1 of every row, then trial 2 of every row.
    A pass takes long enough for a shared machine's load to drift, and running
    each row's trials in one block would make the row order a hidden factor in
    the comparison. A row that fails or is skipped drops out of later rounds.
    """
    cases = [case for case, _ in runner_cases(subject)]
    by_case: dict[str, list[dict[str, object]]] = {case: [] for case in cases}
    notes: list[str] = []
    failed: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    measured: dict[str, list[list[dict[str, object]]]] = {tool: [] for tool in tools}
    active = list(tools)
    for trial in range(1, trials + 1):
        for tool in list(active):
            cell = f"runner-{tool}" if trials == 1 else f"runner-{tool}-{trial}"
            progress.start(cell)
            try:
                measured[tool].append(runner_trial(tool, cell, subject, runner, work))
            except Skipped as skip:
                notes.append(f"{tool}: {skip}")
                skipped.append({"tool": tool, "trial": trial, "reason": str(skip)})
                progress.finish(cell, "skipped")
                active.remove(tool)
            except (RuntimeError, OSError, subprocess.CalledProcessError) as failure:
                failed.append({"tool": tool, "trial": trial, "error": str(failure)})
                notes.append(f"{tool}: {failure}")
                progress.finish(cell, "failed")
                active.remove(tool)
            else:
                progress.finish(cell)
            finally:
                discard(work, cell)
    # All trials or none, as in run_scenario. Rows stay in the order given.
    for tool in tools:
        if len(measured[tool]) == trials:
            for index, case in enumerate(cases):
                by_case[case].append(median_cell([trial[index] for trial in measured[tool]]))

    entry: dict[str, object] = {
        "scenario": "runner",
        "description": SCENARIOS["runner"]["description"],
        "kind": "runner",
        "baseline": SCENARIOS["runner"]["baseline"],
        "cases": cases,
        # Every row asked for, so the summary can show a missing one as
        # missing instead of leaving it out of the table.
        "tools": list(tools),
        "results": [cell for case in cases for cell in by_case[case]],
        "skipped": notes,
        "skipped_rows": skipped,
        "failed": failed,
    }
    return entry


def spread(cell: dict[str, object], field: str) -> tuple[int, int, int] | None:
    """The median, lowest, and highest of one field across a cell's trials.

    Each column of the runner table is reduced on its own, so a save time is
    not reported from whichever trial happened to have the median build. An
    even number of trials takes the lower middle, as median_cell does.
    """
    values = [int(trial[field]) for trial in trials_of(cell) if trial.get(field) is not None]  # type: ignore[call-overload]
    if not values:
        return None
    return statistics.median_low(values), min(values), max(values)


def runner_hits(cell: dict[str, object]) -> int | None:
    """Job B's cache hits as the row's own tool counted them, or None if it has none.

    mbx's build report and kache's last-build summary count different units
    (mbx counts object-cache lookups, kache counts wrapped crates), so the two
    are reported beside each other, not compared.
    """
    if isinstance(cell.get("stats"), dict):
        return hits(cell)
    last = cell.get("kache_last_build")
    if isinstance(last, dict) and isinstance(last.get("summary"), dict):
        return int(last["summary"].get("local_hits") or 0)
    return None


def shared_row_failures(label: str, cell: dict[str, object], trial: dict[str, object]) -> list[str]:
    """Why a trial of the `mbx-shared` row did not exercise carried state.

    Job A has to have packed state. After a commit, job B's missing crates have
    to have started from state the cache carried: a miss that compiled from
    scratch would make the row an ordinary cold compile of those crates.
    Every case but "no-change" builds a commit job A did not, whatever it is
    called: the hosted-runner plans name theirs, such as "next-commit-top".
    """
    failures: list[str] = []
    job_a = trial.get("job_a_shared_state")
    shared = trial.get("shared_state")
    if not isinstance(job_a, dict) or int(job_a.get("shared_state_packed_units") or 0) <= 0:  # type: ignore[union-attr]
        failures.append(f"{label}: job A packed no incremental state")
    if not isinstance(shared, dict):
        failures.append(f"{label}: job B has no stats")
        return failures
    if cell["case"] != "no-change":
        if int(shared.get("misses") or 0) <= 0:
            failures.append(f"{label}: job B missed nothing after a commit")
        if int(shared.get("shared_state_restored_compilations") or 0) <= 0:
            failures.append(f"{label}: no compilation in job B started from carried state")
        if int(shared.get("shared_state_unpacked_bytes") or 0) <= 0:
            failures.append(f"{label}: job B unpacked no carried state")
    return failures


def validate_runner(entry: dict[str, object]) -> list[str]:
    """Reject runner rows that did not exercise what they claim to measure."""
    failures: list[str] = []
    # Every row of this scenario is asked for by name and compared against the
    # others, so a missing one fails the run, kache included. Elsewhere kache
    # is an optional extra; here a table without it would read as complete.
    for failed in entry.get("failed", []):  # type: ignore[union-attr]
        failures.append(
            f"runner: {failed['tool']} failed in trial {failed['trial']}: {failed['error']}"
        )
    for skipped in entry.get("skipped_rows", []):  # type: ignore[union-attr]
        failures.append(
            f"runner: {skipped['tool']} was not measured (trial {skipped['trial']}): "
            f"{skipped['reason']}"
        )
    for cell in entry["results"]:  # type: ignore[index]
        tool = str(cell["tool"])
        label = f"runner/{cell['case']}: {tool}"
        for trial in trials_of(cell):
            archives = trial.get("archives") or {}
            if tool in ("cargo", "cargo-target") and trial.get("rustc_wrapper"):
                failures.append(f"{label} ran with RUSTC_WRAPPER set, so it is not plain Cargo")
            if tool == "cargo" and archives:
                failures.append(f"{label} carried state into job B, so it is not the baseline")
            for item in RUNNER_PERSISTS.get(tool, ()):
                if int((archives.get(item) or {}).get("bytes") or 0) <= 0:  # type: ignore[union-attr]
                    failures.append(f"{label} saved no {item}, so job B restored nothing")
            if tool == "cargo-target" and int(
                (archives.get("target") or {}).get("restored_files") or 0  # type: ignore[union-attr]
            ) <= 0:
                failures.append(f"{label} restored no target directory before job B")
            if tool in KACHE_TOOLS:
                last = trial.get("kache_last_build") or {}
                summary = last.get("summary") if isinstance(last, dict) else None
                if not isinstance(summary, dict) or int(summary.get("local_hits") or 0) <= 0:
                    failures.append(f"{label} restored nothing from its store in job B")
                expected = "1" if tool == "kache-executables" else "0"
                if trial.get("kache_cache_executables") != expected:
                    failures.append(
                        f"{label} ran with KACHE_CACHE_EXECUTABLES="
                        f"{trial.get('kache_cache_executables')}, not {expected}"
                    )
            if tool == "mbx-shared":
                failures += shared_row_failures(label, cell, trial)
            if tool in (
                "mbx",
                "mbx-released",
                "mbx-publish",
                "mbx-shared",
                *BUILD_IMPORT_TOOLS,
            ) and hits(
                trial
            ) <= 0:
                failures.append(f"{label} restored nothing from its store in job B")
            if tool in ("mbx", "mbx-publish"):
                imported = trial.get("import") or {}
                stats = trial.get("stats") if isinstance(trial.get("stats"), dict) else {}
                if int(imported.get("restored_units") or 0) <= 0:  # type: ignore[union-attr]
                    failures.append(f"{label} imported no incremental units")
                # With nothing changed, the publish row's goal is a job B that
                # restores every unit, so it is not required to compile any.
                full_hit_expected = tool == "mbx-publish" and cell["case"] == "no-change"
                if not full_hit_expected:
                    if int(stats.get("incremental_compilations") or 0) <= 0:  # type: ignore[union-attr]
                        failures.append(f"{label} kept no incremental state in job B")
                    if int(trial.get("reused_session_files") or 0) <= 0:
                        failures.append(
                            f"{label}: rustc started no session from the imported state"
                        )
            if tool in BUILD_IMPORT_TOOLS:
                lazy = trial.get("lazy_import") or {}
                stats = trial.get("stats") if isinstance(trial.get("stats"), dict) else {}
                compiled = int(stats.get("incremental_compilations") or 0)  # type: ignore[union-attr]
                # A job B that restored every unit compiles nothing with
                # private state, and then rightly imports nothing.
                if (
                    tool in LAZY_IMPORT_TOOLS
                    and compiled > 0
                    and lazy.get("outcome") != "imported"  # type: ignore[union-attr]
                ):
                    failures.append(
                        f"{label} compiled with private state, but its lazy import "
                        f"did not import ({lazy.get('outcome') or 'no marker'})"  # type: ignore[union-attr]
                    )
                if cell["case"] != "no-change":
                    if compiled <= 0:
                        failures.append(f"{label} kept no incremental state in job B")
                    elif int(trial.get("reused_session_files") or 0) <= 0:
                        failures.append(
                            f"{label}: rustc started no session from the imported state"
                        )
                if tool in ARCHIVE_TOOLS:
                    # The session imports when the build starts, whether or
                    # not anything compiles, so every job B leaves a marker.
                    if not lazy.get("ran"):  # type: ignore[union-attr]
                        failures.append(
                            f"{label}: the build left no {ARCHIVE_IMPORT_MARKER}, "
                            "so nothing imported the archive"
                        )
                    elif lazy.get("outcome") != "imported":  # type: ignore[union-attr]
                        failures.append(
                            f"{label}: the session's import did not import "
                            f"({lazy.get('outcome')})"  # type: ignore[union-attr]
                        )
                    if lazy.get("ran") and lazy.get("importer") != "session":  # type: ignore[union-attr]
                        failures.append(
                            f"{label}: a compile ran the import, not the session "
                            f"({lazy.get('importer')})"  # type: ignore[union-attr]
                        )
                if tool in BACKGROUND_IMPORT_TOOLS:
                    # The session imports whether or not anything compiles.
                    if compiled <= 0 and lazy.get("outcome") != "imported":  # type: ignore[union-attr]
                        failures.append(
                            f"{label}: the session's import did not import "
                            f"({lazy.get('outcome') or 'no marker'})"  # type: ignore[union-attr]
                        )
                    # A compile reaching the lock first means the background
                    # start did not win, and the row measured the lazy one.
                    if lazy.get("ran") and lazy.get("importer") != "session":  # type: ignore[union-attr]
                        failures.append(
                            f"{label}: a compile ran the import, not the session "
                            f"({lazy.get('importer')})"  # type: ignore[union-attr]
                        )
    return failures


def kache_passthroughs(trial: dict[str, object]) -> str:
    """kache's passthrough count for job B, or an empty cell for other rows."""
    last = trial.get("kache_last_build")
    if isinstance(last, dict) and isinstance(last.get("summary"), dict):
        value = last["summary"].get("passthroughs")
        return "" if value is None else str(value)
    return ""


def runner_trial_rows(entry: dict[str, object]) -> list[list[str]]:
    """One tab-separated row per runner trial, with a header, for review."""
    header = [
        "case",
        "tool",
        "trial",
        "load_1m_job_a",
        "load_1m_job_b",
        "job_a_build_s",
        "save_s",
        "archive_bytes",
        "archives",
        "restore_s",
        "job_b_build_s",
        "restore_plus_build_s",
        "hits",
        "misses",
        "incremental_compilations",
        "imported_units",
        # The lazy row's import, run inside job B's build when it ran at all.
        "lazy_import",
        "lazy_outcome",
        "lazy_importer",
        "lazy_restored_units",
        "lazy_restored_bytes",
        "lazy_skipped_units",
        "lazy_import_s",
        "reused_session_files",
        "cargo_compiling_lines",
        # The `mbx-shared` row's carried state: job B's stats, then what job A
        # packed.
        "shared_restored_compilations",
        "shared_fetched_bytes",
        "shared_unpacked_bytes",
        "shared_unpack_s",
        "shared_packed_units",
        "shared_packed_bytes",
        "shared_pack_s",
        "job_a_shared_packed_units",
        "job_a_shared_packed_bytes",
        "job_a_shared_pack_s",
        # kache's count of rustc calls it passed through uncached, which is
        # where KACHE_CACHE_EXECUTABLES shows up.
        "kache_passthroughs",
    ]
    rows = [header]
    for cell in entry["results"]:  # type: ignore[index]
        for number, trial in enumerate(trials_of(cell), start=1):
            load = trial.get("load_average") or {}
            stats = trial.get("stats") if isinstance(trial.get("stats"), dict) else None

            def first(which: str) -> str:
                values = load.get(which)  # type: ignore[union-attr]
                return f"{values[0]:.2f}" if values else ""

            def seconds(field: str) -> str:
                value = trial.get(field)
                return f"{int(value) / 1e9:.2f}" if value is not None else ""  # type: ignore[call-overload]

            archives = trial.get("archives") or {}
            shared = trial.get("shared_state")
            shared_a = trial.get("job_a_shared_state")

            def shared_cell(report: object, field: str, nanoseconds: bool = False) -> str:
                if not isinstance(report, dict) or field not in report:
                    return ""
                value = report[field]
                return f"{int(value) / 1e9:.3f}" if nanoseconds else str(value)  # type: ignore[call-overload]

            lazy = trial.get("lazy_import")
            if isinstance(lazy, dict):
                ran = bool(lazy.get("ran"))
                lazy_cells = [
                    "yes" if ran else "no",
                    str(lazy.get("outcome") or "") if ran else "",
                    str(lazy.get("importer") or "") if ran else "",
                    *(
                        str(lazy.get(field, "")) if ran else ""
                        for field in ("restored_units", "restored_bytes", "skipped_units")
                    ),
                    f"{int(lazy.get('duration_ns') or 0) / 1e9:.2f}" if ran else "",
                ]
            else:
                lazy_cells = [""] * 7
            rows.append(
                [
                    str(cell["case"]),
                    str(cell["tool"]),
                    str(number),
                    first("job_a"),
                    first("job_b"),
                    seconds("job_a_wall_duration_ns"),
                    seconds("save_duration_ns"),
                    str(trial.get("archive_bytes", "")),
                    ";".join(
                        f"{item}={details['bytes']}"  # type: ignore[index]
                        for item, details in archives.items()  # type: ignore[union-attr]
                    ),
                    seconds("restore_duration_ns"),
                    seconds("job_b_wall_duration_ns"),
                    seconds("wall_duration_ns"),
                    "" if runner_hits(trial) is None else str(runner_hits(trial)),
                    str(stats.get("misses", "")) if stats else "",
                    str(stats.get("incremental_compilations", "")) if stats else "",
                    str((trial.get("import") or {}).get("restored_units", "")),  # type: ignore[union-attr]
                    *lazy_cells,
                    str(trial.get("reused_session_files", "")),
                    str(trial.get("cargo_compiling_lines", "")),
                    shared_cell(shared, "shared_state_restored_compilations"),
                    shared_cell(shared, "shared_state_fetched_bytes"),
                    shared_cell(shared, "shared_state_unpacked_bytes"),
                    shared_cell(shared, "shared_state_unpack_duration_ns", True),
                    shared_cell(shared, "shared_state_packed_units"),
                    shared_cell(shared, "shared_state_packed_bytes"),
                    shared_cell(shared, "shared_state_pack_duration_ns", True),
                    shared_cell(shared_a, "shared_state_packed_units"),
                    shared_cell(shared_a, "shared_state_packed_bytes"),
                    shared_cell(shared_a, "shared_state_pack_duration_ns", True),
                    kache_passthroughs(trial),
                ]
            )
    return rows


def one_trial(
    scenario: str,
    tool: str,
    cell: str,
    subject: dict[str, object],
    runner: Runner,
    work: Path,
) -> dict[str, object]:
    """Run one tool through one scenario once, in a store and checkout of its own.

    Trials share nothing. A second trial that started from the first one's
    store would be measuring a different scenario than the first, which is the
    one thing a repeated measurement must not do.
    """
    store = work / f"store-{cell}"
    target = work / f"target-{cell}"

    if scenario == "warm":
        checkout = work / f"checkout-{cell}"
        clone(subject, str(subject["child"]), checkout)
        seed = runner.run(
            tool=tool,
            cell=f"{cell}-seed",
            subject=subject,
            checkout=checkout,
            target=target,
            store=store,
        )
        measured = runner.run(
            tool=tool,
            cell=cell,
            subject=subject,
            checkout=checkout,
            target=target,
            store=store,
        )
        # The seed is this tool's own cold build in the same checkout. Its
        # timing is what the warm gate compares against.
        measured["seed_wall_duration_ns"] = seed["wall_duration_ns"]
        return measured

    if scenario == "worktree":
        first = work / f"checkout-{cell}-first"
        second = work / f"checkout-{cell}-second"
        revision = str(subject["child"])
        clone(subject, revision, first)
        try:
            seed = runner.run(
                tool=tool,
                cell=f"{cell}-seed",
                subject=subject,
                checkout=first,
                target=first / "target",
                store=store,
                default_target=True,
                keep_daemon=True,
            )
            worktree(first, revision, second)
            measured = runner.run(
                tool=tool,
                cell=cell,
                subject=subject,
                checkout=second,
                target=second / "target",
                store=store,
                default_target=True,
                keep_daemon=True,
            )
            measured["seed_wall_duration_ns"] = seed["wall_duration_ns"]
            return measured
        finally:
            if tool == "kache":
                runner.stop_kache(subject=subject, checkout=first, store=store)

    if scenario == "commit":
        checkout = work / f"checkout-{cell}"
        if tool != "cargo":
            clone(subject, str(subject["parent"]), checkout)
            runner.run(
                tool=tool,
                cell=f"{cell}-seed",
                subject=subject,
                checkout=checkout,
                target=target,
                store=store,
            )
            git("checkout", "--detach", str(subject["child"]), cwd=checkout)
        else:
            # cargo has no store to seed and its target is wiped before every
            # run, so seeding it would only measure a cold build twice. The
            # baseline for this scenario is a cold build.
            clone(subject, str(subject["child"]), checkout)
        return runner.run(
            tool=tool,
            cell=cell,
            subject=subject,
            checkout=checkout,
            target=target,
            store=store,
        )

    if scenario == "edit":
        checkout = work / f"checkout-{cell}"
        clone(subject, str(subject["child"]), checkout)
        # The seed leaves its target in place: a developer edits inside the
        # tree they just built, and the rebuild races that incremental state.
        runner.run(
            tool=tool,
            cell=f"{cell}-seed",
            subject=subject,
            checkout=checkout,
            target=target,
            store=store,
            local=True,
        )
        # One edit is thrown away before the timed one, because the tools do
        # not arrive at a first edit in the same state. cargo's seed already
        # wrote its incremental state, so its first edit is a steady-state
        # edit. mbx overrides CARGO_INCREMENTAL to 0 and gives an edited crate
        # private incremental state instead, which the first edit has to build
        # from nothing. Timing that one compares cargo's second rebuild with
        # mbx's first, and reports a setup cost paid once as though it were the
        # loop. Measured on hk: mbx 7.5s for the first edit and 2.3s for every
        # one after it, against 2.1s flat for cargo.
        touch_source(subject, checkout, "warmup")
        warmup = runner.run(
            tool=tool,
            cell=f"{cell}-warmup",
            subject=subject,
            checkout=checkout,
            target=target,
            store=store,
            local=True,
            fresh_target=False,
        )
        touch_source(subject, checkout, "timed")
        measured = runner.run(
            tool=tool,
            cell=cell,
            subject=subject,
            checkout=checkout,
            target=target,
            store=store,
            local=True,
            fresh_target=False,
        )
        # Published rather than dropped. A first edit after a fresh build is a
        # real thing a developer waits for, and hiding what the warm loop cost
        # to set up would be its own kind of dishonesty.
        measured["warmup_wall_duration_ns"] = warmup["wall_duration_ns"]
        return measured

    if scenario == "contention":
        checkout = work / f"checkout-{cell}"
        clone(subject, str(subject["child"]), checkout)
        return runner.run_batch(
            tool=tool,
            cell=cell,
            subject=subject,
            checkout=checkout,
            work=work,
            store=store,
            permits=contention_permits(),
        )

    raise ValueError(f"unknown scenario {scenario}")


def discard(work: Path, cell: str) -> None:
    """Drop one cell's checkouts, targets, and store once it has been measured.

    Every scenario used to hold its scratch trees until the whole run ended,
    which was affordable while each tool ran a scenario once. Repeating them
    multiplies it, and the edit scenario keeps a target with incremental state
    in it, which is the largest tree the benchmark produces. Nothing after the
    trial reads any of it: the statistics report and the build logs are
    written under --output, which is not this directory.
    """
    for path in work.iterdir():
        if path.name.endswith(f"-{cell}") or f"-{cell}-" in path.name:
            shutil.rmtree(path, ignore_errors=True)


def median_cell(cells: list[dict[str, object]]) -> dict[str, object]:
    """One tool's trials reduced to the middle one, with all of them kept.

    The middle trial rather than an averaged number, so the statistics
    published beside a timing come from the build that actually produced it.
    An even number of trials takes the lower middle. Every trial's timing is
    carried through to the published file: the spread is what tells a reader
    which differences on the page are real, and it is not the benchmark's
    place to hide it.
    """
    ordered = sorted(cells, key=lambda cell: int(cell["wall_duration_ns"]))
    chosen = dict(ordered[(len(ordered) - 1) // 2])
    chosen["trials"] = len(cells)
    chosen["wall_durations_ns"] = [int(cell["wall_duration_ns"]) for cell in cells]
    # Every trial is kept for the gates, which have to see all of them: a
    # trial that restored nothing, or compiled nothing, or ran the baseline
    # under a wrapper, is invisible in the median's own metadata and still
    # sets the spread the page reads a result against. Stripped before
    # publishing.
    chosen["trial_cells"] = cells
    return chosen


def trials_of(cell: dict[str, object]) -> list[dict[str, object]]:
    """Every trial behind a cell, or the cell itself before it was reduced."""
    kept = cell.get("trial_cells")
    if isinstance(kept, list) and kept:
        return kept  # type: ignore[return-value]
    return [cell]


def run_scenario(
    scenario: str,
    tools: tuple[str, ...],
    subject: dict[str, object],
    runner: Runner,
    work: Path,
    progress: Progress,
    trials: int = 1,
) -> dict[str, object]:
    """Run every tool through one scenario, repeating the ones worth repeating."""
    repeats = trials if SCENARIOS[scenario].get("repeatable") else 1
    results: list[dict[str, object]] = []
    notes: list[str] = []
    for tool in tools:
        measured: list[dict[str, object]] = []
        for trial in range(1, repeats + 1):
            cell = f"{scenario}-{tool}" if repeats == 1 else f"{scenario}-{tool}-{trial}"
            progress.start(cell)
            try:
                measured.append(one_trial(scenario, tool, cell, subject, runner, work))
            except Skipped as skip:
                notes.append(f"{tool}: {skip}")
                progress.finish(cell, "skipped")
                break
            except RuntimeError as failure:
                # A tool we do not own failing is reported as unmeasured, the
                # same as one that was not installed. mbx and the cargo
                # baseline still fail the run: a broken harness must not look
                # like a competitor's limitation.
                if tool in MBX_TOOLS or tool == "cargo":
                    raise
                notes.append(f"{tool}: {failure}")
                progress.finish(cell, "failed")
                break
            else:
                progress.finish(cell)
            finally:
                # Whatever the trial left goes now, not at the end of the run.
                # A tool that fails late in a big scenario would otherwise
                # hold its target and store for every trial that follows it.
                discard(work, cell)
        # All trials or none: a tool that dropped out partway must not publish
        # a median over the trials that happened to finish.
        if len(measured) == repeats:
            results.append(median_cell(measured))

    entry: dict[str, object] = {
        "scenario": scenario,
        "description": SCENARIOS[scenario]["description"],
        "kind": SCENARIOS[scenario].get("kind", "build"),
        "results": results,
        "skipped": notes,
    }
    if "baseline" in SCENARIOS[scenario]:
        entry["baseline"] = SCENARIOS[scenario]["baseline"]
    return entry


def contention_permits() -> int:
    """Permits the scheduled cell is given: what an unconfigured machine gets.

    The scenario is about the default anyone would actually run under, so this
    is the CPU count rather than a number chosen to make the bound look tight.
    """
    try:
        # Python 3.12's os.cpu_count() reports the host total inside a cpuset.
        # Affinity is the set this benchmark process can actually schedule on.
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def validate(scenarios: list[dict[str, object]]) -> list[str]:
    """Reject a run whose numbers cannot mean what the site would say they do.

    A benchmark that quietly measured nothing is worse than one that failed,
    because its numbers still render.
    """
    failures: list[str] = []
    by_name = {entry["scenario"]: entry for entry in scenarios}

    warm = by_name.get("warm")
    if warm:
        for cell in warm["results"]:  # type: ignore[index]
            for trial in trials_of(cell):
                if cell["tool"] == "mbx" and (hits(trial) <= 0 or restored_files(trial) <= 0):
                    failures.append(
                        "warm: mbx restored nothing, so the timing is not a cache result"
                    )
                # Against the build that seeded it: same tool, same checkout,
                # same trial, empty store.
                seed = trial.get("seed_wall_duration_ns")
                if seed is not None and int(trial["wall_duration_ns"]) >= int(seed):
                    failures.append(
                        f"warm: {cell['tool']} was no faster than the cold build that seeded it"
                    )

    worktree = by_name.get("worktree")
    if worktree:
        for cell in worktree["results"]:  # type: ignore[index]
            for trial in trials_of(cell):
                if cell["tool"] == "mbx" and not trial.get("stats"):
                    failures.append(
                        "worktree: mbx produced no stats, so reuse cannot be assessed"
                    )

    edit = by_name.get("edit")
    if edit:
        # A rebuild that compiled nothing means the edit never reached the
        # compiler, not that the tool rebuilt quickly.
        for cell in edit["results"]:  # type: ignore[index]
            if any(not trial.get("recompiled") for trial in trials_of(cell)):
                failures.append(
                    f"edit: {cell['tool']} rebuilt without compiling anything, so the "
                    "edit never reached the compiler"
                )

    runner = by_name.get("runner")
    if runner:
        failures += validate_runner(runner)

    for entry in scenarios:
        for cell in entry["results"]:  # type: ignore[index]
            if any(trial.get("wrapped") for trial in trials_of(cell)):
                failures.append(
                    f"{entry['scenario']}: the cargo baseline ran under mbx, so it is "
                    "not the uncached control the scenario compares against"
                )

    contention = by_name.get("contention")
    if contention:
        cells = {cell["tool"]: cell for cell in contention["results"]}  # type: ignore[index]
        scheduled = cells.get("mbx")
        unscheduled = cells.get("mbx-unscheduled")
        # Trial by trial, and paired by trial: a bound that held on the run
        # that happened to be the median says nothing about the two either
        # side of it, and a scheduled batch is only bounded relative to the
        # unscheduled one it ran beside.
        if scheduled is not None:
            for trial in trials_of(scheduled):
                permits = int(trial.get("permits") or 0)
                peak = int(trial.get("peak_compilers") or 0)
                if not trial.get("samples"):
                    failures.append(
                        "contention: the machine was never sampled, so no bound was observed"
                    )
                elif peak <= 0:
                    failures.append(
                        "contention: no compiler was ever seen running, so the sampler "
                        "measured something other than the builds"
                    )
                elif permits and peak > permits:
                    failures.append(
                        f"contention: {peak} compilers ran at once against {permits} "
                        "permits, so the pool did not bound the machine"
                    )
        if scheduled is not None and unscheduled is not None:
            # Without this the scenario could "pass" on a machine too small,
            # or too fast, for the jobs to ever overlap -- and a bound nothing
            # pushed against proves nothing about the bound.
            for scheduled_trial, unscheduled_trial in zip(
                trials_of(scheduled), trials_of(unscheduled)
            ):
                baseline = int(unscheduled_trial.get("peak_compilers") or 0)
                permits = int(scheduled_trial.get("permits") or 0)
                if permits and baseline <= permits:
                    failures.append(
                        f"contention: unscheduled builds peaked at {baseline} compilers, "
                        f"within the {permits} permits, so this run never actually contended"
                    )
    return failures


def trial_range(cell: dict[str, object]) -> str:
    """How far one tool moved between its own runs, for the job summary."""
    durations = cell.get("wall_durations_ns")
    if not isinstance(durations, list) or len(durations) < 2:
        return "1"
    return f"{len(durations)} ({min(durations) / 1e9:.1f}-{max(durations) / 1e9:.1f} s)"


def format_spread(cell: dict[str, object], field: str, unit: str = "s") -> str:
    """A median with its range across trials, for one runner table column."""
    found = spread(cell, field)
    if found is None:
        return "-"
    median, low, high = found
    if unit == "MB":
        scale, digits = 1e6, 1
    else:
        scale, digits = 1e9, 1
    text = f"{median / scale:.{digits}f}"
    if len(trials_of(cell)) > 1:
        text += f" ({low / scale:.{digits}f}-{high / scale:.{digits}f})"
    return f"{text} {unit}"


def summarize_runner(scenario: dict[str, object]) -> list[str]:
    """One table per case: job B's restore plus build first, then its parts."""
    lines: list[str] = []
    for case in scenario.get("cases", []):  # type: ignore[union-attr]
        cells = [cell for cell in scenario["results"] if cell.get("case") == case]  # type: ignore[union-attr]
        lines += [
            f"#### {case}",
            "",
            "| Row | Job B restore + build | Job B build | Restore | Job A build | Save | Archive | Trials | Hits |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for cell in cells:
            found = runner_hits(cell)
            hit = "-" if found is None else str(found)
            lines.append(
                f"| {cell['tool']} | {format_spread(cell, 'wall_duration_ns')} "
                f"| {format_spread(cell, 'job_b_wall_duration_ns')} "
                f"| {format_spread(cell, 'restore_duration_ns')} "
                f"| {format_spread(cell, 'job_a_wall_duration_ns')} "
                f"| {format_spread(cell, 'save_duration_ns')} "
                f"| {format_spread(cell, 'archive_bytes', 'MB')} "
                f"| {len(trials_of(cell))} | {hit} |"
            )
        carried = [
            (cell, number, trial["shared_state"])
            for cell in cells
            for number, trial in enumerate(trials_of(cell), start=1)
            if isinstance(trial.get("shared_state"), dict)
        ]
        if carried:
            lines.append("")
        for cell, number, shared in carried:
            lines.append(
                f"- {cell['tool']} trial {number}: {shared.get('hits')} hits, "
                f"{shared.get('misses')} misses, "
                f"{shared.get('shared_state_restored_compilations')} compilations "
                f"started from carried state, "
                f"{shared.get('shared_state_unpacked_bytes')} bytes unpacked"
            )
        measured = {str(cell["tool"]) for cell in cells}
        failed = {str(item["tool"]) for item in scenario.get("failed", [])}  # type: ignore[union-attr]
        for tool in scenario.get("tools", []):  # type: ignore[union-attr]
            if tool not in measured:
                status = "failed" if tool in failed else "not measured"
                lines.append(f"| {tool} | {status} | - | - | - | - | - | 0 | - |")
        lines.append("")
    for note in scenario["skipped"]:  # type: ignore[union-attr]
        lines.append(f"- not measured: {note}")
    if scenario["skipped"]:
        lines.append("")
    return lines


def summarize(result: dict[str, object]) -> str:
    lines = [
        f"## Real-world benchmark: {result['subject']}",
        "",
        f"{SUBJECTS[str(result['subject'])]['description']}, "
        f"`cargo {' '.join(SUBJECTS[str(result['subject'])]['args'])}`"  # type: ignore[arg-type]
        f" on Rust {result['toolchain']}.",
        "",
    ]
    for scenario in result["scenarios"]:  # type: ignore[index]
        lines += [
            f"### {scenario['scenario']}",
            "",
            f"{scenario['description']}",
            "",
        ]
        if scenario.get("kind") == "runner":
            lines += summarize_runner(scenario)
            continue
        if scenario.get("kind") == "contention":
            lines += [
                "| Tool | Batch wall time | Peak compilers | Lowest free memory | Hits |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
            for cell in scenario["results"]:
                permits = cell.get("permits")
                peak = f"{cell.get('peak_compilers', 0)}"
                if permits:
                    peak += f" / {permits} permits"
                # Zero is a reading, not a missing one: it says the machine
                # ran itself out, which is the whole point of the column.
                available = cell.get("min_available_bytes")
                memory = "-" if available is None else f"{available / 1e9:.1f} GB"
                lines.append(
                    f"| {cell['tool']} | {cell['wall_duration_ns'] / 1e9:.1f} s | {peak} "
                    f"| {memory} | {hits(cell)} |"
                )
            lines.append("")
            for note in scenario["skipped"]:
                lines.append(f"- skipped {note}")
            if scenario["skipped"]:
                lines.append("")
            continue
        if scenario["scenario"] == "worktree":
            lines += [
                "| Tool | Median wall time | Trials | Hits | Misses | Predictions loaded | Restored files |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        else:
            lines += [
                "| Tool | Median wall time | Trials | Hits | Restored files |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        for cell in scenario["results"]:
            stats = cell.get("stats")
            hit = str(hits(cell)) if isinstance(stats, dict) else "-"
            files = str(restored_files(cell)) if isinstance(stats, dict) else "-"
            row = (
                f"| {cell['tool']} | {cell['wall_duration_ns'] / 1e9:.1f} s "
                f"| {trial_range(cell)} | {hit} |"
            )
            if scenario["scenario"] == "worktree":
                misses = str(stats.get("misses", 0)) if isinstance(stats, dict) else "-"
                predictions = (
                    str(stats.get("predictions_loaded", 0))
                    if isinstance(stats, dict)
                    else "-"
                )
                row += f" {misses} | {predictions} |"
            lines.append(f"{row} {files} |")
        lines.append("")
        for note in scenario["skipped"]:
            lines.append(f"- skipped {note}")
        if scenario["skipped"]:
            lines.append("")
    if result["failures"]:
        lines.append("Validity failures:")
        lines += [f"- {failure}" for failure in result["failures"]]
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", default="aube", choices=sorted(SUBJECTS))
    parser.add_argument("--tools", default=",".join(TOOLS))
    parser.add_argument("--scenarios", default="warm,worktree,commit,edit")
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help=(
            "times to repeat each timed scenario; the median trial is published "
            "with every trial's timing beside it (CI uses 3)"
        ),
    )
    parser.add_argument("--mbx", type=Path)
    parser.add_argument(
        "--mbx-released",
        type=Path,
        help=(
            "a released mbx binary for the mbx-released row of the runner "
            "scenario; without it that row is reported as not measured"
        ),
    )
    parser.add_argument(
        "--mbx-prototype",
        type=Path,
        help=(
            "an mbx binary that still has the eager-publish prototype switches, "
            "for the mbx-publish, mbx-publish-lazy, and mbx-publish-background "
            "rows of the runner scenario; without it those rows are left out"
        ),
    )
    parser.add_argument(
        "--kache",
        type=Path,
        help=(
            "the kache binary for the kache rows (default: kache on PATH, or "
            "the binary behind it if that is a mise shim)"
        ),
    )
    parser.add_argument(
        "--parent",
        help=(
            "a full commit hash to build in place of the subject's pinned parent. "
            "Only the runner scenario runs, and without --child only its "
            "no-change case: for a revision nothing follows yet"
        ),
    )
    parser.add_argument(
        "--child",
        help=(
            "with --parent, a full commit hash to build as the next commit, so "
            "the next-commit case runs too"
        ),
    )
    parser.add_argument(
        "--repository",
        help=(
            "a path or URL to clone the subject from in place of its own, for "
            "commits that exist only in a local repository"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--work-dir",
        type=Path,
        help=(
            "directory to create the disposable checkouts, targets, and stores "
            "in (default: the system temporary directory). Separate from TMPDIR, "
            "which the builds inherit: mbx puts sockets there, and a deep TMPDIR "
            "can exceed the socket path limit"
        ),
    )
    parser.add_argument(
        "--write-results",
        type=Path,
        help="rewrite this checked-in results file with the run (the docs site reads it)",
    )
    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be at least 1")

    requested_tools = tuple(name.strip() for name in args.tools.split(",") if name.strip())
    unknown = set(requested_tools) - set(TOOLS)
    if unknown:
        parser.error(f"unknown tools: {', '.join(sorted(unknown))}")
    # Named on purpose, not through the default list: the runner scenario no
    # longer has these rows, and a run that dropped them silently would read
    # as complete.
    if "runner" in args.scenarios.split(",") and args.tools != ",".join(TOOLS):
        for tool in requested_tools:
            if tool in REMOVED_RUNNER_TOOLS:
                parser.error(REMOVED_RUNNER_TOOLS[tool])
    left_out = [tool for tool in requested_tools if tool in PROTOTYPE_TOOLS]
    requested_tools = select_tools(requested_tools, args.mbx_prototype)
    if left_out and not args.mbx_prototype and args.tools != ",".join(TOOLS):
        print(
            f"warning: {', '.join(left_out)} need --mbx-prototype and are left out",
            file=sys.stderr,
        )
    requested_scenarios = tuple(
        name.strip() for name in args.scenarios.split(",") if name.strip()
    )
    unknown = set(requested_scenarios) - set(SCENARIOS)
    if unknown:
        parser.error(f"unknown scenarios: {', '.join(sorted(unknown))}")

    try:
        subject = subject_for_run(
            SUBJECTS[args.subject],
            requested_scenarios,
            args.parent,
            args.child,
            args.repository,
        )
    except ValueError as error:
        parser.error(str(error))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    mbx = args.mbx.resolve() if args.mbx else None
    mbx_released = args.mbx_released.resolve() if args.mbx_released else None
    mbx_prototype = args.mbx_prototype.resolve() if args.mbx_prototype else None
    plan = []
    for name in requested_scenarios:
        tools = tuple(
            tool for tool in requested_tools if tool in SCENARIOS[name]["tools"]  # type: ignore[operator]
        )
        if tools:
            plan.append((name, tools))
    wants_kache = any(tool in KACHE_TOOLS for _, tools in plan for tool in tools)
    kache = None
    kache_unusable = None
    if wants_kache:
        try:
            kache = resolve_kache(args.kache)
        except UnusableKache as error:
            kache_unusable = str(error)
            print(f"warning: {kache_unusable}", file=sys.stderr)
    progress = Progress(
        sum(
            len(tools) * (args.trials if SCENARIOS[name].get("repeatable") else 1)
            for name, tools in plan
        )
    )
    if plan:
        progress.preparing()

    # Checkouts, targets, and stores are large and disposable; only the reports
    # under --output survive the run.
    # ignore_cleanup_errors: the results are computed after this block, so a
    # failure to remove the scratch tree would throw away the whole run. kache
    # runs a daemon per cell that writes into its own runtime directory here,
    # and one still draining while rmtree walks makes the removal fail. The
    # tree is disposable; the measurements are not.
    with tempfile.TemporaryDirectory(
        prefix="mbx-real-world-",
        dir=args.work_dir.resolve() if args.work_dir else None,
        ignore_cleanup_errors=True,
    ) as temporary:
        work = Path(temporary)
        cargo_home = work / "cargo-home"
        cargo_home.mkdir()

        mirror = work / "mirror.git"
        git("clone", "--bare", str(subject["url"]), mirror)
        subject["mirror"] = mirror

        # Fetch the registry once, outside every timed cell, so no build is
        # timed while it downloads crates.
        seed = work / "fetch"
        clone(subject, str(subject["child"] or subject["parent"]), seed)
        runner = Runner(
            output, cargo_home, mbx, mbx_released, kache, kache_unusable, mbx_prototype
        )
        version_environment = runner.base_environment(subject, seed / "target")
        cargo_executable = runner.real_rust_tool("cargo", seed, version_environment)
        rustc_executable = runner.real_rust_tool("rustc", seed, version_environment)
        version_environment["RUSTC"] = rustc_executable
        cargo_version = tool_version(
            cargo_executable, checkout=seed, environment=version_environment
        )
        rustc_version = tool_version(
            rustc_executable, checkout=seed, environment=version_environment
        )
        subprocess.run(
            [cargo_executable, "fetch", "--locked"],
            cwd=seed,
            check=True,
            env=version_environment,
        )

        # Described while the scratch tree still exists, since that is the
        # filesystem every timed build ran on.
        filesystem_described = filesystem(work)

        scenarios = []
        for name, tools in plan:
            if SCENARIOS[name].get("kind") == "runner":
                scenarios.append(
                    run_runner_scenario(tools, subject, runner, work, progress, args.trials)
                )
                continue
            scenarios.append(
                run_scenario(name, tools, subject, runner, work, progress, args.trials)
            )

    failures = validate(scenarios)
    result: dict[str, object] = {
        # 2 added per-trial timings and named the published timing a median.
        "schema": 2,
        "subject": args.subject,
        "revision": subject["child"] or subject["parent"],
        # Present only when the run cloned something other than the subject's
        # own repository, so its revisions are not looked for upstream.
        **({"repository": args.repository} if args.repository else {}),
        "toolchain": rust_release(rustc_version) or subject.get("toolchain"),
        "platform": platform.platform(),
        "runner": os.environ.get("RUNNER_NAME") or os.environ.get("HOSTNAME") or "local",
        "filesystem": filesystem_described,
        "workflow_run": os.environ.get("GITHUB_RUN_ID"),
        "commit": os.environ.get("GITHUB_SHA"),
        "versions": {
            # Bare version, no leading program name: CI compares this against
            # `cargo metadata` to decide whether the published numbers are
            # older than the mbx on main.
            "mbx": (
                subprocess.check_output([str(mbx), "--version"], text=True).strip().split()[-1]
                if mbx
                else None
            ),
            "mbx_released": (
                subprocess.check_output([str(mbx_released), "--version"], text=True)
                .strip()
                .split()[-1]
                if mbx_released
                else None
            ),
            "mbx_prototype": (
                subprocess.check_output([str(mbx_prototype), "--version"], text=True)
                .strip()
                .split()[-1]
                if mbx_prototype
                else None
            ),
            "cargo": cargo_version,
            "rustc": rustc_version,
            "kache": tool_version(str(kache)) if kache else tool_version("kache"),
            "kache_binary": str(kache) if kache else None,
        },
        # Which binary each mbx row of the run used, so a result says what it
        # measured even when rows ran different builds.
        "binaries": row_binaries(
            runner, tuple(dict.fromkeys(tool for _, tools in plan for tool in tools))
        ),
        "passed": not failures,
        "failures": failures,
        "scenarios": scenarios,
    }

    (output / "real-world.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    markdown = summarize(result)
    (output / "real-world.md").write_text(markdown, encoding="utf-8")
    for entry in scenarios:
        if entry.get("kind") == "runner":
            # Every trial on its own line, with the load beside it: the
            # summary reduces trials, and this is what it reduced.
            (output / "runner-trials.tsv").write_text(
                "".join("\t".join(row) + "\n" for row in runner_trial_rows(entry)),
                encoding="utf-8",
            )
    print(markdown)

    if args.write_results:
        args.write_results.parent.mkdir(parents=True, exist_ok=True)
        args.write_results.write_text(
            json.dumps(publishable(result), indent=2) + "\n", encoding="utf-8"
        )

    for failure in failures:
        print(f"benchmark failed: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
