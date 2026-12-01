"""Job A and job B of the runner scenario, run as two real GitHub Actions jobs.

Usage:
  hosted.py plan <plan.json>
  hosted.py cache-paths --row R --checkout DIR --bench DIR
  hosted.py fetch --subject S --checkout DIR --bench DIR [--plan P --trial N --marker FILE]
  hosted.py trial-options --plan <plan.json> --row R --trial N
  hosted.py seed-options --plan <plan.json> --row R --seed-trial N
  hosted.py job-a --row R --subject S --checkout DIR --bench DIR <binaries> --out FILE
                  [--seed-trial N --saved true|false] ...
  hosted.py job-b --row R --case C --trial N --subject S --checkout DIR --bench DIR
                  <binaries> --started-ns NS --restored-ns NS --out FILE ...
      (<binaries> is --mbx BIN --mbx-released BIN --kache BIN; both jobs take
      --plan <plan.json>, for the plan's "environment", and for an action row
      --cache-hit, and job A --save-eligible and --save-reason: the action
      step's outputs)
                  [--warm-map pages.json --warm-out FILE] [--restore-dir DIR]
  hosted.py warm-start --plan <plan.json> --trial N --map pages.json --out FILE
  hosted.py record-failure --out FILE --row R --case C --trial N --reason TEXT

The rows, their environments and their checks come from
benchmarks/real_world.py, which is imported rather than copied:
RUNNER_PERSISTS says what each row keeps, Runner.run builds and reports,
runner_build_report picks what a trial keeps from its two builds, and
validate_runner decides whether a trial measured what its row claims. The only
thing replaced is how state moves between the two jobs: the workflow saves and
restores it with actions/cache instead of tar and zstd on one disk.

Run with `python3 -I`; the module adds its own directory to sys.path and looks
for real_world.py there first, then in the repository's benchmarks/.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# probe.py sits next to this file; `python3 -I` does not put that directory on the path.
sys.path.insert(0, str(HERE))
for candidate in (HERE, HERE.parent.parent / "benchmarks"):
    if (candidate / "real_world.py").is_file():
        sys.path.insert(0, str(candidate))
        break

import real_world as rw  # noqa: E402
import probe  # noqa: E402

# The rows that run the GitHub Action itself, with its default settings, and
# which action each one runs. The workflow names the action, since a `uses:`
# cannot come from a matrix. The action restores and saves its own entry
# (target, Cargo's registry and git checkouts, its tool directory) and puts
# mbx on PATH; the row's builds run that mbx in the environment the action
# exported. "released" is jdx/mr-boxington-action v1.7.5 installing mbx
# 1.32.0; "changed" is the action candidate the workflow pins,
# given the binary under test on PATH, which it uses when `version` is omitted.
# The -objects rows run the same two actions with `github-cache-mode: objects`:
# the entry is mbx's export bundle of its store instead of the target.
#
# "swatinem" is Swatinem/rust-cache v2.9.3 with its defaults, followed by a
# plain Cargo build: no mbx, no kache. Its entry is what that action saves
# (Cargo's registry and git checkouts, ~/.cargo/bin and the target pruned to
# dependencies).
ACTION_ROWS: dict[str, str] = {
    "mbx-action": "released",
    "mbx-action-changed": "changed",
    "mbx-action-objects": "released-objects",
    "mbx-action-changed-objects": "changed-objects",
    "swatinem": "swatinem",
}

# The action rows that run the mbx action and build with the mbx it put on
# PATH. The others build with plain Cargo.
MBX_ACTION_ROWS: tuple[str, ...] = tuple(row for row, action in ACTION_ROWS.items() if action != "swatinem")

# The mbx action rows in objects mode, whose entry is mbx's store, not the target.
OBJECTS_ROWS: tuple[str, ...] = tuple(row for row in MBX_ACTION_ROWS if ACTION_ROWS[row].endswith("-objects"))

# The action rows whose builds are plain Cargo, as the `cargo` row's are.
PLAIN_CARGO_ACTION_ROWS: tuple[str, ...] = tuple(row for row in ACTION_ROWS if row not in MBX_ACTION_ROWS)


def action_source(row: str) -> str:
    """Which mbx an mbx action row runs: "released" or "changed"."""
    return ACTION_ROWS[row].removesuffix("-objects")

# The runner scenario's rows, in its order, without the prototype rows: those
# need a binary with switches the binary under test no longer has. Then the
# action rows, which only the hosted runs have.
ROWS: tuple[str, ...] = (
    *(
        tool
        for tool in rw.SCENARIOS["runner"]["tools"]  # type: ignore[union-attr]
        if tool not in rw.PROTOTYPE_TOOLS
    ),
    *ACTION_ROWS,
)

# Rows with a seed job: every row that keeps something from job A. `cargo`
# keeps nothing, so its job B builds from a fresh checkout with no restore.
SEEDED_ROWS: tuple[str, ...] = tuple(
    row for row in ROWS if row in ACTION_ROWS or rw.RUNNER_PERSISTS[row]
)

# Seeded rows whose entry the workflow saves and restores with actions/cache,
# from the list cache-paths prints.
CACHED_ROWS: tuple[str, ...] = tuple(row for row in SEEDED_ROWS if row not in ACTION_ROWS)

# Fixed names under the bench directory, the same in seed and measure jobs.
STORE = "store"
REPORT_DIR = "report"

# 1 is the earlier harness (variants, archive import, registry in the entry).
SCHEMA = 2


def load_plan(path: Path) -> dict[str, object]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    for key in ("subject", "repository", "parent", "cases", "trials", "rows"):
        if key not in plan:
            raise SystemExit(f"{path}: missing {key}")
    for row in plan["rows"]:
        if row in rw.REMOVED_RUNNER_TOOLS:
            raise SystemExit(f"{path}: {rw.REMOVED_RUNNER_TOOLS[row]}")
        if row in rw.PROTOTYPE_TOOLS:
            raise SystemExit(
                f"{path}: {row} is a prototype row; the hosted runs measure the binary "
                "under test and the release, and neither has its switches"
            )
        if row not in ROWS:
            raise SystemExit(f"{path}: unknown row {row}; the rows are {', '.join(ROWS)}")
    if len(set(plan["rows"])) != len(plan["rows"]):
        raise SystemExit(f"{path}: rows repeat")
    names = [case["name"] for case in plan["cases"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path}: case names repeat")
    for case in plan["cases"]:
        if bool(case.get("revert")) != bool(case.get("expect")):
            raise SystemExit(f"{path}: case {case['name']} needs both revert and expect")
    first_build_trials(plan, path)
    plan_environment(plan, path)
    condition_trials(plan, path)
    restore_options(plan, path)
    seed_plan_options(plan, path)
    plan_runner(plan, path)
    plan_toolchain(plan, path)
    plan_free_disk(plan, path)
    plan_apt_packages(plan, path)
    return plan


# The plan's lists of job B trials that run under another condition than the
# others, in the order the summary shows them.
CONDITION_LISTS = ("prewarm_trials", "warm_restore_trials", "warm_build_trials", "builtin_warm_off_trials")


def condition_trials(plan: dict[str, object], path: Path | str = "plan") -> dict[int, str]:
    """Which list names each trial that is in one. A trial in two lists
    would be measured under neither condition, and a listed trial the plan
    never runs is a list that does not say what the run did."""
    trials = {int(trial) for trial in plan["trials"]}  # type: ignore[union-attr]
    listed: dict[int, str] = {}
    for key in CONDITION_LISTS:
        numbers = plan.get(key, [])
        if not isinstance(numbers, list):
            raise SystemExit(f"{path}: {key} is not a list")
        for number in numbers:
            if isinstance(number, bool) or not isinstance(number, int) or number not in trials:
                raise SystemExit(f"{path}: {key} names {number!r}, which is not one of the trials")
            if number in listed:
                raise SystemExit(f"{path}: trial {number} is in both {listed[number]} and {key}")
            listed[number] = key
    return listed


def first_build_trials(plan: dict[str, object], path: Path | str = "plan") -> int:
    """How many times each seeded row runs job A: the plan's
    "first_build_trials", 1 when it has none. The first saves the row's
    entry; the plan's "first_builds_save" can have others save their own."""
    count = plan.get("first_build_trials", 1)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise SystemExit(f"{path}: first_build_trials is not a positive integer")
    return count


# The plan's options for looking at the restore itself. None of them changes
# what a row does or how it is timed, so they are not condition lists:
#   "no_fetch_trials": job B trials whose measure job skips the pre-timer
#     `cargo fetch`, so the restore and the build bring the crates themselves;
#   "restore_probe": true to sample the machine from the timer's start to the
#     build's, and record the runner's disks before the timer;
#   "restore_experiments": rows whose measure job times taking an archive of
#     the action's entry apart after the build (restorelab.py);
#   "seed_fetch": false for seed jobs that skip `cargo fetch` too, so job A's
#     build downloads only the crates it compiles and the entry holds those,
#     as a workflow that never fetches would leave it. `cargo fetch` brings
#     the crates of every platform in the lockfile.
#   "restore_variants": {"memory": [trials], "dirty": [trials], "keep":
#     [trials], "wide": [trials]}, the trials whose changed action row restores
#     another way: "memory" runs the action step for the restore that downloads
#     the archive into /dev/shm, "dirty" raises the kernel's dirty-page limits
#     before the timer, "keep" runs the action with
#     `raise-dirty-page-limits: false`, so the limits stay at the runner's
#     values, and "wide" sets 20 and 40 percent, which in 8 GiB of memory
#     allow the dirty pages the default 10 and 20 do in a 16 GiB runner's, and
#     runs the action as "keep" does. "notimes" runs the action with
#     `restore-source-times: false`, so every source file keeps the time the
#     checkout gave it. Or a mapping from row name to that form,
#     {"mbx-action-changed": {"keep": [2]}, "swatinem": {"dirty": [3]}}, for
#     variants on more than the changed row (VARIANT_ACTIONS says which).
#     Other trials, and every other row, are "baseline". The summary shows
#     each variant as its own row.
RESTORE_OPTIONS = ("no_fetch_trials", "restore_probe", "restore_experiments", "seed_fetch", "restore_variants")

# The restore variants a plan's "restore_variants" may name, and the name of
# a trial it names in none.
RESTORE_VARIANTS = ("memory", "dirty", "keep", "wide", "notimes")
BASELINE_VARIANT = "baseline"

# Which rows, by their action, can run each variant: "memory", "keep" and
# "notimes" are inputs or commits of the changed action; "dirty" and "wide" are the
# workflow's own sysctl steps, run before Swatinem/rust-cache as well.
VARIANT_ACTIONS: dict[str, tuple[str, ...]] = {
    "memory": ("changed",),
    "dirty": ("changed", "swatinem"),
    "keep": ("changed",),
    "wide": ("changed", "swatinem"),
    "notimes": ("changed",),
}

# The plan's options for the seed jobs (job A):
#   "seed_variants": {"keep": [seed trials]}, the seed trials whose changed
#     action row runs with `raise-dirty-page-limits: false`. Seed trial 1 is
#     the entry every measure job restores and always runs the action as
#     shipped, so it can never be listed.
#   "first_builds_save": true for every extra first build (seed trial > 1)
#     of a changed action row to save its entry under its own key
#     (`...-first<N>-...`), or a list of the seed trials that do; false or
#     absent for none. No measure job restores those entries.
SEED_OPTIONS = ("seed_variants", "first_builds_save")
SEED_VARIANTS = ("keep",)

# The plan's options for the machine the build-mbx, seed and measure jobs run
# on. The plan and report jobs stay on GitHub's runner:
#   "runner": the runner label, GitHub's DEFAULT_RUNNER or a Namespace
#     profile (RUNNER_PROFILE_PREFIX...). mbx is built on the same image the
#     measure jobs run on, since it links against that image's glibc;
#   "toolchain": a Rust version such as "1.100.1" for those jobs to install
#     with rustup and select before any of them reads `rustc -V`. Absent, they
#     use the image's compiler;
#   "free_disk": true for the seed and measure jobs to delete the image's
#     preinstalled SDKs before anything is restored or built, for a subject
#     whose target and store do not fit the runner's free disk. It changes
#     what the row needs from a runner, so a result taken with it says so.
#   "apt_packages": Debian package names for the seed and measure jobs to
#     install before anything is restored or built, for a subject whose
#     build needs a system library the image lacks. Every row gets them.
DEFAULT_RUNNER = "ubuntu-26.04"
RUNNER_PROFILE_PREFIX = "namespace-profile-"
# fullmatch, so a trailing newline does not pass as "$" would let it.
TOOLCHAIN_PATTERN = re.compile(r"\d+\.\d+\.\d+", re.ASCII)
# Debian's rule for a package name. The names reach a shell command line.
APT_PACKAGE_PATTERN = re.compile(r"[a-z0-9][a-z0-9+.-]+", re.ASCII)


def plan_runner(plan: dict[str, object], path: Path | str = "plan") -> str:
    """The plan's "runner", checked: the label the workflow puts in runs-on."""
    runner = plan.get("runner", DEFAULT_RUNNER)
    if not isinstance(runner, str) or not runner:
        raise SystemExit(f"{path}: runner is not a non-empty string")
    if any(character.isspace() or not character.isprintable() for character in runner):
        raise SystemExit(f"{path}: runner {runner!r} has whitespace or a control character")
    if runner != DEFAULT_RUNNER and not runner.startswith(RUNNER_PROFILE_PREFIX):
        raise SystemExit(f"{path}: runner {runner!r} is neither {DEFAULT_RUNNER} nor a {RUNNER_PROFILE_PREFIX}* label")
    return runner


def plan_toolchain(plan: dict[str, object], path: Path | str = "plan") -> str:
    """The plan's "toolchain", checked: a Rust version, or "" for the image's."""
    toolchain = plan.get("toolchain", "")
    if not isinstance(toolchain, str) or (toolchain and not TOOLCHAIN_PATTERN.fullmatch(toolchain)):
        raise SystemExit(f"{path}: toolchain {toolchain!r} is not a Rust version such as 1.100.1")
    return toolchain


def plan_free_disk(plan: dict[str, object], path: Path | str = "plan") -> bool:
    """The plan's "free_disk", checked: whether the jobs free disk first."""
    free_disk = plan.get("free_disk", False)
    if not isinstance(free_disk, bool):
        raise SystemExit(f"{path}: free_disk is not true or false")
    return free_disk


def plan_apt_packages(plan: dict[str, object], path: Path | str = "plan") -> list[str]:
    """The plan's "apt_packages", checked: the packages the jobs install."""
    packages = plan.get("apt_packages", [])
    if not isinstance(packages, list):
        raise SystemExit(f"{path}: apt_packages is not a list")
    for package in packages:
        if not isinstance(package, str) or not APT_PACKAGE_PATTERN.fullmatch(package):
            raise SystemExit(f"{path}: apt_packages has {package!r}, which is not a package name")
    if len(set(packages)) != len(packages):
        raise SystemExit(f"{path}: apt_packages repeat")
    return packages


def _trial_list(
    value: object, label: str, allowed: set[int], path: Path | str, kind: str = "trials"
) -> list[int]:
    if not isinstance(value, list):
        raise SystemExit(f"{path}: {label} is not a list")
    for number in value:
        if isinstance(number, bool) or not isinstance(number, int) or number not in allowed:
            raise SystemExit(f"{path}: {label} names {number!r}, which is not one of the {kind}")
    return list(value)


def _changed_rows(plan: dict[str, object]) -> list[str]:
    return [row for row in plan.get("rows", []) if ACTION_ROWS.get(row) == "changed"]  # type: ignore[union-attr]


def restore_variants_by_row(plan: dict[str, object], path: Path | str = "plan") -> dict[str, dict[int, str]]:
    """The plan's "restore_variants", checked, as {row: {trial: variant}}.

    The plan's form is either one mapping of variants to trials, which
    applies to the changed action rows as it always has, or a mapping of row
    names to that form. A row may only name the variants it can run."""
    trials = {int(trial) for trial in plan["trials"]}  # type: ignore[union-attr]
    variants = plan.get("restore_variants", {})
    if not isinstance(variants, dict):
        raise SystemExit(f"{path}: restore_variants is not an object")
    if all(name in RESTORE_VARIANTS for name in variants):
        per_row = {row: variants for row in _changed_rows(plan)}
        # Checked even without a changed row, as it always was.
        forms = [("restore_variants", variants, None)]
    elif all(name in ROWS for name in variants):
        per_row = dict(variants)
        forms = [(f"restore_variants.{row}", form, row) for row, form in variants.items()]
    else:
        raise SystemExit(
            f"{path}: restore_variants names {sorted(variants)!r}; it maps the variants "
            f"({', '.join(RESTORE_VARIANTS)}) to trials, or rows to such a mapping"
        )
    found: dict[str, dict[int, str]] = {}
    for label, form, row in forms:
        if row is not None and row not in plan["rows"]:  # type: ignore[operator]
            raise SystemExit(f"{path}: {label}: {row} is not one of the rows")
        if not isinstance(form, dict):
            raise SystemExit(f"{path}: {label} is not an object")
        named: dict[int, str] = {}
        for name, numbers in form.items():
            if name not in RESTORE_VARIANTS:
                raise SystemExit(f"{path}: {label} names {name!r}; the variants are {', '.join(RESTORE_VARIANTS)}")
            if row is not None and ACTION_ROWS.get(row) not in VARIANT_ACTIONS[name]:
                raise SystemExit(f"{path}: {label} names {name!r}, which the row {row} cannot run")
            for number in _trial_list(numbers, f"{label}.{name}", trials, path):
                if number in named:
                    raise SystemExit(f"{path}: trial {number} is in both {label}.{named[number]} and .{name}")
                named[number] = name
        if row is not None:
            found[row] = named
    for row, form in per_row.items():
        if row not in found:
            found[row] = {number: name for name, numbers in form.items() for number in numbers}
    return found


def seed_plan_options(plan: dict[str, object], path: Path | str = "plan") -> dict[str, object]:
    """The plan's seed options, checked: "seed_variants" as {seed trial:
    variant} and "first_builds_save" as the sorted seed trials that save
    besides trial 1. Both apply only to the changed action rows."""
    count = first_build_trials(plan, path)
    extra = set(range(2, count + 1))
    variants = plan.get("seed_variants", {})
    if not isinstance(variants, dict):
        raise SystemExit(f"{path}: seed_variants is not an object")
    named: dict[int, str] = {}
    for name, numbers in variants.items():
        if name not in SEED_VARIANTS:
            raise SystemExit(f"{path}: seed_variants names {name!r}; the seed variants are {', '.join(SEED_VARIANTS)}")
        for number in _trial_list(numbers, f"seed_variants.{name}", set(range(1, count + 1)), path, "seed trials"):
            if number == 1:
                raise SystemExit(
                    f"{path}: seed_variants.{name} names seed trial 1, the row's seed, which runs the action as shipped"
                )
            if number in named:
                raise SystemExit(f"{path}: seed trial {number} is in both seed_variants.{named[number]} and .{name}")
            named[number] = name
    saving = plan.get("first_builds_save", False)
    if isinstance(saving, bool):
        saves = sorted(extra) if saving else []
    else:
        for number in saving if isinstance(saving, list) else []:
            if number == 1 and not isinstance(number, bool):
                raise SystemExit(f"{path}: first_builds_save names seed trial 1, which always saves")
        saves = sorted(set(_trial_list(saving, "first_builds_save", extra, path, "extra seed trials")))
    if (named or saves) and not _changed_rows(plan):
        raise SystemExit(f"{path}: seed_variants and first_builds_save apply only to a changed action row, and the plan has none")
    return {"seed_variants": named, "first_builds_save": saves}


def seed_options(plan: dict[str, object], row: str, seed_trial: int) -> dict[str, object]:
    """What one seed job of a row does besides job A: its variant, whether
    its action saves the entry, and whether it records the runner's disks."""
    options = seed_plan_options(plan)
    changed = ACTION_ROWS.get(row) == "changed"
    variant = options["seed_variants"].get(seed_trial, BASELINE_VARIANT) if changed else BASELINE_VARIANT  # type: ignore[union-attr]
    return {
        "variant": variant,
        "save": seed_trial == 1 or (changed and seed_trial in options["first_builds_save"]),  # type: ignore[operator]
        "restore_probe": bool(restore_options(plan)["restore_probe"]),
    }


def restore_options(plan: dict[str, object], path: Path | str = "plan") -> dict[str, object]:
    """The plan's restore options, checked, with their defaults."""
    trials = {int(trial) for trial in plan["trials"]}  # type: ignore[union-attr]
    no_fetch = plan.get("no_fetch_trials", [])
    if not isinstance(no_fetch, list):
        raise SystemExit(f"{path}: no_fetch_trials is not a list")
    for number in no_fetch:
        if isinstance(number, bool) or not isinstance(number, int) or number not in trials:
            raise SystemExit(f"{path}: no_fetch_trials names {number!r}, which is not one of the trials")
    probing = plan.get("restore_probe", False)
    if not isinstance(probing, bool):
        raise SystemExit(f"{path}: restore_probe is not true or false")
    rows = plan.get("restore_experiments", [])
    if not isinstance(rows, list):
        raise SystemExit(f"{path}: restore_experiments is not a list")
    for row in rows:
        if row not in plan["rows"]:  # type: ignore[operator]
            raise SystemExit(f"{path}: restore_experiments names {row!r}, which is not one of the rows")
        if row not in MBX_ACTION_ROWS or row in OBJECTS_ROWS:
            raise SystemExit(f"{path}: restore_experiments names {row!r}; only a target-mode mbx action row saves what it packs")
    seed_fetch = plan.get("seed_fetch", True)
    if not isinstance(seed_fetch, bool):
        raise SystemExit(f"{path}: seed_fetch is not true or false")
    by_row = restore_variants_by_row(plan, path)
    variants: dict = plan.get("restore_variants", {})  # type: ignore[assignment]
    if all(name in RESTORE_VARIANTS for name in variants):
        # Today's form: one mapping, for the changed action rows.
        named = {number: name for name, numbers in variants.items() for number in numbers}
    else:
        changed = _changed_rows(plan)
        named = dict(by_row.get(changed[0], {})) if changed else {}
    return {
        "no_fetch_trials": sorted(no_fetch),
        "restore_probe": probing,
        "restore_experiments": list(rows),
        "seed_fetch": seed_fetch,
        # The changed action row's variants by trial; row_variants has every row's.
        "restore_variants": named,
        "row_variants": by_row,
    }


def uses_restore_options(plan: dict[str, object]) -> bool:
    """Whether the plan sets any restore option; a plan that sets none
    leaves the records as they were."""
    return any(key in plan for key in RESTORE_OPTIONS)


def uses_seed_options(plan: dict[str, object]) -> bool:
    """Whether the plan sets any seed option; a plan that sets none leaves
    the seed records as they were."""
    return any(key in plan for key in SEED_OPTIONS)


def restore_variant(plan: dict[str, object], row: str, trial: int) -> str:
    """How the row's action restores in this trial: the plan's
    "restore_variants" for the row, which only the changed action row in
    target mode and, for "dirty", the swatinem row can have."""
    by_row = restore_options(plan)["row_variants"]
    return by_row.get(row, {}).get(trial, BASELINE_VARIANT)  # type: ignore[union-attr]


def trial_options(plan: dict[str, object], row: str, trial: int) -> dict[str, object]:
    """What the measure job of one row and trial does besides job B."""
    options = restore_options(plan)
    return {
        "fetch": trial not in options["no_fetch_trials"],  # type: ignore[operator]
        "restore_probe": bool(options["restore_probe"]),
        "experiments": row in options["restore_experiments"],  # type: ignore[operator]
        "variant": restore_variant(plan, row, trial),
    }


# A measure job's timeout, and its timeout when it also runs the experiments:
# they stop starting new ones after 12 minutes.
MEASURE_TIMEOUT_MINUTES = 30
EXPERIMENTS_TIMEOUT_MINUTES = 50


# What a plan's "environment" may set: Cargo profile settings. The variables
# that tell the rows apart (MBX_*, KACHE_*, CI, CARGO_INCREMENTAL) stay the
# harness's.
PLAN_ENVIRONMENT_PREFIX = "CARGO_PROFILE_"


def plan_environment(plan: dict[str, object], path: Path) -> dict[str, str]:
    """The variables the plan adds to every build of the run, job A and job B."""
    environment = plan.get("environment", {})
    if not isinstance(environment, dict):
        raise SystemExit(f"{path}: environment is not an object")
    for key, value in environment.items():
        if not key.startswith(PLAN_ENVIRONMENT_PREFIX) or not isinstance(value, str):
            raise SystemExit(
                f"{path}: environment may only set {PLAN_ENVIRONMENT_PREFIX}* to a string, not {key}"
            )
    return dict(environment)


def apply_plan_environment(plan_path: str) -> dict[str, str]:
    """Put the plan's environment into this process's, which every command
    Runner.invocation builds starts from. Without a plan, nothing is added."""
    if not plan_path:
        return {}
    path = Path(plan_path)
    environment = plan_environment(load_plan(path), path)
    os.environ.update(environment)
    return environment


def plan_outputs(plan: dict[str, object]) -> dict[str, str]:
    """The job outputs the workflow's matrices are built from."""
    rows = [
        {"name": row, "seeded": row in SEEDED_ROWS, "action": ACTION_ROWS.get(row, "")}
        for row in plan["rows"]  # type: ignore[union-attr]
    ]
    seeds = [row for row in rows if row["seeded"]]
    # Job A's trials. Trial 1 saves the row's entry; the others build the
    # same commit on their own runners and save nothing, unless the plan's
    # "first_builds_save" has them save under their own key.
    seed_trials = list(range(1, first_build_trials(plan) + 1))
    cases = [
        {
            "name": case["name"],
            "ref": case["ref"],
            "revert": case.get("revert", ""),
            "expect": case.get("expect", ""),
            # A revert needs the reverted commit and its parent.
            "fetch_depth": 0 if case.get("revert") else 1,
        }
        for case in plan["cases"]  # type: ignore[union-attr]
    ]
    subject = {
        "name": plan["subject"],
        "repository": plan["repository"],
        "parent": plan["parent"],
    }
    compact = {"separators": (",", ":")}
    return {
        "subject": json.dumps(subject, **compact),
        "seeds": json.dumps(seeds, **compact),
        "seed_trials": json.dumps(seed_trials, **compact),
        "rows": json.dumps(rows, **compact),
        "cases": json.dumps(cases, **compact),
        "trials": json.dumps(plan["trials"], **compact),
        "measure_timeout": str(
            EXPERIMENTS_TIMEOUT_MINUTES if plan.get("restore_experiments") else MEASURE_TIMEOUT_MINUTES
        ),
        "runner": plan_runner(plan),
        "toolchain": plan_toolchain(plan),
        "free_disk": "true" if plan_free_disk(plan) else "false",
        "apt_packages": " ".join(plan_apt_packages(plan)),
    }


def kept_paths(row: str, checkout: Path, bench: Path) -> dict[str, Path]:
    """Where each item the row keeps lives, in RUNNER_PERSISTS order.

    The target is the checkout's own, as on the local harness. The store sits
    outside the checkout, so checking the subject out does not touch it.
    """
    places = {"target": checkout / "target", "store": bench / STORE}
    return {item: places[item] for item in rw.RUNNER_PERSISTS[row]}


def cache_paths(row: str, checkout: Path, bench: Path) -> list[str]:
    """The actions/cache path list for a row, one line each.

    The seed's save and the measure job's restore both print it with the same
    arguments: the cache version is a hash of this list, so a different list
    would miss the entry.
    """
    return [str(path) for path in kept_paths(row, checkout, bench).values()]


def row_kept_paths(row: str, checkout: Path, bench: Path) -> dict[str, Path]:
    """What a row's job A leaves and its job B finds restored, by name.

    For an action row, the parts of the action's entry the build depends on:
    the target, and the mbx cache directory when the action exported one
    (MBX_CACHE_DIR, which the changed action sets). The entry also holds
    Cargo's registry, which every job fetches before its timer, and the
    action's tool directory; neither is evidence of a restore.

    An objects-mode row's entry is the export bundle, kept in mbx's store
    (`mbx cache dir`), which `mbx cache import` fills; the target comes back
    from the store during the build, so it is not restored before it. The
    Swatinem row's entry holds the target, pruned to dependencies.
    """
    if row not in ACTION_ROWS:
        return kept_paths(row, checkout, bench)
    if row in OBJECTS_ROWS:
        store = mbx_store_directory()
        return {"mbx-store": Path(store)} if store else {}
    places = {"target": checkout / "target"}
    if row in PLAIN_CARGO_ACTION_ROWS:
        return places
    cache_directory = os.environ.get("MBX_CACHE_DIR")
    if cache_directory:
        places["mbx-cache"] = Path(cache_directory)
    return places


def action_entry_item(row: str) -> str:
    """The row_kept_paths item an action row's entry must have saved and, in
    job B, restored before the build."""
    return "mbx-store" if row in OBJECTS_ROWS else "target"


def mbx_store_directory() -> str:
    """The store the mbx on PATH uses in this environment, as the objects-mode
    action asks for it before naming its bundle; "" without an mbx."""
    mbx = shutil.which("mbx")
    if mbx is None:
        return ""
    try:
        completed = subprocess.run([mbx, "cache", "dir"], text=True, capture_output=True, check=False)
    except OSError:
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def incremental_units(cache_directory: str | None) -> int | None:
    """Units with rustc incremental state under an mbx cache directory.

    mbx keeps a unit's state at incremental/<checkout>/<digest>/<unit>, where
    <digest> names the hash (blake3) and <checkout>/private holds records, not
    state. A unit counts when it holds a directory, which is where rustc puts
    its crate's sessions. None when the action exported no cache directory.
    """
    if not cache_directory:
        return None
    root = Path(cache_directory) / "incremental"
    if not root.is_dir():
        return 0
    return sum(
        1
        for checkout in root.iterdir()
        if checkout.is_dir() and not checkout.name.startswith(".")
        for digest in checkout.iterdir()
        if digest.is_dir() and digest.name != "private"
        for unit in digest.iterdir()
        if unit.is_dir() and any(entry.is_dir() for entry in unit.iterdir())
    )


def census_groups(row: str, checkout: Path, bench: Path) -> dict[str, list[Path]]:
    """The places whose page-cache residency a build can depend on."""
    groups: dict[str, list[Path]] = {}
    sysroot: list[Path] = []
    try:
        # The plain process environment: the runner's own is not exposed.
        completed = subprocess.run(
            ["rustc", "--print", "sysroot"], cwd=checkout, text=True, capture_output=True, check=False, timeout=30
        )
        if completed.returncode == 0 and completed.stdout.strip():
            sysroot = [Path(completed.stdout.strip())]
    except (OSError, subprocess.SubprocessError):
        pass
    groups["toolchain"] = sysroot
    cargo_home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    groups["cargo-home"] = [cargo_home / "registry", cargo_home / "bin"]
    try:
        # The checkout's top-level entries, so target/ and .git stay out of it.
        groups["checkout"] = [entry for entry in sorted(checkout.iterdir()) if entry.name not in ("target", ".git")]
    except OSError:
        groups["checkout"] = []
    for label, path in session_roots(row, checkout, bench).items():
        groups[label] = [path]
    return groups


def plan_trials(plan_path: str | None, key: str) -> list[int]:
    """The trials a plan lists under key, none when the plan does not say."""
    if not plan_path:
        return []
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    return [int(trial) for trial in plan.get(key, [])]


# The plan list of trials that run with mbx's own compiler warm turned off,
# and the setting that turns it off.
BUILTIN_WARM_OFF = "builtin_warm_off_trials"
BUILTIN_WARM_ENV = "MBX_COMPILER_WARM"


def compiler_page_maps(store: Path) -> dict[str, int]:
    """The page maps mbx has for its own compiler warm, name to size in bytes.

    mbx keeps them in compiler-pages under its cache directory: the one an
    action exported, else this harness's store. Empty for a row without mbx.
    """
    root = Path(os.environ.get("MBX_CACHE_DIR") or store) / "compiler-pages"
    if not root.is_dir():
        return {}
    return {item.name: item.stat().st_size for item in sorted(root.iterdir()) if item.is_file()}


def prewarm_trials(plan_path: str | None) -> list[int]:
    """The trials of a plan whose job B reads the toolchain through before it
    builds ("prewarm_trials"), none when the plan does not say."""
    return plan_trials(plan_path, "prewarm_trials")


# How long job B waits after its build for a background warm to finish.
WARM_WAIT_S = 120.0
WARM_FIELDS = ("files", "ranges", "bytes", "skipped_files", "seconds", "started_ns", "finished_ns")


def warm_marker(out: Path) -> Path:
    """The file warm-start leaves when it started a warm, which job B reads."""
    return out.with_name(out.name + ".started")


def start_warm(map_path: Path, out: Path) -> subprocess.Popen:
    """Start `probe.py warm` detached and return without waiting for it.

    Its own session, so nothing the step or the build does to its process
    group reaches it, and no stdin; its output goes to a log beside out.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_name(out.name + ".log"), "ab") as log:
        return subprocess.Popen(
            [sys.executable, "-I", str(HERE / "probe.py"), "warm", "--map", str(map_path), "--out", str(out)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def collect_warm(
    when: str, out: Path, start_ns: int, end_ns: int, process: subprocess.Popen | None = None,
    timeout: float = WARM_WAIT_S,
) -> dict[str, object]:
    """What a background warm read and whether it was done by the build's
    start and end, waiting up to timeout for its result. The two "finished"
    flags compare the warm's own finish stamp with the build's, so they do not
    depend on when this looks."""
    deadline = time.monotonic() + timeout
    if process is not None:
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
    while not out.is_file() and time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            break
        time.sleep(0.1)
    if not out.is_file():
        exited = "" if process is None or process.poll() is None else f", it exited {process.returncode}"
        return {"when": when, "failed": f"no result at {out} within {timeout:.0f} s{exited}"}
    try:
        result = json.loads(out.read_text(encoding="utf-8"))
        finished_ns = int(result["finished_ns"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"when": when, "failed": f"unreadable result {out}: {error}"}
    if result.get("error"):
        return {"when": when, "failed": str(result["error"])}
    return {
        "when": when,
        **{field: result.get(field) for field in WARM_FIELDS},
        "finished_before_build_end": finished_ns <= end_ns,
        "finished_before_build_start": finished_ns <= start_ns,
    }


def write_page_map(roots: list[Path], out: Path) -> dict[str, int] | None:
    """Record the toolchain's resident pages to out for job B's warm, and
    say how much it lists; None when it could not be written. A first build
    is worth more than the map, so no failure here reaches job A."""
    try:
        pages = probe.resident_ranges(roots)
        write_json(out, pages)
        return {
            "files": len(pages["files"]),  # type: ignore[arg-type]
            "bytes": int(pages["bytes"]),  # type: ignore[arg-type]
            "resident_bytes": int(pages["resident_bytes"]),  # type: ignore[arg-type]
        }
    except Exception as error:  # noqa: BLE001
        print(f"no page map: {error}")
        return None


def warm_start(args: argparse.Namespace) -> int:
    """Start the warm during the restore, for a trial the plan lists in
    "warm_restore_trials", and return at once: the restore runs next."""
    trial = int(args.trial)
    map_path, out = Path(args.map), Path(args.out)
    if trial not in plan_trials(args.plan, "warm_restore_trials"):
        print(f"no warm: trial {trial} is not in the plan's warm_restore_trials")
        return 0
    if not map_path.is_file():
        print(f"no warm: no page map at {map_path}")
        return 0
    started_ns = time.time_ns()
    start_warm(map_path, out)
    warm_marker(out).write_text(f"{started_ns}\n", encoding="utf-8")
    print(f"warming the pages {map_path} lists in the background into {out}")
    return 0


def probed_build(
    run,
    row: str,
    bench: Path,
    prewarm: bool = False,
    *,
    page_map_out: Path | None = None,
    warm: dict[str, object] | None = None,
    **arguments,
):
    """Call run(**arguments) with the machine sampler going.

    The checkout is the one in the arguments, which run() takes by that name.
    Everything else probed_build takes is keyword-only and named unlike any
    of Runner.run's arguments, and is not passed on to run().

    page_map_out: write the toolchain's resident pages there after the build
    (job A), and say how much in "page_map".

    warm: a background read of a page map, {"when": "restore", "out": path}
    for one warm-start began before the restore, or {"when": "build", "map":
    path, "out": path} to start one here, just before the build's start
    stamp. Its result is "warm" (None without one).

    Returns the result, what the probe saw (for the record), and the build's
    start and end as wall-clock nanoseconds.

    The page-cache census runs before the sampler and the clock start and
    again after the clock stops, so neither is inside start_ns..end_ns. The
    first one is still before end_ns: a caller that measures from an earlier
    stamp up to end_ns has to subtract census_before_s.

    RUSAGE_CHILDREN counts a child once it has been waited for. Runner.run
    waits for the build (subprocess.run), so the delta across the call is the
    build's own user and system seconds, plus anything else the runner waits
    for inside run(). A warm started here is waited for only after that
    delta. The start and end are wall-clock nanoseconds, to be compared with
    file mtimes.
    """
    # Finding the groups (rustc --print sysroot) is part of the before-census.
    checkout: Path = arguments["checkout"]
    census_started = time.perf_counter()
    groups = census_groups(row, checkout, bench)
    census_before = probe.cache_census(groups)
    census_before_s = time.perf_counter() - census_started
    # After the census, so the census still says what was cold, and before
    # the clock, so the build's own time is comparable; the caller adds it.
    prewarmed = probe.read_through(groups["toolchain"]) if prewarm else None
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    sampler = probe.Sampler().start()
    # Not waited for: it reads beside the build, which is the point of it.
    warming: subprocess.Popen | None = None
    warm_failed: str | None = None
    if warm is not None and warm.get("when") == "build":
        try:
            warming = start_warm(Path(warm["map"]), Path(warm["out"]))  # type: ignore[arg-type]
        except OSError as error:
            warm_failed = f"could not start: {error}"
    start_ns = time.time_ns()
    try:
        result = run(**arguments)
    finally:
        end_ns = time.time_ns()
        sampled = sampler.stop()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    # Before the after-census, so that census sees every page the warm
    # read whether it finished during the build or after it; the flags in
    # the record compare the warm's own finish stamp with the build's.
    warmed: dict[str, object] | None = None
    if warm_failed is not None:
        warmed = {"when": "build", "failed": warm_failed}
    elif warm is not None:
        warmed = collect_warm(str(warm["when"]), Path(warm["out"]), start_ns, end_ns, warming)  # type: ignore[arg-type]
    census_started = time.perf_counter()
    census_after = probe.cache_census(groups)
    census_after_s = time.perf_counter() - census_started
    extra = {
        "probe": sampled,
        "build_rusage": {
            "user_s": round(after.ru_utime - before.ru_utime, 3),
            "system_s": round(after.ru_stime - before.ru_stime, 3),
        },
        "cache_census": probe.census_delta(census_before, census_after),
        "census_before_s": round(census_before_s, 3),
        "census_after_s": round(census_after_s, 3),
        "prewarm": prewarmed,
        "warm": warmed,
    }
    if page_map_out is not None:
        # After the after-census, which only asks mincore and reads nothing,
        # so the map is what the build itself brought into memory.
        extra["page_map"] = write_page_map(groups["toolchain"], page_map_out)
    return result, extra, start_ns, end_ns


def session_roots(row: str, checkout: Path, bench: Path) -> dict[str, Path]:
    """Where rustc incremental sessions can be for a row: the Cargo target,
    the bench store (the mbx rows' store), and the mbx cache and store the
    action rows use."""
    roots = {"target": checkout / "target", "store": bench / STORE}
    roots.update(row_kept_paths(row, checkout, bench))
    seen: set[Path] = set()
    unique: dict[str, Path] = {}
    for label, path in roots.items():
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique[label] = path
    return unique


def harness_subject(name: str) -> dict[str, object]:
    """The harness's subject entry, for its build arguments and toolchain."""
    if name not in rw.SUBJECTS:
        raise SystemExit(f"benchmarks/real_world.py has no subject {name}")
    return rw.SUBJECTS[name]


def capture(command: list[str], cwd: Path | None = None) -> str:
    try:
        completed = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    except OSError as error:
        return f"unavailable ({error})"
    return (completed.stdout or completed.stderr).strip()


def tree_size(path: Path) -> dict[str, int]:
    """Regular files under path and their bytes, not counting symlinks."""
    files = size = 0
    if path.is_dir():
        for entry in path.rglob("*"):
            if entry.is_file() and not entry.is_symlink():
                files += 1
                size += entry.lstat().st_size
    return {"files": files, "bytes": size}


def machine(checkout: Path) -> dict[str, object]:
    return {
        "rustc": capture(["rustc", "-V"], cwd=checkout),
        "nproc": os.cpu_count(),
        "kernel": platform.release(),
        "runner_name": os.environ.get("RUNNER_NAME"),
        "image": os.environ.get("ImageOS"),
        "image_version": os.environ.get("ImageVersion"),
    }


def binaries(args: argparse.Namespace) -> dict[str, dict[str, str]]:
    """Every binary a row can run, with its SHA-256 and what it says it is.

    kache-engine is listed beside kache: the kache client starts it from its
    own directory, so it is part of what the kache rows ran.
    """
    named = {"mbx": args.mbx, "mbx-released": args.mbx_released, "kache": args.kache}
    if args.kache:
        named["kache-engine"] = str(Path(args.kache).parent / "kache-engine")
    if getattr(args, "row", None) in MBX_ACTION_ROWS:
        # The mbx the action put on PATH, which the row's builds run.
        named["mbx-on-path"] = shutil.which("mbx") or "mbx (not on PATH)"
    found: dict[str, dict[str, str]] = {}
    for name, value in named.items():
        if not value:
            continue
        path = Path(value)
        if not path.is_file():
            found[name] = {"path": str(path), "sha256": "missing", "version": "missing"}
            continue
        version = "" if name == "kache-engine" else capture([str(path), "--version"])
        found[name] = {
            "path": str(path),
            "sha256": rw.sha256_of(path),
            "version": version.splitlines()[0] if version else "",
        }
    return found


def row_binary(row: str) -> str | None:
    """The entry of binaries() the row's builds run, or None for Cargo."""
    if row in MBX_ACTION_ROWS:
        return "mbx-on-path"
    if row in rw.KACHE_TOOLS:
        return "kache"
    if row == "mbx-released":
        return "mbx-released"
    if row in rw.MBX_TOOLS:
        return "mbx"
    return None


class ActionRunner(rw.Runner):
    """rw.Runner, with the action rows built the way a workflow using the
    action builds: `mbx build --locked` with the mbx the action put on PATH,
    in the environment the action exported.

    The harness's Cargo settings (base_environment: CARGO_HOME, the target,
    CARGO_INCREMENTAL=0, no RUSTC_WRAPPER), CI=true and a stats report are
    added as for every row. Nothing else is: runner_environment would remove
    MBX_SHARED_INCREMENTAL, which the changed action sets, and MBX_CACHE_DIR
    and MBX_SCHEDULER are the action's and mbx's defaults to choose.
    """

    def invocation(self, *, tool: str, cell: str, subject: dict[str, object], checkout: Path, **rest):  # type: ignore[override]
        if tool in PLAIN_CARGO_ACTION_ROWS:
            # Built exactly as the `cargo` row is. Its CARGO_INCREMENTAL=0 is
            # also what Swatinem/rust-cache exports.
            tool = "cargo"
        if tool not in MBX_ACTION_ROWS:
            command, environment = super().invocation(
                tool=tool, cell=cell, subject=subject, checkout=checkout, **rest
            )
            if tool in rw.MBX_TOOLS:
                # A hosted runner has less free disk than gc.min_free_size
                # once a large subject has built, and mbx's background
                # collection then evicts the store this row is about to
                # save. The action turns collection off on hosted runners
                # in objects mode for the same reason, so these rows do too.
                environment["MBX_GC_AUTO"] = "0"
            return command, environment
        environment = self.base_environment(subject, rest["target"])
        environment["RUSTC"] = self.real_rust_tool("rustc", checkout, environment)
        environment["CI"] = "true"
        environment["MBX_STATS_REPORT"] = str(self.output / f"{cell}-stats.json")
        mbx = shutil.which("mbx", path=environment.get("PATH"))
        if mbx is None:
            raise rw.Skipped("the action put no mbx on PATH")
        return [mbx, *subject["args"]], environment  # type: ignore[misc]

    def run(self, *, tool: str, **rest) -> dict[str, object]:  # type: ignore[override]
        """A plain Cargo action row runs as `cargo`, so Runner.run records
        rustc_wrapper and whether an mbx shim answered, and keeps its name."""
        if tool in PLAIN_CARGO_ACTION_ROWS:
            return {**super().run(tool="cargo", **rest), "tool": tool}
        return super().run(tool=tool, **rest)


def action_build_report(runner: rw.Runner, row: str, cell: str, build: dict[str, object]) -> None:
    """What Runner.run reads for an mbx row and not for an action row, which
    is not in rw.MBX_TOOLS: the build's stats report and its last lines."""
    if row not in MBX_ACTION_ROWS:
        return
    report = runner.output / f"{cell}-stats.json"
    if report.is_file():
        build["stats"] = json.loads(report.read_text(encoding="utf-8"))
    log = runner.output / f"{cell}.log"
    if log.is_file():
        build["summary"] = log.read_text(encoding="utf-8").strip().splitlines()[-8:]


def runner_for(args: argparse.Namespace, bench: Path) -> rw.Runner:
    output = bench / REPORT_DIR
    output.mkdir(parents=True, exist_ok=True)
    cargo_home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    kache = rw.resolve_kache(Path(args.kache)) if args.kache else None
    return ActionRunner(
        output=output,
        cargo_home=cargo_home,
        mbx=Path(args.mbx) if args.mbx else None,
        mbx_released=Path(args.mbx_released) if args.mbx_released else None,
        kache=kache,
    )


def write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def fetch(args: argparse.Namespace) -> int:
    """Download the subject's crates before any timer starts.

    The local harness runs the same `cargo fetch --locked` once, untimed, so
    no row's time includes the registry. Run here in every seed and measure
    job, the registry stays out of every cache entry and every timing alike,
    including the `cargo` row's, which restores nothing.

    A measure job given --plan and --trial skips it for a trial the plan
    lists in "no_fetch_trials", so the restore and the build bring the
    crates. --marker is a file left when the fetch ran, which job B reads.
    A seed job given --plan and --seed skips it when the plan's "seed_fetch"
    is false.
    """
    if getattr(args, "plan", "") and getattr(args, "seed", False) is True:
        if not restore_options(load_plan(Path(args.plan)), args.plan)["seed_fetch"]:
            print("no fetch: the plan's seed_fetch is false")
            return 0
    if getattr(args, "plan", "") and getattr(args, "trial", ""):
        trial = int(args.trial)
        if trial in restore_options(load_plan(Path(args.plan)), args.plan)["no_fetch_trials"]:  # type: ignore[operator]
            print(f"no fetch: trial {trial} is in the plan's no_fetch_trials")
            return 0
    checkout = Path(args.checkout)
    subject = harness_subject(args.subject)
    runner = rw.Runner(
        output=Path(args.bench) / REPORT_DIR,
        cargo_home=Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo"),
        mbx=None,
    )
    environment = runner.base_environment(subject, checkout / "target")
    cargo = runner.real_rust_tool("cargo", checkout, environment)
    environment["RUSTC"] = runner.real_rust_tool("rustc", checkout, environment)
    subprocess.run([cargo, "fetch", "--locked"], cwd=checkout, env=environment, check=True)
    if getattr(args, "marker", ""):
        marker = Path(args.marker)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(f"{time.time_ns()}\n", encoding="utf-8")
    return 0


# Files under job B's --restore-dir: the fetch's marker, the sampler's
# result and stop file, and the disk facts.
FETCHED_MARKER = "fetched"
RESTORE_PROBE_FILE = "restore-probe.json"
RESTORE_STOP_FILE = "restore-probe.stop"
RUNNER_DISK_FILE = "runner-disk.json"
RESTORE_PROBE_WAIT_S = 30.0


def collect_restore_probe(directory: Path, timeout: float | None = None) -> dict[str, object]:
    """The sampler's result, waiting up to timeout (RESTORE_PROBE_WAIT_S)
    for it to see the stop file and write; a record of why there is none
    otherwise."""
    timeout = RESTORE_PROBE_WAIT_S if timeout is None else timeout
    out = directory / RESTORE_PROBE_FILE
    deadline = time.monotonic() + timeout
    while not out.is_file() and time.monotonic() < deadline:
        time.sleep(0.1)
    if not out.is_file():
        return {"failed": f"no sampler result at {out} within {timeout:.0f} s"}
    try:
        return json.loads(out.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {"failed": f"unreadable sampler result {out}: {error}"}


def restore_records(plan_path: str, directory: str, row: str, trial: int) -> dict[str, object]:
    """What job B adds to a trial for a plan with restore options: whether
    the crates were fetched before the timer, the restore sample and the
    disk facts. For every plan, the trial's restore variant ("baseline"
    unless the plan's restore_variants names it for this row)."""
    baseline: dict[str, object] = {"restore_variant": BASELINE_VARIANT}
    if not plan_path:
        return baseline
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if not uses_restore_options(plan):
        return baseline
    options = trial_options(plan, row, trial)
    root = Path(directory) if directory else None
    records: dict[str, object] = {
        "restore_variant": options["variant"],
        "fetched_before_timer": bool(root and (root / FETCHED_MARKER).is_file()),
        "fetch_planned": options["fetch"],
    }
    if options["restore_probe"]:
        records["restore_probe"] = (
            collect_restore_probe(root) if root else {"failed": "job B was given no --restore-dir"}
        )
        disk = root / RUNNER_DISK_FILE if root else None
        try:
            records["runner_disk"] = (
                json.loads(disk.read_text(encoding="utf-8")) if disk else {"failed": "no --restore-dir"}
            )
        except (OSError, ValueError) as error:
            records["runner_disk"] = {"failed": f"no disk facts at {disk}: {error}"}
    return records


def action_outputs(args: argparse.Namespace) -> dict[str, str]:
    """The action step's outputs the workflow passed on, for an action row."""
    if args.row not in ACTION_ROWS:
        return {}
    outputs = {"action": ACTION_ROWS[args.row], "cache_hit": args.cache_hit}
    # Swatinem/rust-cache has no output for whether it will save; save-if
    # decides, and the workflow sets it from the seed trial.
    if args.row in MBX_ACTION_ROWS:
        outputs["save_eligible"] = getattr(args, "save_eligible", "")
        outputs["save_reason"] = getattr(args, "save_reason", "")
    return outputs


def swatinem_restore(cache_hit: str, target_files: int) -> str:
    """What Swatinem/rust-cache restored: "exact", "partial" or "miss".

    The action's only output is cache-hit, true for an exact match of its
    full key. It restores a partial match (its restore key: everything but
    the hash of Cargo.toml, Cargo.lock and the toolchain files) without
    saying which key matched, except in its log. A restored target with
    cache-hit false is therefore that partial match; no target is a miss.
    """
    if cache_hit == "true":
        return "exact"
    return "partial" if target_files > 0 else "miss"


def job_a_action_failures(row: str, saved: bool, outputs: dict[str, str], target_files: int) -> list[str]:
    """Why an action row's job A is not a first build that saves when, and
    only when, it is the row's seed.

    A job that fails here skips the action's post step (post-if: success()),
    so a trial that was not meant to save cannot add an entry.
    """
    if row not in ACTION_ROWS:
        return []
    label = f"{row}/job-a"
    failures: list[str] = []
    if outputs.get("cache_hit") != "false":
        failures.append(f"{label}: the action reported cache-hit {outputs.get('cache_hit')!r}, not a miss")
    if target_files > 0:
        failures.append(f"{label}: the action restored {target_files} target files before the first build")
    expected = "true" if saved else "false"
    if row in MBX_ACTION_ROWS and outputs.get("save_eligible") != expected:
        failures.append(
            f"{label}: the action's cache-save-eligible is {outputs.get('save_eligible')!r}, "
            f"expected {expected} ({outputs.get('save_reason')})"
        )
    return failures


def job_a(args: argparse.Namespace) -> int:
    """Build the parent from nothing, then leave exactly what the row keeps.

    --seed-trial 1 is the row's seed, whose entry the measure jobs restore.
    The other trials repeat the same first build on their own runners and
    save nothing (--saved false), so the first build has more than one sample
    without another cache entry, unless the plan's "first_builds_save" has
    them save under their own key, which no measure job restores (--saved
    true; "row_seed" stays false).
    """
    checkout, bench = Path(args.checkout), Path(args.bench)
    row = args.row
    subject = harness_subject(args.subject)
    added = apply_plan_environment(args.plan)
    store = bench / STORE
    out = Path(args.out)
    saved = args.saved == "true"
    seed_trial = int(args.seed_trial)
    seed: dict[str, object] = {
        "kind": "seed",
        "schema": SCHEMA,
        "subject": args.subject,
        "row": row,
        "tool": row,
        "seed_trial": seed_trial,
        "saved": saved,
        "row_seed": seed_trial == 1,
        "keeps": list(row_kept_paths(row, checkout, bench)),
        "revision": capture(["git", "rev-parse", "HEAD"], cwd=checkout),
        "cache_key": args.cache_key,
        "run_attempt": args.run_attempt,
        "plan_environment": added,
        "load_average": rw.load_average(),
        "binaries": binaries(args),
        **machine(checkout),
        "failures": [],
    }
    failures: list[str] = seed["failures"]  # type: ignore[assignment]
    if args.plan:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        if uses_restore_options(plan):
            seed["fetched_before_build"] = bool(restore_options(plan, args.plan)["seed_fetch"])
        if uses_seed_options(plan):
            planned = seed_options(plan, row, seed_trial)
            seed["seed_variant"] = planned["variant"]
            if planned["save"] != saved:
                failures.append(
                    f"{row}/job-a: seed trial {seed_trial} was given --saved {args.saved}, "
                    f"but the plan has it {'save' if planned['save'] else 'save nothing'}"
                )
    disk = out.parent / RUNNER_DISK_FILE
    if disk.is_file():
        # The seed job's "Record the runner's disks", before the build.
        try:
            seed["runner_disk"] = json.loads(disk.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            seed["runner_disk"] = {"failed": f"no disk facts at {disk}: {error}"}
    outputs = action_outputs(args)
    if outputs:
        seed["action"] = outputs
        target_files = tree_size(checkout / "target")["files"]
        failures.extend(job_a_action_failures(row, saved, outputs, target_files))
        failures.extend(binary_failures(row, "job-a", seed))
        if failures:
            write_json(out, seed)
            print("\n".join(failures))
            return 1
    try:
        runner = runner_for(args, bench)
        build, probed, start_ns, end_ns = probed_build(
            runner.run,
            row,
            bench,
            # Beside seed.json, so it travels in the seed artifact.
            page_map_out=out.parent / "pages.json",
            tool=row,
            cell="job-a",
            subject=subject,
            checkout=checkout,
            target=checkout / "target",
            store=store,
            # The action's own target, which it found empty above.
            fresh_target=row not in ACTION_ROWS,
            ci_runner=True,
        )
        seed.update(probed)
        seed["sessions"] = probe.find_sessions(session_roots(row, checkout, bench), start_ns, end_ns)
        action_build_report(runner, row, "job-a", build)
        # What the row does not keep goes before the save: the mbx store's
        # incremental/ (runner_store_excludes). wipe() makes the read-only
        # entries writable. The action rows keep what the action saves.
        if row not in ACTION_ROWS:
            for name in rw.runner_store_excludes(row):
                rw.wipe(store / name, bench)
    except (RuntimeError, OSError, subprocess.CalledProcessError, rw.Skipped) as failure:
        failures.append(f"{row}/job-a: {failure}")
        write_json(out, seed)
        print_logs(bench, "job-a")
        return 1
    seed["job_a_build_ns"] = build["wall_duration_ns"]
    # Job A's half of the trial's build report (runner_build_report).
    seed["build"] = {field: build[field] for field in rw.RUNNER_BUILD_FIELDS if field in build}
    failures.extend(plain_cargo_failures(row, f"{row}/job-a", build))
    kept: dict[str, dict[str, int]] = {}
    for item, path in row_kept_paths(row, checkout, bench).items():
        kept[item] = tree_size(path)
        # An action row's mbx cache is the action's business; the item
        # action_entry_item names is the part its entry has to have.
        if kept[item]["files"] <= 0 and (row not in ACTION_ROWS or item == action_entry_item(row)):
            failures.append(f"{row}/job-a: left no {item} at {path} to save")
    if row in ACTION_ROWS and action_entry_item(row) not in kept:
        failures.append(f"{row}/job-a: found no {action_entry_item(row)} (no mbx on PATH answered `mbx cache dir`)")
    if row in MBX_ACTION_ROWS:
        # Before the action's post step prunes the target and, for the
        # changed action, packs incremental state.
        seed["incremental_units"] = incremental_units(os.environ.get("MBX_CACHE_DIR"))
    seed["kept"] = kept
    seed["kept_bytes"] = sum(item["bytes"] for item in kept.values())
    seed["store_entries"] = sorted(p.name for p in store.iterdir()) if store.is_dir() else []
    write_json(out, seed)
    print_logs(bench, "job-a")
    print(json.dumps({k: v for k, v in seed.items() if k != "build"}, indent=2, default=str))
    return 1 if failures else 0


def binary_failures(row: str, job: str, record: dict[str, object]) -> list[str]:
    """Why the mbx an action row ran is not the one the row is named for.

    The released action installs mbx 1.32.0 itself, so its mbx has to say
    what the downloaded release says. The changed action is given the binary
    under test on PATH and has to have run that very file.
    """
    if row not in MBX_ACTION_ROWS:
        return []
    found = record.get("binaries") or {}
    ran = found.get("mbx-on-path") or {}  # type: ignore[union-attr]
    label = f"{row}/{job}"
    if action_source(row) == "released":
        expected = (found.get("mbx-released") or {}).get("version")  # type: ignore[union-attr]
        if not expected or ran.get("version") != expected:
            return [f"{label}: the action's mbx is {ran.get('version')!r}, the release {expected!r}"]
        return []
    expected = (found.get("mbx") or {}).get("sha256")  # type: ignore[union-attr]
    if not expected or ran.get("sha256") != expected:
        return [f"{label}: the action's mbx {ran.get('path')} is {ran.get('sha256')}, the binary under test {expected}"]
    return []


def job_b_action_failures(row: str, case: str, outputs: dict[str, str]) -> list[str]:
    """An action row's job B has to have restored its seed's exact entry.

    The Swatinem row is let off a partial match: its key hashes Cargo.toml
    and Cargo.lock, so a case that changes either restores the seed's entry
    through the restore key, as the action would in any workflow. A miss
    still fails.
    """
    if row not in ACTION_ROWS or outputs.get("cache_hit") == "true":
        return []
    if row in PLAIN_CARGO_ACTION_ROWS and outputs.get("restore") == "partial":
        return []
    return [f"{row}/{case}: the action did not restore the seed's entry (cache-hit {outputs.get('cache_hit')!r})"]


def plain_cargo_failures(row: str, label: str, build: dict[str, object]) -> list[str]:
    """Why a plain Cargo action row's build was not plain Cargo; validate_runner
    checks the same for the `cargo` rows by name."""
    if row not in PLAIN_CARGO_ACTION_ROWS:
        return []
    failures: list[str] = []
    if build.get("rustc_wrapper"):
        failures.append(f"{label}: ran with RUSTC_WRAPPER set, so it is not plain Cargo")
    if build.get("wrapped"):
        failures.append(f"{label}: an mbx shim answered for cargo, so it is not plain Cargo")
    return failures


def build_end(job: dict[str, object], returned_ns: int) -> tuple[int, int]:
    """When the build command exited, and how long Runner.run went on after.

    Runner.run stamps the build's exit as build_finished_ns. For the kache
    rows it then asks kache for its stats twice and stops its daemon, which
    is this harness collecting evidence: no job waits for it and no other row
    has it, so restore + build stops at the stamp for every row. A record
    without the stamp falls back to when run() returned.
    """
    finished_ns = int(job.get("build_finished_ns") or returned_ns)  # type: ignore[call-overload]
    return finished_ns, returned_ns - finished_ns


def job_b(args: argparse.Namespace) -> int:
    """Build after the restore, then collect and validate.

    Timing: the workflow records HOSTED_STARTED_NS before actions/cache/restore
    (for `cargo`, where the restore would be) and passes --restored-ns, taken
    when this step starts. The total is the wall clock from that start to the
    exit of the build command (see build_end), less the count of what was
    restored, which runs between the two and is evidence rather than work a
    runner waits for.

    An action row has no restore of its own to time: the span between the two
    stamps is the whole action step, which restores the entry, installs or
    stages mbx and hydrates its shims (for Swatinem/rust-cache: computes its
    key, which runs `cargo metadata`, and restores). It is recorded as
    action_step_ns, not cache_restore_ns, so the two are never read as the
    same measurement.
    """
    checkout, bench = Path(args.checkout), Path(args.bench)
    row, case = args.row, args.case
    subject = harness_subject(args.subject)
    added = apply_plan_environment(args.plan)
    store = bench / STORE
    seed = json.loads(Path(args.seed).read_text(encoding="utf-8")) if args.seed else {}
    started_ns = int(args.started_ns)
    restored_ns = int(args.restored_ns)
    first_span = "action_step_ns" if row in ACTION_ROWS else "cache_restore_ns"
    trial: dict[str, object] = {
        "kind": "trial",
        "schema": SCHEMA,
        "subject": args.subject,
        "tool": row,
        "row": row,
        "case": case,
        "trial": int(args.trial),
        "revision": capture(["git", "rev-parse", "HEAD"], cwd=checkout),
        "cache_key": seed.get("cache_key"),
        "plan_environment": added,
        "load_average": {"job_a": seed.get("load_average"), "job_b": rw.load_average()},
        "timings": {first_span: restored_ns - started_ns},
        "failures": [],
    }
    failures: list[str] = trial["failures"]  # type: ignore[assignment]
    out = Path(args.out)
    outputs = action_outputs(args)
    if outputs:
        trial["action"] = outputs

    count_started = time.perf_counter_ns()
    restored = {item: tree_size(path) for item, path in row_kept_paths(row, checkout, bench).items()}
    if row in MBX_ACTION_ROWS:
        trial["restored_incremental_units"] = incremental_units(os.environ.get("MBX_CACHE_DIR"))
    count_ns = time.perf_counter_ns() - count_started
    if row in PLAIN_CARGO_ACTION_ROWS:
        outputs["restore"] = swatinem_restore(outputs["cache_hit"], restored["target"]["files"])
    # mbx's own warm of the compiler's pages is on by default in CI. A plan
    # with "builtin_warm_off_trials" compares it with itself turned off: the
    # trials it lists set MBX_COMPILER_WARM=0 for the build (the workflow
    # passes the same choice to the changed action), the others leave it on,
    # and every trial of such a plan says which it was.
    builtin_off = plan_trials(args.plan, BUILTIN_WARM_OFF)
    if builtin_off:
        trial["builtin_warm"] = "off" if int(args.trial) in builtin_off else "on"
        if int(args.trial) in builtin_off:
            os.environ[BUILTIN_WARM_ENV] = "0"
        # Evidence that a map was there to warm from, and whether the build
        # wrote or grew one.
        trial["compiler_page_maps"] = {"before": compiler_page_maps(store)}
    warm: dict[str, object] | None = None
    # A trial the plan lists for a warm that got none says so in its record,
    # so it is never read as a warm that made no difference.
    warm_missing: dict[str, object] | None = None
    if args.warm_out:
        warm_out = Path(args.warm_out)
        if int(args.trial) in plan_trials(args.plan, "warm_build_trials"):
            if args.warm_map and Path(args.warm_map).is_file():
                warm = {"when": "build", "map": Path(args.warm_map), "out": warm_out}
            else:
                warm_missing = {"when": "build", "failed": f"no page map at {args.warm_map or '(none given)'}"}
        elif warm_marker(warm_out).is_file():
            # warm-start began it before the restore.
            warm = {"when": "restore", "out": warm_out}
        elif int(args.trial) in plan_trials(args.plan, "warm_restore_trials"):
            warm_missing = {"when": "restore", "failed": "warm-start began no warm before the restore"}
    try:
        runner = runner_for(args, bench)
        job, probed, start_ns, end_ns = probed_build(
            runner.run,
            row,
            bench,
            prewarm=int(args.trial) in prewarm_trials(args.plan),
            warm=warm,
            tool=row,
            cell="job-b",
            subject=subject,
            checkout=checkout,
            target=checkout / "target",
            store=store,
            fresh_target=False,
            ci_runner=True,
        )
        finished_ns, after_build_ns = build_end(job, end_ns)
        trial.update(probed)
        if "compiler_page_maps" in trial:
            trial["compiler_page_maps"]["after"] = compiler_page_maps(store)  # type: ignore[index]
        if warm_missing is not None:
            trial["warm"] = warm_missing
        trial["sessions"] = probe.find_sessions(session_roots(row, checkout, bench), start_ns, end_ns)
        action_build_report(runner, row, "job-b", job)
    except (RuntimeError, OSError, subprocess.CalledProcessError, rw.Skipped) as failure:
        failures.append(f"{row}/{case}: {failure}")
        write_json(out, trial)
        print_logs(bench, "job-b")
        return 1

    # Everything below runs after the timing, so the checks cost no row time.
    trial.update(restore_records(args.plan, args.restore_dir, row, int(args.trial)))
    if trial.get("fetched_before_timer") is False and trial.get("fetch_planned"):
        failures.append(f"{row}/{case}: the plan fetched before the timer, but no fetch marker was left")
    timings = trial["timings"]  # type: ignore[assignment]
    timings["build_ns"] = job["wall_duration_ns"]
    timings["count_ns"] = count_ns
    # The before-census runs between the restore and the build, so it is
    # inside finished_ns - started_ns; take it out like the count.
    timings["census_ns"] = round(float(probed["census_before_s"]) * 1e9)
    timings["total_ns"] = finished_ns - started_ns - count_ns - timings["census_ns"]
    # Runner.run's bookkeeping after the build exited; outside the total.
    timings["after_build_ns"] = after_build_ns
    # Reading the toolchain through is a cost a job would pay, so it stays in
    # the total and is named beside it.
    timings["prewarm_ns"] = round(float((probed.get("prewarm") or {}).get("seconds", 0)) * 1e9)
    # A warm ran in the background, beside the restore or the build, so its
    # time is for information only and is neither in the total nor taken out.
    if (probed.get("warm") or {}).get("seconds") is not None:
        timings["warm_ns"] = round(float(probed["warm"]["seconds"]) * 1e9)
    # The fields validate_runner and the local summary read, named as the
    # local harness names them. "bytes" is what this job found restored, so a
    # restore that brought nothing back fails the trial.
    archives = {
        item: {
            "bytes": size["bytes"],
            "restored_files": size["files"],
            "kept_bytes": ((seed.get("kept") or {}).get(item) or {}).get("bytes"),
        }
        for item, size in restored.items()
    }
    trial.update(
        {
            "wall_duration_ns": timings["total_ns"],
            "restore_duration_ns": timings.get("cache_restore_ns"),
            "job_b_wall_duration_ns": timings["build_ns"],
            "job_a_wall_duration_ns": seed.get("job_a_build_ns"),
            "archives": archives,
            "archive_bytes": sum(item["bytes"] for item in archives.values()),
            "store_entries": sorted(p.name for p in store.iterdir()) if store.is_dir() else [],
            **rw.runner_build_report(row, seed.get("build") or {}, job),
        }
    )
    trial["binaries"] = binaries(args)
    trial.update(machine(checkout))
    # The build's environment as Runner.invocation built it, rebuilt here
    # because Runner.run does not return it. Only the variables that tell
    # the rows apart and place the store, target and report.
    _, environment = runner.invocation(
        tool=row,
        cell="job-b",
        subject=subject,
        checkout=checkout,
        target=checkout / "target",
        store=store,
        ci_runner=True,
    )
    trial["environment"] = {
        key: value
        for key, value in sorted(environment.items())
        if key.startswith(("MBX_", "KACHE_", "CARGO_", "RUSTC", "RUSTUP_")) or key == "CI"
    }
    trial["seed_revision"] = seed.get("revision")
    trial["seed_rustc"] = seed.get("rustc")
    failures.extend(seed_failures(row, case, seed, trial, added))
    failures.extend(job_b_action_failures(row, case, outputs))
    failures.extend(binary_failures(row, case, trial))
    failures.extend(plain_cargo_failures(row, f"{row}/{case}", job))
    # validate_runner has no checks for the action rows; the ones above and
    # the restored entry item (the target, or an objects row's store) stand in.
    failures.extend(rw.validate_runner({"results": [trial]}))
    if row in ACTION_ROWS:
        item = action_entry_item(row)
        if int((restored.get(item) or {}).get("files") or 0) <= 0:
            failures.append(f"{row}/{case}: the action restored no {item} before job B")
    write_json(out, trial)
    print_logs(bench, "job-b")
    print(
        json.dumps(
            {k: trial.get(k) for k in ("row", "case", "trial", "timings", "archives", "failures")},
            indent=2,
        )
    )
    return 1 if failures else 0


def seed_failures(
    row: str, case: str, seed: dict[str, object], trial: dict[str, object], added: dict[str, str]
) -> list[str]:
    """Why job B cannot be read against the job A it restored."""
    label = f"{row}/{case}"
    if row not in SEEDED_ROWS:
        return [f"{label}: was given a seed, but the row keeps nothing"] if seed else []
    if not seed:
        return [f"{label}: has no seed record"]
    failures: list[str] = []
    if seed.get("row") != row:
        failures.append(f"{label}: restored the seed of {seed.get('row')}")
    # Records written before repeated first builds have no "saved".
    if seed.get("saved") is False:
        failures.append(f"{label}: was given job A trial {seed.get('seed_trial')}, which saved nothing")
    # An extra first build the plan's first_builds_save had save its own entry.
    elif int(seed.get("seed_trial", 1)) > 1:  # type: ignore[arg-type]
        failures.append(f"{label}: was given job A trial {seed.get('seed_trial')}, which is not the row's seed")
    if seed.get("failures"):
        failures.append(f"{label}: its seed failed: {'; '.join(seed['failures'])}")  # type: ignore[arg-type]
    if seed.get("rustc") != trial.get("rustc"):
        failures.append(f"{label}: job A ran {seed.get('rustc')}, job B {trial.get('rustc')}")
    # A build with a different profile setting is a different unit: it would
    # miss job A's store and still look like a slow row.
    if seed.get("plan_environment", {}) != added:
        failures.append(f"{label}: job A added {seed.get('plan_environment')}, job B {added}")
    binary = row_binary(row)
    if binary is not None:
        ran_a = ((seed.get("binaries") or {}).get(binary) or {}).get("sha256")  # type: ignore[union-attr]
        ran_b = ((trial.get("binaries") or {}).get(binary) or {}).get("sha256")  # type: ignore[union-attr]
        if ran_a != ran_b:
            failures.append(f"{label}: job A ran {binary} {ran_a}, job B {ran_b}")
    return failures


def print_logs(bench: Path, prefix: str) -> None:
    for log in sorted((bench / REPORT_DIR).glob(f"{prefix}*.log")):
        text = log.read_text(encoding="utf-8")
        command, _, rest = text.partition("\n")
        print(f"::group::{log.name}")
        # The command line, then the end of the output.
        print(command)
        print(rest[-8000:])
        print("::endgroup::")


def record_failure(args: argparse.Namespace) -> int:
    """Leave a trial record for a job that failed before job-b wrote one."""
    out = Path(args.out)
    if out.exists():
        return 0
    write_json(
        out,
        {
            "kind": "trial",
            "schema": SCHEMA,
            "row": args.row,
            "tool": args.row,
            "case": args.case,
            "trial": int(args.trial),
            "failures": [f"{args.row}/{args.case}: {args.reason}"],
        },
    )
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan")
    plan.add_argument("plan")

    paths = commands.add_parser("cache-paths")
    paths.add_argument("--row", required=True, choices=CACHED_ROWS)
    paths.add_argument("--checkout", required=True)
    paths.add_argument("--bench", required=True)

    fetching = commands.add_parser("fetch")
    for flag in ("--subject", "--checkout", "--bench"):
        fetching.add_argument(flag, required=True)
    # A measure job's: the plan and trial, for no_fetch_trials, and the file
    # left when the fetch ran.
    for flag in ("--plan", "--trial", "--marker"):
        fetching.add_argument(flag, default="")
    # A seed job's, with --plan: skip the fetch when the plan's seed_fetch is false.
    fetching.add_argument("--seed", action="store_true")

    options = commands.add_parser("trial-options")
    for flag in ("--plan", "--row", "--trial"):
        options.add_argument(flag, required=True)

    seeding = commands.add_parser("seed-options")
    for flag in ("--plan", "--row", "--seed-trial"):
        seeding.add_argument(flag, required=True)

    for name in ("job-a", "job-b"):
        sub = commands.add_parser(name)
        sub.add_argument("--subject", required=True)
        sub.add_argument("--checkout", required=True)
        sub.add_argument("--bench", required=True)
        sub.add_argument("--mbx", default="")
        sub.add_argument("--mbx-released", default="")
        sub.add_argument("--kache", default="")
        sub.add_argument("--out", required=True)
        sub.add_argument("--plan", default="")
        # The action step's cache-hit output, for an action row.
        sub.add_argument("--cache-hit", default="")
    job_a_parser = commands.choices["job-a"]
    job_a_parser.add_argument("--row", required=True, choices=SEEDED_ROWS)
    job_a_parser.add_argument("--cache-key", default="")
    job_a_parser.add_argument("--run-attempt", default="")
    job_a_parser.add_argument("--seed-trial", default="1")
    job_a_parser.add_argument("--saved", default="true", choices=("true", "false"))
    job_a_parser.add_argument("--save-eligible", default="")
    job_a_parser.add_argument("--save-reason", default="")
    job_b_parser = commands.choices["job-b"]
    job_b_parser.add_argument("--row", required=True, choices=ROWS)
    job_b_parser.add_argument("--case", required=True)
    job_b_parser.add_argument("--trial", required=True)
    job_b_parser.add_argument("--seed", default="")
    job_b_parser.add_argument("--started-ns", required=True)
    job_b_parser.add_argument("--restored-ns", required=True)
    # The page map job A left, and where the background warm writes its result.
    job_b_parser.add_argument("--warm-map", default="")
    job_b_parser.add_argument("--warm-out", default="")
    # Where the fetch marker, the restore sample and the disk facts are.
    job_b_parser.add_argument("--restore-dir", default="")

    warming = commands.add_parser("warm-start")
    for flag in ("--plan", "--trial", "--map", "--out"):
        warming.add_argument(flag, required=True)

    failure = commands.add_parser("record-failure")
    for flag in ("--out", "--row", "--case", "--trial", "--reason"):
        failure.add_argument(flag, required=True)

    args = parser.parse_args(argv)
    if args.command == "plan":
        for key, value in plan_outputs(load_plan(Path(args.plan))).items():
            print(f"{key}={value}")
        return 0
    if args.command == "cache-paths":
        print("\n".join(cache_paths(args.row, Path(args.checkout), Path(args.bench))))
        return 0
    if args.command == "fetch":
        return fetch(args)
    if args.command in ("trial-options", "seed-options"):
        if args.command == "trial-options":
            chosen = trial_options(load_plan(Path(args.plan)), args.row, int(args.trial))
        else:
            chosen = seed_options(load_plan(Path(args.plan)), args.row, int(args.seed_trial))
        for key, value in chosen.items():
            if isinstance(value, bool):
                value = "true" if value else "false"
            print(f"{key}={value}")
        return 0
    if args.command == "job-a":
        return job_a(args)
    if args.command == "job-b":
        return job_b(args)
    if args.command == "warm-start":
        return warm_start(args)
    return record_failure(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
