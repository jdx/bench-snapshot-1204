"""Summarize the hosted-runner benchmark's trial and seed records.

Usage: python3 -I summarize.py --plan plan.json --results DIR
                               [--markdown FILE] [--json FILE] [--repository OWNER/NAME]

Reads every JSON file under DIR whose "kind" is "trial" or "seed" (hosted.py
writes them), and DIR/cache-entries.tsv when the report job could list the
run's cache entries. Prints one markdown table per case, one for the seeds,
one for the first builds when job A ran more than once per row, one for the
binaries, and the run's cache entries with a command that deletes them. Each figure is the median of the row's good trials
(statistics.median_low, so the lower middle one when the count is even and
every cell is a measured value), with the range when its ends print
differently. The Status column says when a row has failed or unmeasured
trials; those trials are listed first, and either makes the exit status 1.

Records of the earlier harness (schema 1: seeds by variant, an import step,
the registry inside the entry) still summarize. Their import time is shown in
its own column and is part of their restore + build.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent.parent / "benchmarks"):
    if (candidate / "real_world.py").is_file():
        sys.path.insert(0, str(candidate))
        break
# hosted.py, for the rows that run job A, sits beside this file in both places.
sys.path.insert(0, str(HERE))

import hosted  # noqa: E402
import real_world as rw  # noqa: E402


def load_records(root: Path) -> tuple[list[dict], list[dict], list[str]]:
    trials: list[dict] = []
    seeds: list[dict] = []
    problems: list[str] = []
    for path in sorted(root.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            problems.append(f"{path.relative_to(root)}: unreadable ({error})")
            continue
        if not isinstance(data, dict):
            continue
        if data.get("kind") == "trial":
            trials.append(data)
        elif data.get("kind") == "seed":
            seeds.append(data)
    return trials, seeds, problems


def load_cache_entries(root: Path) -> dict[str, int]:
    """Cache entry sizes in bytes by key, from DIR/cache-entries.tsv.

    The report job writes a size_bytes column. The earlier results carry a
    size_mb column copied from the cache list by hand, read as megabytes.
    """
    path = root / "cache-entries.tsv"
    if not path.is_file():
        return {}
    lines = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not lines:
        return {}
    header, *rows = lines
    scale = {"size_bytes": 1, "size_mb": 1_000_000}
    column = next((name for name in header if name in scale), None)
    if "key" not in header or column is None:
        return {}
    key_at, size_at = header.index("key"), header.index(column)
    entries: dict[str, int] = {}
    for row in rows:
        try:
            entries[row[key_at]] = int(float(row[size_at]) * scale[column])
        except (IndexError, ValueError):
            continue
    return entries


def text(values: list, scale: float, digits: int) -> str:
    values = [value for value in values if value is not None]
    if not values:
        return "-"
    median = statistics.median_low(values) / scale
    low, high = min(values) / scale, max(values) / scale
    if f"{low:.{digits}f}" == f"{high:.{digits}f}":
        return f"{median:.{digits}f}"
    return f"{median:.{digits}f} ({low:.{digits}f}-{high:.{digits}f})"


def timing(field: str):
    return lambda trial: (trial.get("timings") or {}).get(field)


def kache_summary(trial: dict) -> dict:
    last = trial.get("kache_last_build")
    if isinstance(last, dict) and isinstance(last.get("summary"), dict):
        return last["summary"]
    return {}


def misses(trial: dict):
    """Job B's misses as the row's own tool counted them, None for Cargo."""
    stats = trial.get("stats")
    if isinstance(stats, dict):
        return stats.get("misses")
    return kache_summary(trial).get("misses")


def shared(field: str):
    """A carried-state counter of `mbx-shared`'s job B (shared_state_report)."""
    return lambda trial: (trial.get("shared_state") or {}).get(field)


def compiling(trial: dict):
    return trial.get("cargo_compiling_lines")


# Label, value of one trial, scale, digits.
COLUMNS = (
    ("Restore + build (s)", timing("total_ns"), 1e9, 1),
    ("Cache restore (s)", timing("cache_restore_ns"), 1e9, 1),
    ("Build (s)", timing("build_ns"), 1e9, 1),
    ("Restored (MB)", lambda trial: trial.get("archive_bytes"), 1e6, 0),
    ("Hits", rw.runner_hits, 1, 0),
    ("Misses", misses, 1, 0),
    ("Cargo compiled", compiling, 1, 0),
    ("Carried compilations", shared("shared_state_restored_compilations"), 1, 0),
    ("Carried unpacked (MB)", shared("shared_state_unpacked_bytes"), 1e6, 1),
    ("kache passthroughs", lambda trial: kache_summary(trial).get("passthroughs"), 1, 0),
)

# Shown only when a record has it: the earlier harness's import step.
IMPORT_COLUMN = ("Import (s)", timing("import_ns"), 1e9, 2)

# Shown only when an action row was measured. The action step is not a cache
# restore: it restores the action's entry, installs or stages mbx and
# hydrates its shims, so it gets its own column and an action row has none in
# "Cache restore (s)".
ACTION_COLUMN = ("Action step (s)", timing("action_step_ns"), 1e9, 1)
INCREMENTAL_COLUMN = (
    "Restored incremental units",
    lambda trial: trial.get("restored_incremental_units"),
    1,
    0,
)
# Shown only for the trials a plan's "prewarm_trials" names, which read the
# toolchain's files through before the build. Those trials get a table of
# their own: they are a different condition, and the read is inside their
# "Restore + build".
PREWARM_COLUMN = ("Toolchain read (s)", timing("prewarm_ns"), 1e9, 1)
PREWARM_TITLE = "toolchain read first"
PREWARM_NOTE = (
    "These trials read the toolchain's files through once before the build. The "
    "read is in \"Toolchain read\" and inside \"Restore + build\", and in no "
    "figure of the table above."
)
# The trials a plan's "warm_restore_trials" and "warm_build_trials" name,
# which read the pages job A's build had in memory in the background. The
# warm overlaps other work, so its time is shown and added to nothing.
WARM_COLUMN = ("Warm (s)", timing("warm_ns"), 1e9, 1)
WARM_NOTE = (
    "These trials read the compiler's pages in the background, {when}. \"Warm\" is "
    "its own time; it ran beside other work and is added to no figure."
)
# (plan list, title, extra column, note); the as-is condition has no list.
CONDITIONS = (
    (None, "", None, ""),
    ("prewarm_trials", PREWARM_TITLE, PREWARM_COLUMN, PREWARM_NOTE),
    (
        "warm_restore_trials",
        "compiler pages warmed during the restore",
        WARM_COLUMN,
        WARM_NOTE.format(when="started before the cache restore"),
    ),
    (
        "warm_build_trials",
        "compiler pages warmed from the build's start",
        WARM_COLUMN,
        WARM_NOTE.format(when="started just before the build"),
    ),
    (
        "builtin_warm_off_trials",
        "mbx's own compiler warm turned off",
        None,
        "These trials set MBX_COMPILER_WARM=0 for the build and `compiler-warm: false` "
        "on the changed action. In a plan with this list, the table above is the "
        "same build with the warm left on, as it is by default in CI.",
    ),
)
ACTION_NOTE = (
    "For the action rows, \"Action step\" is the whole action step. The mbx action "
    "restores its cache entry (in target mode the target, Cargo's registry and git "
    "checkouts and the action's tool directory; in objects mode mbx's export bundle, "
    "which it then imports), installs mbx (the released action) or stages the mbx on "
    "PATH (the changed action), and hydrates mbx's shims. Swatinem/rust-cache computes "
    "its key (running `cargo metadata`) and restores its entry (Cargo's registry and git "
    "checkouts, ~/.cargo/bin, and the target without workspace crates). Their "
    "\"Restore + build\" is that step plus the build. The other rows' \"Cache "
    "restore\" is actions/cache/restore alone. The action's post-step save is not "
    "timed in either job."
)


def expected_trials(plan: dict) -> list[tuple[str, str, int]]:
    return [
        (row, case["name"], int(trial))
        for case in plan["cases"]
        for row in plan["rows"]
        for trial in plan["trials"]
    ]


def problems_of(plan: dict, trials: list[dict]) -> list[str]:
    problems: list[str] = []
    seen: dict[tuple[str, str, int], int] = {}
    for trial in trials:
        key = (str(trial.get("row")), str(trial.get("case")), int(trial.get("trial") or 0))
        seen[key] = seen.get(key, 0) + 1
        for failure in trial.get("failures") or []:
            problems.append(f"{key[0]} {key[1]} trial {key[2]}: {failure}")
    for key in expected_trials(plan):
        if key not in seen:
            problems.append(f"{key[0]} {key[1]} trial {key[2]}: missing")
    for key, count in seen.items():
        if count > 1:
            problems.append(f"{key[0]} {key[1]} trial {key[2]}: {count} records")
    return problems


def seed_trial_of(seed: dict) -> int:
    """Which job A of its row a seed record is; records before repeats are 1."""
    return int(seed.get("seed_trial") or 1)


def row_seed(seed: dict) -> bool:
    """Whether a seed record is its row's seed, the entry every job B of the
    row restored: job A trial 1, which saved. An extra first build the plan's
    first_builds_save had save its own entry is not."""
    return seed_trial_of(seed) == 1 and seed.get("saved") is not False


def planned_first_builds(plan: dict) -> int:
    return int(plan.get("first_build_trials") or 1)


def seeded_rows(plan: dict) -> list[str]:
    return [row for row in plan["rows"] if row in hosted.SEEDED_ROWS]


def first_build_problems(plan: dict, seeds: list[dict]) -> list[str]:
    """Missing or repeated job A trials, and failed extra ones.

    A failed seed (trial 1) is already reported through every job B that
    restored it, so only the extra trials' failures are listed here, whether
    or not the plan's first_builds_save had them save.
    """
    if "first_build_trials" not in plan:
        return []
    problems: list[str] = []
    seen: dict[tuple[str, int], int] = {}
    for seed in seeds:
        key = (seed_row(seed), seed_trial_of(seed))
        seen[key] = seen.get(key, 0) + 1
        if key[1] > 1:
            for failure in seed.get("failures") or []:
                problems.append(f"{key[0]} job A trial {key[1]}: {failure}")
    for row in seeded_rows(plan):
        for number in range(1, planned_first_builds(plan) + 1):
            if (row, number) not in seen:
                problems.append(f"{row} job A trial {number}: missing")
    for (row, number), count in seen.items():
        if count > 1:
            problems.append(f"{row} job A trial {number}: {count} records")
    return problems


def entry_prefix(keys: list[str]) -> str | None:
    """The run's key prefix, `hosted-<run id>-`, when every key shares one."""
    prefixes = {match.group(1) for key in keys if (match := re.match(r"^(hosted-\d+-)", key))}
    return prefixes.pop() if len(prefixes) == 1 else None


def cache_entry_lines(entries: dict[str, int], seeds: list[dict], repository: str | None) -> list[str]:
    """The run's cache entries and the command that deletes them.

    The listed entries come from the report job's `gh cache list`. Without
    that list, the keys of the seeds that saved stand in, with no sizes:
    the rows' seeds and any extra first build the plan had save.
    """
    keys = sorted(entries) or sorted(
        {str(seed["cache_key"]) for seed in seeds if seed.get("cache_key") and seed.get("saved") is not False}
    )
    if not keys:
        return []
    lines = ["### Cache entries", ""]
    for key in keys:
        size = entries.get(key)
        lines.append(f"- `{key}`" + ("" if size is None else f" ({text([size], 1e6, 0)} MB)"))
    if entries:
        lines += ["", f"{len(entries)} entries, {text([sum(entries.values())], 1e6, 0)} MB in all."]
    prefix = entry_prefix(keys)
    if prefix:
        repo = f" --repo {repository}" if repository else ""
        lines += [
            "",
            "To delete them:",
            "",
            "```sh",
            f"gh cache list{repo} --key {prefix} --limit 100 --json id --jq '.[].id' \\",
            f"  | xargs -n1 gh cache delete{repo}",
            "```",
        ]
    lines.append("")
    return lines


def status(planned: int, trials: list[dict]) -> str:
    """Whether a row's cell has every planned trial, and good ones."""
    failed = sum(1 for trial in trials if trial.get("failures"))
    good = len(trials) - failed
    if not trials:
        return "not measured"
    parts = []
    if failed:
        parts.append(f"{failed} failed")
    if good + failed < planned:
        parts.append(f"{planned - good - failed} missing")
    return ", ".join(parts) or "ok"


def seed_row(seed: dict) -> str:
    """The row a seed was for: its row, or the earlier harness's variant."""
    return str(seed.get("row") or seed.get("variant"))


def seed_kept_bytes(seed: dict):
    if "kept_bytes" in seed:
        return seed["kept_bytes"]
    # The earlier harness: the store without incremental/, and the archive.
    parts = [seed.get("store_bytes"), seed.get("incremental_archive_bytes")]
    parts = [part for part in parts if part is not None]
    return sum(parts) if parts else None


def entry_bytes(entries: dict[str, int], key: object):
    """The size of the entry saved under key, or under the one key that
    extends it: Swatinem/rust-cache appends its OS, architecture and hashes to
    the prefix and shared key the seed records."""
    if not key:
        return None
    key = str(key)
    if key in entries:
        return entries[key]
    extended = [size for name, size in entries.items() if name.startswith(f"{key}-")]
    return extended[0] if len(extended) == 1 else None


def entry_bytes_by_row(seeds: list[dict], trials: list[dict], entries: dict[str, int]) -> dict[str, int]:
    """Each row's cache entry size, through its seed's key.

    A row of the earlier harness restored its variant's entry, which its
    trials name.
    """
    by_seed = {seed_row(seed): entry_bytes(entries, seed.get("cache_key")) for seed in seeds}
    found: dict[str, int] = {}
    for trial in trials:
        row = str(trial.get("row"))
        size = entries.get(str(trial.get("cache_key"))) or by_seed.get(row) or by_seed.get(
            str(trial.get("variant"))
        )
        if size is not None:
            found.setdefault(row, size)
    for row, size in by_seed.items():
        if size is not None:
            found.setdefault(row, size)
    return found


def binaries_of(records: list[dict]) -> dict[str, dict[str, set[str]]]:
    """Every binary the records name, with each SHA-256 and version seen."""
    seen: dict[str, dict[str, set[str]]] = {}
    for record in records:
        for name, binary in (record.get("binaries") or {}).items():
            entry = seen.setdefault(name, {"sha256": set(), "version": set()})
            entry["sha256"].add(str(binary.get("sha256")))
            if binary.get("version"):
                entry["version"].add(str(binary.get("version")))
        # The earlier harness recorded the version of the row's mbx only.
        if record.get("mbx_version") and not record.get("binaries"):
            seen.setdefault("mbx (as run)", {"sha256": set(), "version": set()})["version"].add(
                str(record["mbx_version"])
            )
    return seen


def summarize(
    plan: dict,
    trials: list[dict],
    seeds: list[dict],
    unreadable: list[str],
    entries: dict[str, int] | None = None,
    repository: str | None = None,
) -> tuple[str, dict]:
    entries = entries or {}
    problems = unreadable + problems_of(plan, trials) + first_build_problems(plan, seeds)
    # Only the row's seed is what its job B restored. Job A trials after the
    # first save nothing, or, under the plan's first_builds_save, an entry of
    # their own that no job B restored.
    row_seeds = [seed for seed in seeds if row_seed(seed)]
    saved_seeds = [seed for seed in seeds if seed.get("saved") is not False]
    # A trial that failed is listed above and kept out of the medians.
    good = [trial for trial in trials if not trial.get("failures")]
    lines = [f"## Hosted runner benchmark: {plan['subject']}", ""]
    environment = plan.get("environment") or {}
    if environment:
        settings = ", ".join(f"`{key}={value}`" for key, value in sorted(environment.items()))
        lines += [f"Every build, job A and job B, ran with {settings}.", ""]
    if problems:
        lines += ["### Problems", ""]
        lines += [f"- {problem}" for problem in problems]
        lines.append("")
    entry_sizes = entry_bytes_by_row(row_seeds, trials, entries)
    columns = list(COLUMNS)
    if any(timing("import_ns")(trial) is not None for trial in good):
        columns.insert(2, IMPORT_COLUMN)
    has_action = any(timing("action_step_ns")(trial) is not None for trial in good)
    if has_action:
        columns.insert(columns.index(COLUMNS[1]) + 1, ACTION_COLUMN)
        lines += [ACTION_NOTE, ""]
    if any(INCREMENTAL_COLUMN[1](trial) is not None for trial in good):
        columns.append(INCREMENTAL_COLUMN)
    summary: dict = {
        "subject": plan["subject"],
        "environment": environment,
        "problems": problems,
        "cases": {},
        "seeds": [],
        "first_builds": {},
        "cache_entries": entries,
        "binaries": {},
    }
    # Which condition each trial number ran under: the list that names it,
    # None (as is) for the others.
    listed = {int(number): key for key, *_ in CONDITIONS if key for number in plan.get(key) or []}

    def condition(number: object) -> str | None:
        return listed.get(int(number or 0))  # type: ignore[call-overload]

    # How each row restored in each trial, from the plan's "restore_variants":
    # a trial with another variant than "baseline" is shown as a row of its
    # own, `<row>+<variant>`, so no median mixes two ways of restoring. The
    # records keep their row, so the missing-trial check above is unchanged.
    def variant(row: str, number: object) -> str:
        return hosted.restore_variant(plan, row, int(number or 0))  # type: ignore[call-overload]

    row_variants = (hosted.BASELINE_VARIANT, *hosted.RESTORE_VARIANTS)

    # (case, key in the summary, the condition, its trials planned)
    tables = []
    for case in plan["cases"]:
        for key, condition_title, column, note in CONDITIONS:
            planned = sum(1 for number in plan["trials"] if condition(number) == key)
            if planned:
                summary_key = f"{case['name']} ({condition_title})" if key else case["name"]
                tables.append((case["name"], summary_key, (key, condition_title, column, note), planned))
    for name, key, (list_key, condition_title, column, note), planned in tables:
        revisions = sorted({str(t.get("revision")) for t in good if t.get("case") == name})
        title = f"### {name}" + (f", {condition_title}" if list_key else "")
        if revisions:
            title += " (" + ", ".join(revision[:12] for revision in revisions) + ")"
        lines += [title, ""]
        shown = list(columns)
        if column is not None:
            shown.insert(1, column)
        if note:
            lines += [note, ""]
        header = ["Row", "Status", "Trials", *(column[0] for column in shown), "Cache entry (MB)"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| :--- | :--- |" + " ---: |" * (len(header) - 2))
        cells = []
        shown_rows = [
            (row, way)
            for row in plan["rows"]
            for way in row_variants
            if any(condition(number) == list_key and variant(row, number) == way for number in plan["trials"])
        ]
        for row, way in shown_rows:
            label = row if way == hosted.BASELINE_VARIANT else f"{row}+{way}"
            planned_here = sum(
                1 for number in plan["trials"] if condition(number) == list_key and variant(row, number) == way
            )
            recorded = [
                t
                for t in trials
                if t.get("row") == row
                and t.get("case") == name
                and condition(t.get("trial")) == list_key
                and variant(row, t.get("trial")) == way
            ]
            measured = [t for t in recorded if not t.get("failures")]
            state = status(planned_here, recorded)
            values = [text([get(t) for t in measured], scale, digits) for _, get, scale, digits in shown]
            entry = entry_sizes.get(row)
            entry_text = "-" if entry is None else text([entry], 1e6, 0)
            lines.append(
                f"| {label} | {state} | {len(measured)} | " + " | ".join(values) + f" | {entry_text} |"
            )
            cells.append(
                {
                    "row": label,
                    "status": state,
                    "trials": len(measured),
                    **{label: [get(t) for t in measured] for label, get, _, _ in shown},
                    "cache_entry_bytes": entry,
                    "shared_state": [t.get("shared_state") for t in measured],
                    "kache_summary": [kache_summary(t) or None for t in measured],
                }
            )
        summary["cases"][key] = cells
        lines.append("")

    lines += ["### Seeds (job A)", ""]
    lines.append("| Row | Status | Job A build (s) | Kept (MB) | Cache entry (MB) | rustc |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | :--- |")
    for seed in sorted(row_seeds, key=seed_row):
        row = seed_row(seed)
        entry = entries.get(str(seed.get("cache_key")))
        state = "failed" if seed.get("failures") else "ok"
        lines.append(
            f"| {row} | {state} | {text([seed.get('job_a_build_ns')], 1e9, 1)} | "
            f"{text([seed_kept_bytes(seed)], 1e6, 0)} | "
            f"{'-' if entry is None else text([entry], 1e6, 0)} | {seed.get('rustc') or '-'} |"
        )
        summary["seeds"].append(
            {
                "row": row,
                "failures": seed.get("failures") or [],
                "job_a_build_ns": seed.get("job_a_build_ns"),
                "kept_bytes": seed_kept_bytes(seed),
                "kept": seed.get("kept"),
                "cache_key": seed.get("cache_key"),
                "cache_entry_bytes": entry,
                "rustc": seed.get("rustc"),
                "revision": seed.get("revision"),
                "job_a_shared_state": rw.shared_state_report((seed.get("build") or {}).get("stats")),
            }
        )
    lines.append("")

    if planned_first_builds(plan) > 1 or any(seed_trial_of(seed) > 1 for seed in seeds):
        seed_options = hosted.seed_plan_options(plan) if hosted.uses_seed_options(plan) else None
        saving = list((seed_options or {}).get("first_builds_save") or [])
        if saving:
            # The changed action row's extra first builds that saved.
            changed = [row for row in plan["rows"] if hosted.ACTION_ROWS.get(row) == "changed"]
            several = len(saving) > 1
            saves = (
                f"Trial 1 saved the row's entry; {', '.join(changed)} {'trials' if several else 'trial'} "
                f"{', '.join(str(number) for number in saving)} also saved {'entries' if several else 'an entry'} "
                "that no job B restored; the others built and discarded."
            )
        else:
            saves = "Only trial 1 saved; the others built and discarded."
        lines += [
            "### First build (job A)",
            "",
            f"Every job A of a row on its own runner, from an empty target. {saves} "
            "For the action rows the build is timed after the action step.",
            "",
        ]
        # With the plan's seed_variants, each seed variant of a row is a row
        # of its own, `<row>+<variant>`, as in the job B tables.
        by_variant = bool((seed_options or {}).get("seed_variants"))
        if by_variant:
            lines += ["| Row | Variant | Status | Trials | Job A build (s) |", "| :--- | :--- | :--- | ---: | ---: |"]
        else:
            lines += ["| Row | Status | Trials | Job A build (s) |", "| :--- | :--- | ---: | ---: |"]
        numbers = range(1, planned_first_builds(plan) + 1)

        def seed_variant(row: str, number: int) -> str:
            if not by_variant:
                return hosted.BASELINE_VARIANT
            return str(hosted.seed_options(plan, row, number)["variant"])

        rows = seeded_rows(plan) or sorted({seed_row(seed) for seed in seeds})
        for row in rows:
            for way in (hosted.BASELINE_VARIANT, *hosted.SEED_VARIANTS):
                planned_here = sum(1 for number in numbers if seed_variant(row, number) == way)
                recorded = [
                    seed
                    for seed in seeds
                    if seed_row(seed) == row and seed_variant(row, seed_trial_of(seed)) == way
                ]
                if not planned_here and not recorded:
                    continue
                measured = [seed for seed in recorded if not seed.get("failures")]
                state = status(planned_here, recorded)
                values = [seed.get("job_a_build_ns") for seed in measured]
                label = row if way == hosted.BASELINE_VARIANT else f"{row}+{way}"
                if by_variant:
                    lines.append(f"| {row} | {way} | {state} | {len(measured)} | {text(values, 1e9, 1)} |")
                else:
                    lines.append(f"| {row} | {state} | {len(measured)} | {text(values, 1e9, 1)} |")
                summary["first_builds"][label] = {"status": state, "job_a_build_ns": values}
        lines.append("")

    lines += cache_entry_lines(entries, saved_seeds, repository)

    binaries = binaries_of([*seeds, *trials])
    if binaries:
        lines += ["### Binaries", ""]
        lines.append("| Binary | Version | SHA-256 |")
        lines.append("| :--- | :--- | :--- |")
        for name, seen in sorted(binaries.items()):
            hashes = sorted(seen["sha256"]) or ["-"]
            versions = sorted(seen["version"]) or ["-"]
            lines.append(f"| {name} | {', '.join(versions)} | {', '.join(hashes)} |")
            summary["binaries"][name] = {"sha256": hashes, "version": versions}
        lines.append("")
    return "\n".join(lines), summary


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--markdown")
    parser.add_argument("--json")
    parser.add_argument("--repository", help="OWNER/NAME, for the cache deletion command")
    args = parser.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    results = Path(args.results)
    trials, seeds, unreadable = load_records(results)
    markdown, summary = summarize(
        plan, trials, seeds, unreadable, load_cache_entries(results), args.repository
    )
    print(markdown)
    if args.markdown:
        Path(args.markdown).write_text(markdown + "\n", encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 1 if summary["problems"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
