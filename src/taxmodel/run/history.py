"""Keep performance measurements from completed runs, without scenario data.

Run `python -m taxmodel.run.history OUTPUT_ROOT` to merge a collection of run
manifests into the shared CSV. Simulations only read it. They can also use a
few newer runs of the same script before anyone updates the shared history.
"""

import argparse
import csv
import json
import os
import platform
import subprocess
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HISTORY = ROOT / "resources/performance/run_history.csv"


@dataclass(frozen=True, order=True)
class Sample:
    """One family's measurements. A zero peak means no separate reading."""

    written_at: str
    commit: str
    dirty: int
    location: str
    backend: str
    device_kind: str
    cpu_model: str
    jaxlib: str
    tax_data_vintage: str
    households: int
    years: int
    scenarios: int
    gains: int
    charity: int
    detail: int
    width: int
    resident_bytes: int
    peak_bytes: int
    demand_bytes: int
    free_bytes: int
    compile_seconds: float
    execute_seconds: float


def cpu_model() -> str:
    """Linux often reports only the architecture through platform.processor."""
    try:
        with open("/proc/cpuinfo") as info:
            for line in info:
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def samples(manifest: dict) -> list[Sample]:
    """Select just the counters and machine description safe to share."""
    counters = manifest.get("execution", {}).get("counters", {})
    if not counters.get("measured") or "device_kind" not in counters:
        return []
    version = manifest["code_version"]
    runtime = manifest["runtime"]
    families = counters["families"]
    # The allocator reports the whole process's high-water mark. It cannot
    # tell us which family set it when several ran in one process.
    peak = counters.get("peak_device_bytes_in_use") if len(families) == 1 else None
    return [
        Sample(
            written_at=manifest["written_at"],
            commit=version.get("commit") or "",
            dirty=int(bool(version.get("dirty"))),
            location=counters["location"],
            backend=runtime["jax_backend"],
            device_kind=counters["device_kind"],
            cpu_model=counters["cpu_model"],
            jaxlib=runtime["jaxlib"],
            tax_data_vintage=counters["tax_data_vintage"],
            households=family["households"],
            years=family["last_year"] - family["first_year"] + 1,
            scenarios=family["scenarios"],
            gains=int(family["runs_the_gains_model"]),
            charity=int(family["charity_double_run"]),
            detail=int(family["detail"] is not None),
            width=family["scenarios_per_program"],
            resident_bytes=counters["resident_bytes"],
            peak_bytes=peak or 0,
            demand_bytes=family["demand_bytes"] or 0,
            free_bytes=family["free_bytes"] or 0,
            compile_seconds=round(family["compile_seconds"], 3),
            execute_seconds=round(family["execute_seconds"], 3),
        )
        for family in families
    ]


def read_manifest(path: Path) -> list[Sample]:
    if path.parent.name.endswith(".partial"):
        return []
    try:
        rows = samples(json.loads(path.read_text()))
        # A partial or incompatible counter schema must not prevent a run.
        return [
            row
            for row in rows
            if all(isinstance(getattr(row, f.name), f.type) for f in fields(Sample))
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def read_csv(path: Path) -> set[Sample]:
    with path.open(newline="") as source:
        return {
            Sample(*(field.type(row[field.name]) for field in fields(Sample)))
            for row in csv.DictReader(source)
        }


def merge(path: Path, records: list[Sample]) -> None:
    """Reimporting the same manifests leaves the file unchanged."""
    combined = set(records)
    if path.exists():
        combined.update(read_csv(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, newline="", delete=False
    ) as output:
        writer = csv.DictWriter(
            output, fieldnames=[f.name for f in fields(Sample)], lineterminator="\n"
        )
        writer.writeheader()
        for item in sorted(combined):
            writer.writerow(asdict(item))
    os.replace(output.name, path)


def recent(
    device_kind: str, jaxlib: str, tax_data_vintage: str, siblings: Path | None
) -> list[Sample]:
    """Prefer the current revision, then recent ancestors, newest runs first."""
    if not tax_data_vintage:
        return []
    try:
        commits = subprocess.check_output(
            ["git", "log", "-50", "--format=%H"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1,
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        return []
    try:
        records = read_csv(HISTORY)
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        records = set()
    if siblings is not None:
        # Directory names start with the run timestamp. Avoid scanning the
        # output tree or reading any result tables on the simulation path.
        completed = (
            folder
            for folder in siblings.glob("[0-9]*")
            if not folder.name.endswith(".partial")
        )
        for folder in sorted(completed, reverse=True)[:8]:
            records.update(read_manifest(folder / "manifest.json"))
    matches = [
        s
        for s in records
        if s.commit in commits
        and s.backend == "gpu"
        and s.device_kind == device_kind
        and s.jaxlib == jaxlib
        and s.tax_data_vintage == tax_data_vintage
        and not s.detail
        and s.households > 0
        and 0 < s.width <= s.scenarios
        and s.years > 0
        and s.peak_bytes > s.resident_bytes > 0
        and s.demand_bytes > 0
    ]
    matches.sort(reverse=True)
    return sorted(matches, key=lambda s: commits.index(s.commit))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    records = []
    for root in args.roots:
        paths = [root] if root.is_file() else root.glob("*/*/manifest.json")
        for path in paths:
            records.extend(read_manifest(path))
    if not records:
        parser.error("No completed runs with machine and population counters found")
    merge(HISTORY, records)
    print(f"Read {len(records)} family measurements. Updated {HISTORY}.")


if __name__ == "__main__":
    main()
