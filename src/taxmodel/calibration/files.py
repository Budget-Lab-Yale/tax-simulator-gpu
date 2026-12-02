"""Calibration file paths, key names, and I/O for the capital-gains model.

The capital-gains calibration uses two files:

- A targets file (by default ``config/calibrations/kg/targets.yaml``), edited by
  hand, holding the permanent and transitory realization elasticity targets.
- A realization calibration file (by default
  ``config/calibrations/kg/realization.yaml``), written by
  ``taxmodel-calibrate``, holding the two fitted parameters (``eta`` and
  ``timeable_share``), the upstream data vintages each parameter was fitted
  under, and a single top-level ``derivation`` record of the solve.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Default paths for the human-edited targets file and the command-written
# realization calibration file.
DEFAULT_TARGETS_FILE = Path("config/calibrations/kg/targets.yaml")
DEFAULT_REALIZATION_FILE = Path("config/calibrations/kg/realization.yaml")

# Source folder compared against the derivation commit in the code staleness
# check.
GAINS_MODEL_SOURCE_FOLDER = "src/taxmodel/behavior/kg/"

# Keys inside a behavior-leg configuration's kg_dynamics section.
KG_DYNAMICS_SECTION = "kg_dynamics"
TARGETS_KEY = "targets"
REALIZATION_KEY = "realization"

# Declared target names in the targets file and the derivation record.
PERMANENT_TARGET = "permanent_realization_elasticity"
TRANSITORY_TARGET = "transitory_realization_elasticity"

# Fitted parameter names reported by the Newton solver.
REALIZATION_ELASTICITY = "realization_elasticity"
TIMEABLE_SHARE = "timeable_share"

# Upstream data interfaces that enter the capital-gains calibration: the
# microdata population (Tax-Data) and the discount-rate and appreciation
# series (Macro-Projections). Changes to other interfaces do not affect the
# fitted parameters.
CALIBRATION_INTERFACES = ("tax_data", "macro_projections")

# Top-level entry names in realization.yaml and the command that rewrites it.
ELASTICITY_ENTRY = "eta"
TIMEABLE_SHARE_ENTRY = "timeable_share"
DERIVATION_BLOCK = "derivation"
REDERIVE_COMMAND = "taxmodel-calibrate"

HEADER = """\
# Generated file -- written by the calibrate command, not by hand.
#
# The two calibrated response parameters of the capital gains model and the
# record of the solve that produced them. `taxmodel-calibrate` rewrites the
# whole file; manual edits are lost on the next calibration run.
#
# A scenario reads these values by binding `kg_dynamics: realization:` in its
# behavior leg. A parameter sweep binds a separate file of the same shape.
#
# Each parameter entry records the upstream data vintages it was fitted under
# in `derived_under`. The top-level `derivation` block records the targets
# file, target values, achieved moments, git commit, date, and solver notes.
# To change a target, edit the targets file and run `taxmodel-calibrate`.
"""

ELASTICITY_TARGET = """\
Curvature of the nontax benefit of selling in the age and gain-share selling
choice. Fitted by the calibrate command so that a permanent {shock:.0%} rise in
every gains rate lowers realizations {horizon} years on by the declared
permanent realization elasticity of {permanent:g}, converted through the
{divisor:g} top-rate divisor, with the timeable share fitted at the same time
to the transitory target. Future values are discounted at the nominal ten-year
Treasury rate.
"""

TIMEABLE_SHARE_TARGET = """\
The share of a year's realizations that can be moved between years. Fitted by
the calibrate command, together with the elasticity, to a transitory
realization elasticity of {transitory:g}: a rate increase people see coming
pulls realizations forward, and the response is read in the year the increase
is announced.
"""


class RealizationFileError(Exception):
    """The realization calibration file is missing or incomplete."""


@dataclass(frozen=True)
class DerivationRecord:
    """Metadata from the calibration solve recorded in realization.yaml."""

    # Declared target values fitted to, keyed by target name.
    targets: dict[str, float]
    # Git commit of the repository when the solve ran, or None outside git.
    git_commit: str | None
    # ISO date the solve ran.
    date: str
    # Path to the targets file read during the solve.
    derived_from: str = str(DEFAULT_TARGETS_FILE)
    # Moments evaluated at the converged parameters, keyed by target name.
    achieved_moments: dict[str, float] = field(default_factory=dict)
    # Short summary of solver convergence (iteration count and worst residual).
    notes: str = ""


@dataclass(frozen=True)
class RealizationEntry:
    """One calibrated parameter entry in realization.yaml."""

    name: str
    value: float
    # Upstream data vintages the parameter was fitted under, by interface name.
    derived_under: dict[str, str]
    # ISO date the parameter was set.
    set: str


@dataclass(frozen=True)
class RealizationCalibration:
    """The two calibrated gains parameters and their solve record."""

    elasticity: RealizationEntry
    timeable_share: RealizationEntry
    derivation: DerivationRecord

    @property
    def entries(self) -> tuple[RealizationEntry, RealizationEntry]:
        """Both calibrated entries in file order."""
        return (self.elasticity, self.timeable_share)


def file_named_by_behavior(
    behavior: Mapping[str, object], key: str, default: Path
) -> Path:
    """Return the path named under `kg_dynamics` in a behavior leg, or `default`.

    When the leg disables capital-gains dynamics (`kg_dynamics: none`), there
    is no mapping to read from and `default` is returned.
    """
    section = behavior.get(KG_DYNAMICS_SECTION)
    if isinstance(section, dict):
        named = section.get(key)
        if named:
            return Path(str(named))
    return default


def today() -> str:
    """Return today's UTC date in ISO format for stamping a calibration run."""
    return dt.datetime.now(dt.UTC).date().isoformat()


def write_realization_file(
    path: Path | str,
    *,
    elasticity: float,
    timeable_share: float,
    data_vintages: Mapping[str, str],
    derivation: DerivationRecord,
) -> None:
    """Write realization.yaml with both fitted parameters and the derivation record."""
    from . import targets as target_definitions

    vintages = {
        name: str(data_vintages[name])
        for name in CALIBRATION_INTERFACES
        if name in data_vintages
    }
    missing = [name for name in CALIBRATION_INTERFACES if name not in vintages]
    if missing:
        raise RealizationFileError(
            "the calibration was run without a vintage for "
            + ", ".join(missing)
            + ", which the realization file must record"
        )

    def entry(value: float, target_text: str) -> dict[str, Any]:
        return {
            "value": float(value),
            "kind": "calibrated",
            "set": derivation.date,
            "target": " ".join(target_text.split()),
            "derived_under": dict(vintages),
            "invalidated_by": [],
            "rederive": REDERIVE_COMMAND,
        }

    derivation_body: dict[str, Any] = {
        "derived_from": derivation.derived_from,
        "targets": {
            str(name): float(value) for name, value in derivation.targets.items()
        },
        "achieved_moments": {
            str(name): float(value)
            for name, value in derivation.achieved_moments.items()
        },
        "git_commit": derivation.git_commit,
        "date": derivation.date,
        "notes": derivation.notes,
    }

    body: dict[str, Any] = {
        "_channel": {"role": "state"},
        ELASTICITY_ENTRY: entry(
            elasticity,
            ELASTICITY_TARGET.format(
                shock=target_definitions.PERMANENT_SHOCK_SIZE,
                horizon=target_definitions.PERMANENT_HORIZON_YEARS,
                permanent=derivation.targets.get(PERMANENT_TARGET, float("nan")),
                divisor=target_definitions.TOP_RATE_DIVISOR,
            ),
        ),
        TIMEABLE_SHARE_ENTRY: entry(
            timeable_share,
            TIMEABLE_SHARE_TARGET.format(
                transitory=derivation.targets.get(TRANSITORY_TARGET, float("nan"))
            ),
        ),
        DERIVATION_BLOCK: derivation_body,
    }

    written = yaml.safe_dump(body, sort_keys=False, width=76)
    for name in (ELASTICITY_ENTRY, TIMEABLE_SHARE_ENTRY, DERIVATION_BLOCK):
        written = written.replace(f"\n{name}:\n", f"\n\n{name}:\n")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "\n" + written)


def read_realization_file(path: Path | str) -> RealizationCalibration:
    """Read both fitted entries and the top-level derivation record from realization.yaml."""
    path = Path(path)
    if not path.exists():
        raise RealizationFileError(
            f"there is no calibration file at {path}. Run {REDERIVE_COMMAND} "
            "to produce it."
        )
    body = yaml.safe_load(path.read_text()) or {}
    if not isinstance(body, dict):
        raise RealizationFileError(f"{path} is not a mapping of names to entries")

    entries: dict[str, RealizationEntry] = {}
    for name in (ELASTICITY_ENTRY, TIMEABLE_SHARE_ENTRY):
        block = body.get(name)
        if not isinstance(block, dict):
            raise RealizationFileError(f"{path} has no entry for {name}")
        if "value" not in block:
            raise RealizationFileError(f"{path}'s {name} entry has no value")
        try:
            value = float(block["value"])
        except (TypeError, ValueError) as problem:
            raise RealizationFileError(
                f"{path}'s {name} entry has a non-numeric value: {block['value']!r}"
            ) from problem
        vintages = block.get("derived_under")
        if not isinstance(vintages, dict) or not vintages:
            raise RealizationFileError(
                f"{path}'s {name} entry records no derived_under vintages, so "
                "whether the fitted number matches this run's data cannot be "
                f"checked. Re-run {REDERIVE_COMMAND}."
            )
        entries[name] = RealizationEntry(
            name=name,
            value=value,
            derived_under={str(key): str(val) for key, val in vintages.items()},
            set=str(block.get("set", "")),
        )

    record = body.get(DERIVATION_BLOCK)
    if not isinstance(record, dict):
        raise RealizationFileError(
            f"{path} has no derivation record. Run {REDERIVE_COMMAND} to produce it."
        )

    derivation = DerivationRecord(
        derived_from=str(record.get("derived_from", DEFAULT_TARGETS_FILE)),
        targets={
            str(name): float(val)
            for name, val in (record.get("targets") or {}).items()
        },
        achieved_moments={
            str(name): float(val)
            for name, val in (record.get("achieved_moments") or {}).items()
        },
        git_commit=(
            str(record["git_commit"])
            if record.get("git_commit") is not None
            else None
        ),
        date=str(record.get("date", "")),
        notes=str(record.get("notes", "")),
    )
    return RealizationCalibration(
        elasticity=entries[ELASTICITY_ENTRY],
        timeable_share=entries[TIMEABLE_SHARE_ENTRY],
        derivation=derivation,
    )
