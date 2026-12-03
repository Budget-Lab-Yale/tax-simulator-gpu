"""Staleness checks for the capital-gains model's calibrated parameters.

Three things can change since the calibrate command last ran: the declared
targets, the upstream data vintages, or the gains model's source code. Each
finding is reported in one plain sentence.

All calibration metadata is read from the realization file a run binds (by
default ``config/calibrations/kg/realization.yaml``): each fitted parameter
records the Tax-Data and Macro-Projections vintages it was fitted under, and
the top-level ``derivation`` block records the targets and git commit from
the solve. Other upstream interfaces do not enter the fit and are not checked.

A changed target or data vintage stops the run because the model will not
reproduce the targets the run declares. Re-running ``taxmodel-calibrate``
clears the stop; ``--accept-stale-calibration`` lets the run proceed anyway.
Changed source code produces a warning rather than a stop, because a git diff
cannot distinguish a comment edit from a model change.

The code check runs ``git diff`` on the gains model's source folder between
the recorded commit and HEAD. Uncommitted edits are outside this check and
are recorded in the run manifest instead.
"""

from __future__ import annotations

import functools
import math
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ..config.staleness import StalenessReport
from . import files
from . import targets as target_definitions
from .files import (
    DerivationRecord,
    RealizationCalibration,
    RealizationFileError,
    read_realization_file,
)
from .targets import KgDynamicsTargets, TargetsError

if TYPE_CHECKING:
    from taxmodel.behavior.config import BehaviorLeg

# Tolerance for comparing two target values after a YAML round trip.
SAME_NUMBER = 1e-12


def _readable(name: str) -> str:
    return name.replace("_", " ")


def _target_sentences(
    derivation: DerivationRecord,
    declared: KgDynamicsTargets,
) -> list[str]:
    """Report declared targets that differ from the targets recorded at calibration."""
    was = derivation.targets
    now = declared.as_record()
    sentences = []

    for name, value_now in now.items():
        if name not in was:
            sentences.append(
                f"The gains model's calibrated numbers were derived without a "
                f"{_readable(name)} target, but this run declares one, of "
                f"{value_now:g}. Re-run {files.REDERIVE_COMMAND} to fit it."
            )
            continue
        value_then = was[name]
        if not math.isclose(
            value_then, value_now, rel_tol=SAME_NUMBER, abs_tol=SAME_NUMBER
        ):
            sentences.append(
                f"This run declares a {_readable(name)} of {value_now:g}, but "
                f"the gains model's calibrated numbers were fit to "
                f"{value_then:g}. Until {files.REDERIVE_COMMAND} is re-run the "
                "model will not reproduce the target this run declares."
            )

    for name in was:
        if name not in now:
            sentences.append(
                f"The gains model's calibrated numbers were fit to a "
                f"{_readable(name)} target of {was[name]:g}, which this run "
                "no longer declares."
            )

    return sentences


def _vintage_sentences(
    calibration: RealizationCalibration,
    file_name: str,
    data_vintages: Mapping[str, str],
) -> list[str]:
    """Report fitted parameters whose recorded data vintages differ from this run's."""
    sentences = []
    for entry in calibration.entries:
        for name, vintage_then in entry.derived_under.items():
            vintage_now = data_vintages.get(name)
            if vintage_now is None:
                sentences.append(
                    f"The {_readable(entry.name)} in {file_name} was fitted against a "
                    f"{_readable(name)} vintage ({vintage_then}) that this run "
                    "does not use."
                )
            elif str(vintage_now) != str(vintage_then):
                sentences.append(
                    f"This run uses {_readable(name)} vintage {vintage_now}, "
                    f"but the {_readable(entry.name)} in {file_name} "
                    f"({entry.value:g}) was fitted against vintage {vintage_then}."
                )
    return sentences


@functools.cache
def _git_diff_names(
    commit: str,
    repo_root: str,
    source_folder: str,
) -> tuple[int | None, str, str]:
    """Run ``git diff --name-only`` once per commit, repository, and folder.

    Returns ``(returncode, stdout, stderr)``. When git cannot be invoked,
    ``returncode`` is ``None`` and ``stderr`` holds the OS error message.
    """
    try:
        finished = subprocess.run(
            [
                "git",
                "diff",
                "--name-only",
                f"{commit}..HEAD",
                "--",
                source_folder,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as problem:
        return (None, "", str(problem))
    return (finished.returncode, finished.stdout, finished.stderr)


def _code_sentences(
    derivation: DerivationRecord,
    repo_root: Path,
    source_folder: str,
) -> list[str]:
    """Report whether the gains model's source code has changed since the fit."""
    commit = derivation.git_commit
    if not commit or not str(commit).strip():
        return [
            (
                "The gains model's calibration record does not say which commit "
                "it was derived at, so whether the gains-model code has changed "
                "since cannot be checked."
            )
        ]

    commit = str(commit).strip()
    returncode, stdout, stderr = _git_diff_names(
        commit, str(repo_root), str(source_folder)
    )
    if returncode is None:
        return [
            (
                "The gains model's code could not be compared against the commit "
                f"it was calibrated at ({commit[:12]}): git would not run "
                f"({stderr})."
            )
        ]

    if returncode != 0:
        detail = stderr.strip().splitlines()
        reason = detail[0] if detail else "git gave no reason"
        return [
            (
                "The gains model's code could not be compared against the commit "
                f"it was calibrated at ({commit[:12]}): {reason}. That commit may "
                "no longer be in this repository."
            )
        ]

    changed = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not changed:
        return []

    listed = ", ".join(changed[:5])
    if len(changed) > 5:
        listed += f", and {len(changed) - 5} more"
    return [
        f"The gains model's code has changed in {len(changed)} file"
        + ("" if len(changed) == 1 else "s")
        + f" since it was calibrated at commit {commit[:12]}: {listed}. The "
        "calibrated numbers were fit to the model as it was then."
    ]


def uses_the_gains_machinery(behavior: BehaviorLeg) -> bool:
    """Return whether a resolved behavior leg enables the capital-gains model.

    A leg with ``kg_dynamics: none`` has an empty ``kg_dynamics`` mapping and
    skips its calibration check.
    """
    return behavior.runs_the_gains_model


# Printed above the findings when a run stops on a stale calibration.
GAINS_STALENESS_EXPLANATION = (
    "STALE CAPITAL-GAINS CALIBRATION\n\n"
    "This run declares targets or reads data vintages that the gains\n"
    "model's calibrated numbers were not derived under, so the model\n"
    "will not reproduce what this run says it believes.\n\n"
    "The fix is to re-run the calibrate command, which takes minutes:\n"
    "    taxmodel-calibrate\n\n"
    "To run on the stale numbers anyway, knowing why, add\n"
    "    --accept-stale-calibration"
)


def check_for_run(
    behavior: BehaviorLeg,
    data_vintages: Mapping[str, str],
    *,
    repo_root: Path | str | None = None,
) -> StalenessReport:
    """Check the capital-gains calibration for one scenario's behavior leg.

    This function collects findings and returns them without raising, so a
    multi-scenario runscript can gather every finding before calling
    ``raise_if_stopping``. A run that does not bind the gains machinery is not
    checked.
    """
    found = StalenessReport(explanation=GAINS_STALENESS_EXPLANATION)
    if not uses_the_gains_machinery(behavior):
        return found

    realization_path = files.file_named_by_behavior(
        behavior, files.REALIZATION_KEY, files.DEFAULT_REALIZATION_FILE
    )
    targets_path = files.file_named_by_behavior(
        behavior, files.TARGETS_KEY, files.DEFAULT_TARGETS_FILE
    )

    try:
        calibration = read_realization_file(realization_path)
    except RealizationFileError as problem:
        found.stops.append(
            "This run uses the capital-gains machinery, but its calibration "
            f"file could not be read: {problem}"
        )
        return found

    try:
        declared = target_definitions.read_targets(targets_path)
    except TargetsError as problem:
        found.stops.append(
            "This run uses the capital-gains machinery, but the targets it "
            "declares could not be read, so whether the calibrated numbers "
            f"still match them is unknown: {problem}"
        )
        return found

    root = Path(repo_root) if repo_root is not None else Path.cwd()
    found.stops.extend(_target_sentences(calibration.derivation, declared))
    found.stops.extend(
        _vintage_sentences(calibration, realization_path.name, data_vintages)
    )
    found.warnings.extend(
        _code_sentences(calibration.derivation, root, files.GAINS_MODEL_SOURCE_FOLDER)
    )
    return found
