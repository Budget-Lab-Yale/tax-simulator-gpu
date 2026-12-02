"""Calibration of the capital-gains model.

Declared realization elasticity targets live in :mod:`.targets`. The
``taxmodel-calibrate`` command (:mod:`.cli`) solves for the two internal
parameters that reproduce those targets using Newton's method (:mod:`.newton`)
on finite-difference sensitivities of the moments in :mod:`.kg_moments`. The
fitted parameters, their data vintages, and the solve record are written to a
single calibration file managed by :mod:`.files`. Before each model run,
:mod:`.staleness` checks whether the targets, data vintages, or gains-model
source code have changed since the fit.
"""

from .files import (
    DerivationRecord,
    RealizationCalibration,
    RealizationEntry,
    RealizationFileError,
    read_realization_file,
    write_realization_file,
)
from .newton import NewtonFailure, NewtonResult, NewtonSettings
from .staleness import check_for_run
from .targets import DeclaredTarget, KgDynamicsTargets, read_targets

__all__ = [
    "DeclaredTarget",
    "DerivationRecord",
    "KgDynamicsTargets",
    "NewtonFailure",
    "NewtonResult",
    "NewtonSettings",
    "RealizationCalibration",
    "RealizationEntry",
    "RealizationFileError",
    "check_for_run",
    "read_realization_file",
    "read_targets",
    "write_realization_file",
]
