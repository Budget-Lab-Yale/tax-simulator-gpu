"""Staleness checks for the capital-gains model's calibration."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from taxmodel.behavior.config import BehaviorLeg
from taxmodel.calibration import files, staleness
from taxmodel.config.errors import StaleCalibrationError

REPO_ROOT = Path(__file__).resolve().parents[3]

# Two real commits in this repository's history. The gains model's source
# folder changed between them: 057b598 merged the bathtub stepper, and
# 0b00c9c reworked the schedule bundle both halves read.
BEFORE_THE_GAINS_MODEL_CHANGED = "057b598"

VINTAGES = {"tax_data": "2026070814", "macro_projections": "2026022522"}

# Fitted parameter values written into test realization files.
ELASTICITY = 1.6342
TIMEABLE_SHARE = 0.2452


def current_commit() -> str:
    finished = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return finished.stdout.strip()


def derivation(commit: str | None, targets_fit_to=None) -> files.DerivationRecord:
    return files.DerivationRecord(
        targets=targets_fit_to
        or {files.PERMANENT_TARGET: -0.6, files.TRANSITORY_TARGET: 1.2},
        git_commit=commit,
        date="2026-08-04",
    )


def behavior_leg(
    tmp_path,
    record: files.DerivationRecord,
    permanent: float = -0.6,
    transitory: float = 1.2,
    realization_vintages=None,
):
    """Build a resolved behavior leg pointing at temporary targets and
    realization files in ``tmp_path``."""
    targets_path = tmp_path / "targets.yaml"
    targets_path.write_text(
        f"{files.PERMANENT_TARGET}:\n"
        f"  value: {permanent}\n"
        "  source: a judgment, for the test\n"
        f"{files.TRANSITORY_TARGET}:\n"
        f"  value: {transitory}\n"
        "  source: a judgment, for the test\n"
    )
    realization_path = tmp_path / "realization.yaml"
    files.write_realization_file(
        realization_path,
        elasticity=ELASTICITY,
        timeable_share=TIMEABLE_SHARE,
        data_vintages=dict(
            VINTAGES if realization_vintages is None else realization_vintages
        ),
        derivation=record,
    )
    return BehaviorLeg(
        name="test",
        kg_dynamics={
            files.TARGETS_KEY: str(targets_path),
            files.REALIZATION_KEY: str(realization_path),
        },
    )


def test_the_fitted_numbers_carry_the_vintages_they_were_fitted_under(tmp_path):
    behavior = behavior_leg(tmp_path, derivation(current_commit()))

    loaded = files.read_realization_file(behavior.kg_dynamics[files.REALIZATION_KEY])

    assert [entry.name for entry in loaded.entries] == ["eta", "timeable_share"]
    for entry in loaded.entries:
        assert entry.derived_under == VINTAGES


def test_a_run_on_the_data_the_fitted_numbers_were_fitted_under_passes(tmp_path):
    behavior = behavior_leg(tmp_path, derivation(current_commit()))

    found = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)

    assert found.stops == []


def test_a_fitted_number_fitted_under_other_data_stops_the_run(tmp_path):
    doctored = dict(VINTAGES, tax_data="2031010100")
    behavior = behavior_leg(
        tmp_path, derivation(current_commit()), realization_vintages=doctored
    )

    found = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)

    assert len(found.stops) == 2
    assert all("was fitted against vintage 2031010100" in line for line in found.stops)
    with pytest.raises(StaleCalibrationError):
        found.raise_if_stopping()


def test_nothing_has_moved_and_the_check_says_nothing(tmp_path):
    behavior = behavior_leg(tmp_path, derivation(current_commit()))

    found = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)

    assert found.stops == []
    assert found.warnings == []


def test_a_changed_target_gets_one_sentence_naming_it(tmp_path):
    behavior = behavior_leg(tmp_path, derivation(current_commit()), permanent=-0.8)

    found = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)

    assert len(found.stops) == 1
    assert "permanent realization elasticity" in found.stops[0]
    assert "-0.8" in found.stops[0] and "-0.6" in found.stops[0]


def test_a_changed_data_vintage_gets_one_sentence_for_each_number(tmp_path):
    behavior = behavior_leg(tmp_path, derivation(current_commit()))

    found = staleness.check_for_run(
        behavior, {**VINTAGES, "tax_data": "2026080114"}, repo_root=REPO_ROOT
    )

    assert len(found.stops) == 2
    for line in found.stops:
        assert "tax data" in line
        assert "2026080114" in line and "2026070814" in line
    assert any("eta in realization.yaml" in line for line in found.stops)
    assert any("timeable share in realization.yaml" in line for line in found.stops)


def test_a_new_vintage_of_an_input_the_fit_does_not_use_does_not_stop_the_run(
    tmp_path,
):
    """Only the Tax-Data and Macro-Projections vintages enter the fit."""
    behavior = behavior_leg(tmp_path, derivation(current_commit()))
    run_vintages = {
        **VINTAGES,
        "off_model_estimates": "20270101",
        "cost_recovery_simulator": "202701011200",
    }

    found = staleness.check_for_run(behavior, run_vintages, repo_root=REPO_ROOT)

    assert found.stops == []


def test_changed_gains_model_code_gets_one_sentence_naming_the_files(tmp_path):
    """Exercised against this repository's real history."""
    behavior = behavior_leg(tmp_path, derivation(BEFORE_THE_GAINS_MODEL_CHANGED))

    found = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)

    assert found.stops == []
    assert len(found.warnings) == 1
    assert "code has changed" in found.warnings[0]
    assert "src/taxmodel/behavior/kg/" in found.warnings[0]
    assert BEFORE_THE_GAINS_MODEL_CHANGED in found.warnings[0]


def test_a_missing_commit_is_said_out_loud_rather_than_crashing(tmp_path):
    behavior = behavior_leg(tmp_path, derivation(None))

    found = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)

    assert found.stops == []
    assert len(found.warnings) == 1
    assert "does not say which commit" in found.warnings[0]


def test_a_commit_this_repository_does_not_have_is_said_out_loud(tmp_path):
    behavior = behavior_leg(
        tmp_path, derivation("0123456789abcdef0123456789abcdef01234567")
    )

    found = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)

    assert found.stops == []
    assert len(found.warnings) == 1
    assert "could not be compared" in found.warnings[0]


def test_all_three_kinds_of_drift_are_reported_together(tmp_path):
    behavior = behavior_leg(
        tmp_path,
        derivation(BEFORE_THE_GAINS_MODEL_CHANGED),
        permanent=-0.8,
        transitory=1.5,
    )

    found = staleness.check_for_run(
        behavior, {"tax_data": "2026080114"}, repo_root=REPO_ROOT
    )

    # Two targets moved. For each of the two fitted numbers, the Tax-Data
    # vintage moved and the Macro-Projections vintage is missing, giving
    # four more stop findings. Code drift produces one warning.
    assert len(found.stops) == 6
    assert len(found.warnings) == 1


def test_a_run_with_the_gains_machinery_off_is_never_checked():
    """A run that does not use the gains model is not checked against its calibration."""
    assert staleness.check_for_run(BehaviorLeg(name="none"), VINTAGES).clean
    assert staleness.check_for_run(
        BehaviorLeg(name="margins_only", margins={"charity": {"elasticity": -0.5}}),
        VINTAGES,
    ).clean


def test_a_run_that_cannot_find_its_calibrated_numbers_stops(tmp_path):
    behavior = BehaviorLeg(
        name="test",
        kg_dynamics={
            files.TARGETS_KEY: str(files.DEFAULT_TARGETS_FILE),
            files.REALIZATION_KEY: str(tmp_path / "not_there.yaml"),
        },
    )

    said = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)

    assert len(said.stops) == 1
    assert said.warnings == []
    assert "could not be read" in said.stops[0]
    assert files.REDERIVE_COMMAND in said.stops[0]


def test_a_run_reads_the_targets_and_realization_file_its_behavior_leg_names(tmp_path):
    realization_path = tmp_path / "realization.yaml"
    files.write_realization_file(
        realization_path,
        elasticity=ELASTICITY,
        timeable_share=TIMEABLE_SHARE,
        data_vintages=VINTAGES,
        derivation=derivation(current_commit()),
    )
    behavior = BehaviorLeg(
        name="test",
        kg_dynamics={
            files.TARGETS_KEY: str(files.DEFAULT_TARGETS_FILE),
            files.REALIZATION_KEY: str(realization_path),
        },
    )

    # The default targets file declares -0.6 and +1.2, matching the derivation
    # record at HEAD and VINTAGES, so the report is clean.
    assert staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT).clean


# --------------------------------------------------------------------------
# Stop vs warning behavior
# --------------------------------------------------------------------------


def test_a_changed_target_stops_the_run_and_names_the_fix(tmp_path):
    realization_path = tmp_path / "realization.yaml"
    files.write_realization_file(
        realization_path,
        elasticity=ELASTICITY,
        timeable_share=TIMEABLE_SHARE,
        data_vintages=VINTAGES,
        derivation=derivation(current_commit()),
    )
    targets_path = tmp_path / "targets.yaml"
    targets_path.write_text(
        f"{files.PERMANENT_TARGET}:\n"
        "  value: -0.4\n"
        "  source: a judgment, for the test\n"
        f"{files.TRANSITORY_TARGET}:\n"
        "  value: 1.2\n"
        "  source: a judgment, for the test\n"
    )
    behavior = BehaviorLeg(
        name="test",
        kg_dynamics={
            files.TARGETS_KEY: str(targets_path),
            files.REALIZATION_KEY: str(realization_path),
        },
    )

    found = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)

    assert found.stops, "a changed target must stop the run"
    with pytest.raises(StaleCalibrationError, match="accept-stale-calibration"):
        found.raise_if_stopping()

    found.raise_if_stopping(accept_stale=True)


def test_a_changed_data_vintage_stops_the_run(tmp_path):
    realization_path = tmp_path / "realization.yaml"
    files.write_realization_file(
        realization_path,
        elasticity=ELASTICITY,
        timeable_share=TIMEABLE_SHARE,
        data_vintages=VINTAGES,
        derivation=derivation(current_commit()),
    )
    behavior = BehaviorLeg(
        name="test",
        kg_dynamics={
            files.TARGETS_KEY: str(files.DEFAULT_TARGETS_FILE),
            files.REALIZATION_KEY: str(realization_path),
        },
    )
    moved = {name: "9999999999" for name in VINTAGES}

    found = staleness.check_for_run(behavior, moved, repo_root=REPO_ROOT)

    assert found.stops
    with pytest.raises(StaleCalibrationError):
        found.raise_if_stopping()


def test_changed_gains_model_code_only_warns(tmp_path):
    realization_path = tmp_path / "realization.yaml"
    files.write_realization_file(
        realization_path,
        elasticity=ELASTICITY,
        timeable_share=TIMEABLE_SHARE,
        data_vintages=VINTAGES,
        derivation=derivation("HEAD~1"),
    )
    behavior = BehaviorLeg(
        name="test",
        kg_dynamics={
            files.TARGETS_KEY: str(files.DEFAULT_TARGETS_FILE),
            files.REALIZATION_KEY: str(realization_path),
        },
    )

    found = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)

    assert found.stops == []
    found.raise_if_stopping()


def test_git_diff_runs_once_per_commit_across_scenarios(tmp_path, monkeypatch):
    """Multi-scenario sweeps run git diff once per unique derivation commit."""
    behavior = behavior_leg(tmp_path, derivation(current_commit()))
    calls = 0
    real_run = subprocess.run

    def counting_run(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_run(*args, **kwargs)

    staleness._git_diff_names.cache_clear()
    monkeypatch.setattr(staleness.subprocess, "run", counting_run)
    try:
        for _ in range(3):
            found = staleness.check_for_run(behavior, VINTAGES, repo_root=REPO_ROOT)
            assert found.clean
        assert calls == 1
    finally:
        staleness._git_diff_names.cache_clear()
