"""Tests for the declared targets file and the consolidated realization file."""

from __future__ import annotations

import pytest
import yaml

from taxmodel.behavior.config import BehaviorLeg
from taxmodel.behavior.gains import settings as gains_settings
from taxmodel.calibration import cli, files, targets

VINTAGES = {"tax_data": "2026070814", "macro_projections": "2026110912"}


def test_the_targets_file_holds_the_declared_values_and_their_sources():
    declared = targets.read_targets(files.DEFAULT_TARGETS_FILE)

    assert declared.permanent_realization_elasticity.value == pytest.approx(-0.6)
    assert declared.transitory_realization_elasticity.value == pytest.approx(1.2)
    assert declared.permanent_realization_elasticity.source.strip()
    assert declared.transitory_realization_elasticity.source.strip()


def test_the_declared_targets_convert_to_semi_elasticities():
    """As semi-elasticities the two targets are -2.5210 and +5.042."""
    assert -0.6 / targets.TOP_RATE_DIVISOR == pytest.approx(-2.5210, abs=1e-4)
    assert 1.2 / targets.TOP_RATE_DIVISOR == pytest.approx(5.042, abs=1e-3)


def test_a_target_without_a_source_is_refused():
    with pytest.raises(targets.TargetsError, match="no source line"):
        targets.targets_from_mapping(
            {
                files.PERMANENT_TARGET: {"value": -0.6},
                files.TRANSITORY_TARGET: {"value": 1.2, "source": "someone, today"},
            }
        )


def test_a_target_the_gains_model_does_not_have_is_refused():
    with pytest.raises(targets.TargetsError, match="does not have"):
        targets.targets_from_mapping(
            {
                files.PERMANENT_TARGET: {"value": -0.6, "source": "a judgment"},
                files.TRANSITORY_TARGET: {"value": 1.2, "source": "a judgment"},
                "medium_run_realization_elasticity": {
                    "value": 0.1,
                    "source": "a judgment",
                },
            }
        )


def test_a_behavior_leg_can_point_at_its_own_beliefs():
    """A scenario may declare different targets and calibrate to them."""
    own = files.file_named_by_behavior(
        BehaviorLeg(
            name="custom",
            kg_dynamics={files.TARGETS_KEY: "config/elsewhere.yaml"},
        ),
        files.TARGETS_KEY,
        files.DEFAULT_TARGETS_FILE,
    )
    assert str(own) == "config/elsewhere.yaml"

    # A leg that disables the gains machinery falls back to the default targets file.
    assert (
        files.file_named_by_behavior(
            BehaviorLeg(name="none"),
            files.TARGETS_KEY,
            files.DEFAULT_TARGETS_FILE,
        )
        == files.DEFAULT_TARGETS_FILE
    )


def a_derivation() -> files.DerivationRecord:
    return files.DerivationRecord(
        derived_from=str(files.DEFAULT_TARGETS_FILE),
        targets={files.PERMANENT_TARGET: -0.6, files.TRANSITORY_TARGET: 1.2},
        achieved_moments={
            files.PERMANENT_TARGET: -0.5999,
            files.TRANSITORY_TARGET: 1.2001,
        },
        git_commit="0b00c9c0000000000000000000000000000000aa",
        date="2026-08-04",
        notes="Newton's method converged in 3 steps.",
    )


def test_realization_file_survives_a_round_trip(tmp_path):
    path = tmp_path / "realization.yaml"
    derivation = a_derivation()
    files.write_realization_file(
        path,
        elasticity=5.51,
        timeable_share=0.26,
        data_vintages=VINTAGES,
        derivation=derivation,
    )

    read_back = files.read_realization_file(path)

    assert read_back.elasticity == files.RealizationEntry(
        name="eta",
        value=5.51,
        derived_under=VINTAGES,
        set="2026-08-04",
    )
    assert read_back.timeable_share == files.RealizationEntry(
        name="timeable_share",
        value=0.26,
        derived_under=VINTAGES,
        set="2026-08-04",
    )
    assert read_back.derivation == derivation


def test_realization_file_records_derivation_once_and_keeps_per_entry_vintages(tmp_path):
    path = tmp_path / "realization.yaml"
    files.write_realization_file(
        path,
        elasticity=5.51,
        timeable_share=0.26,
        data_vintages=VINTAGES,
        derivation=a_derivation(),
    )
    text = path.read_text()

    assert "Generated file -- written by the calibrate command" in text
    body = yaml.safe_load(text)
    assert body["eta"]["derived_under"] == VINTAGES
    assert body["timeable_share"]["derived_under"] == VINTAGES
    assert "fitted_at" not in body["eta"]
    assert "fitted_at" not in body["timeable_share"]
    assert body["derivation"]["targets"][files.PERMANENT_TARGET] == pytest.approx(-0.6)
    assert body["derivation"]["achieved_moments"][
        files.TRANSITORY_TARGET
    ] == pytest.approx(1.2001)


def test_realization_file_is_readable_by_gains_settings(tmp_path):
    path = tmp_path / "realization.yaml"
    files.write_realization_file(
        path,
        elasticity=5.51,
        timeable_share=0.26,
        data_vintages=VINTAGES,
        derivation=a_derivation(),
    )

    loaded = gains_settings.read_fitted_calibration(path)
    assert loaded.elasticity == pytest.approx(5.51)
    assert loaded.timeable_share == pytest.approx(0.26)

    # The committed realization file is valid under both readers.
    committed = files.read_realization_file(files.DEFAULT_REALIZATION_FILE)
    committed_settings = gains_settings.read_fitted_calibration(
        files.DEFAULT_REALIZATION_FILE
    )
    assert committed_settings.elasticity == pytest.approx(committed.elasticity.value)
    assert committed_settings.timeable_share == pytest.approx(
        committed.timeable_share.value
    )


def test_realization_file_without_derivation_record_is_refused(tmp_path):
    path = tmp_path / "realization.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "eta": {"value": 5.5, "derived_under": VINTAGES},
                "timeable_share": {"value": 0.25, "derived_under": VINTAGES},
            }
        )
    )

    with pytest.raises(files.RealizationFileError, match="no derivation record"):
        files.read_realization_file(path)


def test_realization_file_without_required_vintages_is_refused(tmp_path):
    path = tmp_path / "realization.yaml"
    with pytest.raises(files.RealizationFileError, match="macro_projections"):
        files.write_realization_file(
            path,
            elasticity=5.5,
            timeable_share=0.25,
            data_vintages={"tax_data": "2026070814"},
            derivation=a_derivation(),
        )


def test_cli_writes_only_realization_file():
    parser = cli.build_parser()
    args = parser.parse_args([])
    assert args.realization_file == files.DEFAULT_REALIZATION_FILE
    assert not hasattr(args, "output")
    assert cli.main(["--dry-run"]) == 0


def test_cli_starts_from_existing_realization_file_or_falls_back_to_default(
    tmp_path, capsys
):
    existing = tmp_path / "custom_realization.yaml"
    files.write_realization_file(
        existing,
        elasticity=3.25,
        timeable_share=0.42,
        data_vintages=VINTAGES,
        derivation=a_derivation(),
    )

    assert cli.main(["--dry-run", "--realization-file", str(existing)]) == 0
    from_existing = capsys.readouterr().out
    assert f"Starting the solve at the values in {existing}:" in from_existing
    assert "realization elasticity 3.25 and timeable share 0.42." in from_existing

    missing = tmp_path / "not_yet_written.yaml"
    default_calibration = gains_settings.read_fitted_calibration(
        files.DEFAULT_REALIZATION_FILE
    )
    assert cli.main(["--dry-run", "--realization-file", str(missing)]) == 0
    from_default = capsys.readouterr().out
    assert (
        f"Starting the solve at the values in {files.DEFAULT_REALIZATION_FILE}:"
        in from_default
    )
    assert (
        f"realization elasticity {default_calibration.elasticity:.6g} "
        f"and timeable share {default_calibration.timeable_share:.6g}."
    ) in from_default
