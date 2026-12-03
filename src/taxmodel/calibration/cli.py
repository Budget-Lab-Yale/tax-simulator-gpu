"""The ``taxmodel-calibrate`` command.

Reads the declared realization targets and solves for the two parameters of
the capital-gains model (the realization elasticity ``eta`` and the
``timeable_share``) that reproduce them. Writes both parameters, the data
vintages they were fitted under, and the solve record to the realization
calibration file. Model runs never calibrate on their own.

Run from the repository root::

    uv run taxmodel-calibrate --config-root config/scenarios --economy ...

Because calibration solves the full model several times, run it in a Slurm
job on real data.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from taxmodel.behavior.gains.settings import read_fitted_calibration
from taxmodel.config import scenario as scenario_config

from . import baseline_economy, files, kg_moments, newton
from . import targets as target_definitions

# Economically valid bounds for the two parameters: the realization elasticity
# is a positive curvature parameter, and the timeable share is a fraction of a
# year's realizations between zero and one.
SENSIBLE_RANGES = ((0.0, 20.0), (0.0, 1.0))


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="taxmodel-calibrate",
        description=(
            "Solve for the two parameters of the capital-gains model that "
            "reproduce the declared realization targets and write the result "
            "to the realization calibration file."
        ),
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=files.DEFAULT_TARGETS_FILE,
        help="declared targets file to fit to",
    )
    parser.add_argument(
        "--realization-file",
        type=Path,
        default=files.DEFAULT_REALIZATION_FILE,
        help=(
            "realization calibration file to write, holding the fitted "
            "parameters, data vintages, and derivation record (also read for "
            "starting values if it already exists)"
        ),
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path("config/scenarios"),
        help="scenario configuration tree",
    )
    parser.add_argument(
        "--economy",
        default="",
        help=(
            "economy-leg alternative whose data vintages the calibration is "
            "derived under (default layer if omitted)"
        ),
    )
    parser.add_argument(
        "--behavior",
        default=baseline_economy.DEFAULT_BEHAVIOR_LEG,
        help=(
            "behavior-leg alternative for the baseline economy; must bind "
            "the capital-gains model and no other behavioral response"
        ),
    )
    parser.add_argument(
        "--first-year",
        type=int,
        default=baseline_economy.DEFAULT_FIRST_YEAR,
        help=(
            "opening year of the 31-year calibration window (the long-run "
            "moment is read ten years in)"
        ),
    )
    parser.add_argument(
        "--population-root",
        type=Path,
        default=None,
        help=(
            "bridge population folder to price (defaults to the Tax-Data "
            "vintage pinned by the economy leg)"
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=newton.NewtonSettings.tolerance,
        help="maximum allowed distance between a simulated moment and its target",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=newton.NewtonSettings.max_iterations,
        help="maximum Newton iterations before stopping; each runs the model five times",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="read and report the targets, then stop without running the model",
    )
    return parser


def _data_vintages(config_root: Path, economy: str) -> dict[str, str]:
    """Return the upstream data vintages pinned by the economy leg."""
    layer = scenario_config.load_defaults(config_root, "economy")
    resolved = scenario_config.resolve(config_root, layer, economy or None)
    return scenario_config.interface_vintages(resolved)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    declared = target_definitions.read_targets(args.targets)
    print(f"Declared targets, read from {args.targets}:")
    for name, entry in (
        (files.PERMANENT_TARGET, declared.permanent_realization_elasticity),
        (files.TRANSITORY_TARGET, declared.transitory_realization_elasticity),
    ):
        print(f"  {name.replace('_', ' ')}: {entry.value:g} ({entry.source})")
    print(
        "The permanent target is measured "
        f"{target_definitions.PERMANENT_HORIZON_YEARS} years out under a "
        f"{target_definitions.PERMANENT_SHOCK_SIZE:.2%} rise in the rate on "
        "gains; the transitory target is measured in the year a rise is "
        "announced. Both are converted through the "
        f"{target_definitions.TOP_RATE_DIVISOR:g} top-rate divisor."
    )

    # Start Newton's method at the values in the file this run will overwrite,
    # if it exists; otherwise at the values in the default calibration file.
    starting_file = (
        args.realization_file
        if args.realization_file.is_file()
        else files.DEFAULT_REALIZATION_FILE
    )
    starting_values = read_fitted_calibration(starting_file)
    print(
        f"Starting the solve at the values in {starting_file}: "
        f"realization elasticity {starting_values.elasticity:.6g} and timeable share "
        f"{starting_values.timeable_share:.6g}."
    )

    vintages = _data_vintages(args.config_root, args.economy)
    print(
        "Data vintages in force: "
        + (
            ", ".join(f"{name} {value}" for name, value in sorted(vintages.items()))
            or "none recorded"
        )
    )

    if args.dry_run:
        print("Dry run: stopping before the model runs.")
        return 0

    economy = baseline_economy.build_moment_scenarios(
        config_root=args.config_root,
        economy=args.economy,
        behavior=args.behavior,
        first_year=args.first_year,
        population_root=args.population_root,
    )
    for line in baseline_economy.describe(economy):
        print(line)
    scenarios = economy.scenarios

    settings = newton.NewtonSettings(
        tolerance=args.tolerance,
        max_iterations=args.max_iterations,
    )
    try:
        result = newton.solve(
            kg_moments.moment_evaluation(scenarios),
            targets=declared.as_pair(),
            start=(starting_values.elasticity, starting_values.timeable_share),
            settings=settings,
            parameter_names=target_definitions.PARAMETER_NAMES,
            moment_names=target_definitions.MOMENT_NAMES,
            sensible_ranges=SENSIBLE_RANGES,
            report=print,
        )
    except newton.NewtonFailure as failure:
        print(str(failure), file=sys.stderr)
        print("Nothing was written; the calibration file is unchanged.", file=sys.stderr)
        return 1

    from taxmodel.config import manifest  # imported here; no other path needs it

    elasticity, timeable_share = result.parameters
    derivation = files.DerivationRecord(
        derived_from=str(args.targets),
        targets=declared.as_record(),
        achieved_moments=dict(
            zip(target_definitions.MOMENT_NAMES, result.moments, strict=True)
        ),
        git_commit=manifest.git_state(Path.cwd()).get("commit"),
        date=files.today(),
        notes=(
            f"Newton's method converged in {result.iterations} "
            + ("step" if result.iterations == 1 else "steps")
            + "; the furthest a moment finished from its target was "
            + f"{result.worst_residual:.3g}."
        ),
    )

    files.write_realization_file(
        args.realization_file,
        elasticity=elasticity,
        timeable_share=timeable_share,
        data_vintages=economy.vintages,
        derivation=derivation,
    )
    print(
        f"Wrote {args.realization_file}: realization elasticity "
        f"{elasticity:.6g} (a change of "
        f"{elasticity - starting_values.elasticity:+.6g}) and timeable share "
        f"{timeable_share:.6g} (a change of "
        f"{timeable_share - starting_values.timeable_share:+.6g})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
