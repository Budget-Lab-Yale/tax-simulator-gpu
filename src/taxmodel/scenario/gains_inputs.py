"""The capital-gains model's household inputs, read from the population data.

The age cells the gains model runs on (the stock of unrealized gain, the gains
realized under baseline law, mortality, and the chance an estate goes to
charity) describe the population as Tax-Data reports it, before any year is
simulated.

This module builds one frame of households per run year from the population
block, carrying the columns the cell aggregation and the rate averaging read.
The per-record arithmetic is the same as
``frame/steps_jax.add_capital_gains_record_attributes`` inside the compiled
program:

- **the stock of unrealized gain** is market value less cost basis over the
  five tracked asset classes, each class floored at zero, a missing pair
  counting as nothing;
- **the chance the household dies this year** is the chance both spouses die
  on a joint return, and the filer's own chance otherwise, scaled down in
  clusters of replicated donor records by the estate tax's cap on their
  expected deaths (``frame/steps_jax.calc_estate_mortality``);
- **the chance of being widowed at death** comes from the age-and-sex table
  and is zero for anyone married, divorced, or filing other than singly;
- **the gross estate** the charitable-bequest logit reads is the sum of the
  balance-sheet asset columns.

Nothing here depends on a simulated frame, so the gains recurrence can run
before any year is simulated.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from taxmodel.behavior.kg.applier import DEPENDENT_FILER_COLUMN
from taxmodel.frame import widowhood
from taxmodel.frame.build_frame import DONOR_CLUSTER_GROSS_ESTATE_FLOOR
from taxmodel.frame.population import PopulationSource
from taxmodel.frame.steps_jax import (
    CAPITAL_GAINS_BASIS_COLS,
    CAPITAL_GAINS_VALUE_COLS,
    ESTATE_ASSET_COLS,
    FILING_JOINT,
    calc_estate_mortality,
)

# The Tax-Data columns this module reads off the population block. A missing
# column is an error.
POPULATION_COLUMNS: tuple[str, ...] = (
    "weight",
    "kg_lt",
    "age1",
    "age2",
    "filing_status",
    "male1",
    "divorce_year",
    "q_death1",
    "q_death2",
    *CAPITAL_GAINS_VALUE_COLS,
    *CAPITAL_GAINS_BASIS_COLS,
    *(name for name in ESTATE_ASSET_COLS if name not in CAPITAL_GAINS_VALUE_COLS),
)


@jax.jit
def _estate_mortality_and_gross(
    estate_columns: dict[str, jnp.ndarray],
    cluster_death_weight_cap: jnp.ndarray,
    cluster_floor: jnp.ndarray,
    valid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Donor-cluster mortality scale and gross estate for one year."""
    result = calc_estate_mortality(
        estate_columns,
        cluster_death_weight_cap,
        cluster_floor,
        valid,
    )
    return result["donor_cluster_scale"], result["estate_economic_gross"]


def host_records_by_year(
    population: PopulationSource,
    years: Sequence[int],
    cluster_death_weight_cap: float,
    shares: widowhood.WidowhoodShares | None = None,
) -> list[dict[str, np.ndarray]]:
    """One frame of households per run year, from the population block alone.

    ``cluster_death_weight_cap`` is the estate bridge's cap on the expected
    deaths in a cluster of replicated donor records.

    Each frame carries the columns the gains model's cell aggregation and rate
    averaging read (``behavior/kg/prepass.py``): the identifying columns, the
    three derived facts described in the module header, and the value and
    basis of the five tracked asset classes. Households the year's validity
    mask excludes carry a weight of zero, so they add nothing to any cell.
    """
    missing = sorted(set(POPULATION_COLUMNS) - set(population.field_names))
    if missing:
        raise ValueError(
            "the population block is missing columns the capital-gains model "
            "reads: " + ", ".join(missing)
        )
    if shares is None:
        shares = widowhood.read_widowhood_shares()
    # A population without dep_status has no dependent filers.
    has_dependent_flag = DEPENDENT_FILER_COLUMN in population.field_names
    columns_read = POPULATION_COLUMNS + (
        (DEPENDENT_FILER_COLUMN,) if has_dependent_flag else ()
    )

    cap = jnp.asarray(float(cluster_death_weight_cap), dtype=jnp.float64)
    floor = jnp.asarray(DONOR_CLUSTER_GROSS_ESTATE_FLOOR, dtype=jnp.float64)
    estate_column_names = (
        "weight",
        "filing_status",
        "q_death1",
        "q_death2",
        *ESTATE_ASSET_COLS,
    )

    frames: list[dict[str, np.ndarray]] = []
    for year in years:
        # One year at a time, and only the columns below, so that a run whose
        # population is read from disk does not hold every year's households.
        one_year = population.year(int(year), columns=columns_read)
        valid = np.asarray(one_year.valid, dtype=bool)
        cols = {name: one_year.values_as_float(name) for name in columns_read}

        values = np.stack([cols[name] for name in CAPITAL_GAINS_VALUE_COLS], axis=1)
        bases = np.stack([cols[name] for name in CAPITAL_GAINS_BASIS_COLS], axis=1)
        gain_by_class = np.nan_to_num(values - bases, nan=0.0)
        gain_stock = np.maximum(gain_by_class, 0.0).sum(axis=1)

        filing_status = cols["filing_status"]
        own_death = cols["q_death1"]
        spouse_death = cols["q_death2"]
        both_die = (filing_status == FILING_JOINT) & ~np.isnan(spouse_death)
        mortality = np.nan_to_num(
            np.where(both_die, own_death * spouse_death, own_death), nan=0.0
        )
        estate_columns = {
            name: jnp.asarray(cols[name]) for name in estate_column_names
        }
        donor_cluster_scale, estate_gross = jax.device_get(
            _estate_mortality_and_gross(
                estate_columns,
                cap,
                floor,
                jnp.asarray(valid),
            )
        )
        mortality = np.where(valid, mortality * donor_cluster_scale, 0.0)

        age = cols["age1"]
        age = np.where(np.isnan(age), shares.band_lower_bounds[0], age)
        is_male = np.nan_to_num(cols["male1"], nan=0.0) == 1
        unmarried = np.isin(filing_status, widowhood.UNMARRIED_FILING_STATUSES)
        never_divorced = np.isnan(cols["divorce_year"])
        p_widow = np.where(
            unmarried & never_divorced, shares.for_age_and_sex(age, is_male), 0.0
        )

        frame: dict[str, np.ndarray] = {
            "weight": np.where(valid, cols["weight"], 0.0),
            "kg_lt": np.nan_to_num(cols["kg_lt"], nan=0.0),
            "age1": age,
            "age2": np.nan_to_num(cols["age2"], nan=0.0),
            "filing_status": filing_status,
            DEPENDENT_FILER_COLUMN: (
                np.nan_to_num(cols[DEPENDENT_FILER_COLUMN], nan=0.0)
                if has_dependent_flag
                else np.zeros_like(filing_status)
            ),
            "m_household": mortality,
            "p_widow": p_widow,
            "unrealized_gain_stock": gain_stock,
            "estate_economic_gross": np.asarray(estate_gross, dtype=np.float64),
        }
        for name in (*CAPITAL_GAINS_VALUE_COLS, *CAPITAL_GAINS_BASIS_COLS):
            frame[name] = cols[name]
        frames.append(frame)
    return frames


__all__ = ["POPULATION_COLUMNS", "host_records_by_year"]
