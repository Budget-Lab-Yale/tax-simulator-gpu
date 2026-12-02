"""Standalone estate calculator built by scenario/prepare.make_calculators."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from taxmodel.reporting import estate_allocator_jax
from taxmodel.scenario import prepare
from taxmodel.taxes import law_for_calculators
from taxmodel.years import worlds
from tests.unit.taxes.conftest import (
    ESTATE_MEASUREMENT,
    YEAR,
    LawStandIn,
    synthetic_records,
)


def test_estate_calculator_matches_full_tax_calculator_bitwise(compiled_baseline):
    """The standalone estate calculator produces the same four estate columns
    as run_taxes, including after a §2053 deduction is applied."""
    values, years = compiled_baseline
    filing_status = np.array([1, 2])
    law = LawStandIn(
        law_for_calculators.bind_year(values, years, YEAR).for_records(filing_status)
    )
    taxes, _prices, _taxes_and_prices, estate_calculator, _double_run = (
        prepare.make_calculators([law], [YEAR], ESTATE_MEASUREMENT)
    )

    records = synthetic_records(
        filing_status,
        **{"value.equities": [40_000_000.0, 50_000_000.0]},
        q_death2=[0.0, 0.02],
    )
    deduction = jnp.array([2_000_000.0, 3_000_000.0], dtype=jnp.float64)
    with_deduction = {**records, worlds.ESTATE_DEDUCTION_COLUMN: deduction}

    full = taxes(with_deduction, law)
    direct = estate_calculator(with_deduction, law)

    assert set(direct) == set(estate_allocator_jax.ESTATE_RESULT_COLUMNS)
    for column in estate_allocator_jax.ESTATE_RESULT_COLUMNS:
        np.testing.assert_array_equal(np.asarray(direct[column]), np.asarray(full[column]))


def test_estate_calculator_returns_empty_without_estate_params(compiled_baseline):
    """When estate_params is None, the estate calculator returns no columns."""
    values, years = compiled_baseline
    law = LawStandIn(
        law_for_calculators.bind_year(values, years, YEAR).for_records(np.array([1]))
    )
    _taxes, _prices, _taxes_and_prices, estate_calculator, _double_run = (
        prepare.make_calculators([law], [YEAR], None)
    )

    assert estate_calculator(synthetic_records([1]), law) == {}
