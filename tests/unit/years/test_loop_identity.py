"""A law compiled in a batch gives the same answers as the law compiled alone.

The test runs at unit-test scale: three hand-written households over two years, with the laws
compiled from the repository's own configuration tree. For each law it runs the
frame steps and the whole calculator chain twice — once with the law compiled on
its own, once with the same law compiled in a batch that forces it into a wider
layout — and requires the two to agree exactly, column by column.

The three laws are picked because they disagree about shapes. Baseline law has
no wealth tax and states the twelve-bracket estate schedule;
`public/estate_2009` restores the fourteen-bracket 2009 schedule; and
`public/wealth_tax_warren` adds a three-bracket wealth tax stated per filing
status. Compiled together they widen each other in both of the ways a batch can:
a parameter written out per filing status, and a schedule given more columns.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from taxmodel.config.law_layers import resolve_law
from taxmodel.law.batch import FRAME_LAW_COLUMNS, compile_batch
from taxmodel.law.compile import compile_resolved
from taxmodel.law.indexes import index_table_from_frame
from taxmodel.scenario import law_by_year, provenance
from taxmodel.taxes import statutory_order
from tests.conftest import CONFIG_ROOT, INDEX_TABLE

# The cache-clearing fixture is autouse in whichever module imports it, which
# is why it is imported by name here rather than written out again.
from .test_integration import (
    YEARS,
    release_compiled_programs_after_each_test,  # noqa: F401
    synthetic_population,
)

LAWS = (None, "public/estate_2009", "public/wealth_tax_warren")


@pytest.fixture(scope="module")
def run_inputs():
    """Everything a year of the model needs besides the law."""
    from taxmodel.frame import build_frame
    from taxmodel.years import one_year

    growth, _source = provenance.index_series(index_table=INDEX_TABLE)
    estate_params, cluster_cap = provenance.read_estate_bridge()
    population = synthetic_population()
    builder = build_frame.make_frame_builder(growth, cluster_cap)
    by_year = one_year.population_arrays_for_years(population, YEARS)
    return {
        "index_table": index_table_from_frame(pd.read_csv(INDEX_TABLE)),
        "estate_params": estate_params,
        "builder": builder,
        "years_arrays": [
            {name: value[i] for name, value in by_year.items()}
            for i in range(len(YEARS))
        ],
    }


def one_year(law, run_inputs, year_index: int):
    """The frame and the tax results for one year under one compiled law."""
    year = YEARS[year_index]
    arrays = run_inputs["years_arrays"][year_index]
    annual = law_by_year.bind_annual_laws(law.values, law.years, [year]).by_year[0]
    read = annual.for_records(arrays["filing_status"])
    frame = run_inputs["builder"](
        arrays, read, jnp.asarray(float(year)), apply_adjusters=False
    )
    taxes = statutory_order.run_taxes(frame, read.calculator, run_inputs["estate_params"])
    return annual, frame, taxes


@pytest.fixture(scope="module")
def compiled(run_inputs):
    """Each law compiled on its own, and the three compiled as one batch."""
    index_table = run_inputs["index_table"]
    alone = [
        compile_resolved(resolve_law(CONFIG_ROOT, name), YEARS, index_table)
        for name in LAWS
    ]
    batch = compile_batch(
        [resolve_law(CONFIG_ROOT, name) for name in LAWS], YEARS, index_table
    )
    return alone, batch


def test_the_three_laws_really_differ_in_schedule_width(compiled):
    """Verify the fixture laws disagree on bracket counts before checking shared shapes."""
    alone, _batch = compiled
    baseline, estate_2009, wealth_tax = alone

    assert baseline.schema["estate.brackets"].slots_used == 12
    assert estate_2009.schema["estate.brackets"].slots_used == 14
    assert baseline.schema["wealth.brackets"].slots_used == 1
    assert wealth_tax.schema["wealth.brackets"].slots_used == 3


def test_every_law_in_the_batch_presents_the_same_shapes(compiled, run_inputs):
    """One program per batch means one set of argument shapes for the batch."""
    _alone, batch = compiled
    signatures = []
    for law in batch.laws:
        for year_index in range(len(YEARS)):
            annual, _frame, _taxes = one_year(law, run_inputs, year_index)
            assert tuple(annual.frame_columns) == FRAME_LAW_COLUMNS
            leaves, structure = jax.tree.flatten(annual)
            signatures.append((structure, tuple(leaf.shape for leaf in leaves)))
    assert len(set(signatures)) == 1


@pytest.mark.parametrize("law_index", range(len(LAWS)))
def test_a_law_gives_the_same_numbers_alone_and_in_a_batch(
    compiled, run_inputs, law_index
):
    alone, batch = compiled
    for year_index in range(len(YEARS)):
        _annual, frame_alone, taxes_alone = one_year(
            alone[law_index], run_inputs, year_index
        )
        _annual, frame_batched, taxes_batched = one_year(
            batch.laws[law_index], run_inputs, year_index
        )
        label = f"{LAWS[law_index] or 'baseline'} in {YEARS[year_index]}"

        assert taxes_alone.keys() == taxes_batched.keys()
        for name, value in taxes_alone.items():
            np.testing.assert_array_equal(
                np.asarray(taxes_batched[name]),
                np.asarray(value),
                err_msg=f"{label}: {name}",
            )

        assert frame_alone.keys() == frame_batched.keys()
        for name, value in frame_alone.items():
            np.testing.assert_array_equal(
                np.asarray(frame_batched[name]),
                np.asarray(value),
                err_msg=f"{label}: {name}",
            )
