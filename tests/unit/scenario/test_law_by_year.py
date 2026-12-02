"""Direct binding of the ten frame law columns from compiled law arrays."""

from __future__ import annotations

import numpy as np
import pytest

from taxmodel.frame import steps_jax
from taxmodel.law.batch import FRAME_LAW_COLUMNS
from taxmodel.scenario import law_by_year

YEARS = (2026, 2027)
MAX_SLOTS = 4


def _synthetic_frame_values() -> dict[str, np.ndarray]:
    """Minimal compiled-law value arrays covering all ten frame law columns."""
    values: dict[str, np.ndarray] = {}
    for index, name in enumerate(FRAME_LAW_COLUMNS):
        array = np.full(
            (len(YEARS), steps_jax.N_FILING_STATUSES, MAX_SLOTS), np.nan, dtype=np.float64
        )
        array[:, :, 0] = float(index + 1)
        values[name] = array
    return values


def test_frame_columns_read_the_exact_ten_scalar_fields():
    values = _synthetic_frame_values()
    bound = law_by_year.annual_frame_law_columns_for_years(values, YEARS, YEARS)

    assert tuple(bound) == FRAME_LAW_COLUMNS
    for index, name in enumerate(FRAME_LAW_COLUMNS):
        assert bound[name].shape == (len(YEARS), steps_jax.N_FILING_STATUSES)
        assert bound[name].dtype == np.float64
        np.testing.assert_array_equal(bound[name], float(index + 1))


@pytest.mark.parametrize("column", ["item.salt_limit", "corp.rate"])
def test_multi_slot_frame_law_column_is_refused(column):
    """A graduated schedule in a scalar frame column must raise rather than reading slot 0."""
    values = _synthetic_frame_values()
    values[column][:, :, 1] = 0.25

    with pytest.raises(ValueError, match=column):
        law_by_year.annual_frame_law_columns_for_years(values, YEARS, YEARS)


@pytest.mark.parametrize("column", ["item.salt_limit", "corp.rate"])
def test_missing_required_frame_law_column_is_refused(column):
    """Missing a required column such as item.salt_limit must fail rather than filling NaN."""
    values = _synthetic_frame_values()
    del values[column]

    with pytest.raises(ValueError, match=column):
        law_by_year.annual_frame_law_columns_for_years(values, YEARS, YEARS)


def test_missing_repeal_hoh_defaults_to_zero():
    """Head-of-household repeal defaults to zero when absent from a minimal synthetic law."""
    values = _synthetic_frame_values()
    del values["filing.repeal_hoh"]

    bound = law_by_year.annual_frame_law_columns_for_years(values, YEARS, YEARS)
    assert tuple(bound) == FRAME_LAW_COLUMNS
    np.testing.assert_array_equal(
        bound["filing.repeal_hoh"],
        np.zeros((len(YEARS), steps_jax.N_FILING_STATUSES), dtype=np.float64),
    )


def test_nan_already_present_in_slot_zero_passes_through():
    """NaN values already present in compiled arrays pass through without raising."""
    values = _synthetic_frame_values()
    values["corp.rate"][0, :, 0] = np.nan

    bound = law_by_year.annual_frame_law_columns_for_years(values, YEARS, YEARS)
    assert np.all(np.isnan(bound["corp.rate"][0]))
    assert np.all(np.isfinite(bound["corp.rate"][1]))


def test_requesting_an_uncovered_year_is_refused():
    values = _synthetic_frame_values()
    with pytest.raises(ValueError, match="2028"):
        law_by_year.annual_frame_law_columns_for_years(values, YEARS, (2026, 2028))
