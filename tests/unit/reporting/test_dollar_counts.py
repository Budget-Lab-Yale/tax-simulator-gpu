"""A rounding residual must not give a published count a whole survey weight."""

import jax
import numpy as np

from taxmodel.reporting import device_sums, tax_totals


def test_dollar_counts_use_absolute_cents_before_weighting_and_preserve_sums():
    # The first two units stand for a large population. Their dollar amounts
    # contribute to the sum, even though neither reaches one cent per unit.
    weights = np.array([500_000, 100_000, 2, 4, 8, 16, 32], dtype=float)
    population = {
        "weight": weights,
        "dep_status": np.zeros_like(weights),
        "n_dep": np.zeros_like(weights),
    }
    amounts = np.array([1e-13, -0.009, 0.01, -0.01, 0, 1.23, 1.0])
    filers = np.array([1, 1, 1, 1, 1, 1, 0])
    reported = {
        "filer_recomputed": filers,
        "simple_filer": np.zeros_like(weights),
        "pmt_iit_nonwithheld": amounts,
        "kg_pref": amounts,
        "ref_iit": amounts,
        "corp_tax_change": amounts,
        "liab_pr": amounts,
        "liab_wealth": amounts,
        "itemizing": np.array([1, 0, 0, 0, 0, 0, 0]),
        "est_returns": np.array([0.001, 0, 0, 0, 0, 0, 0]),
    }
    totals = jax.jit(device_sums.population_totals_and_counts)(
        {"baseline": reported}, population
    )["baseline"]
    for name in ("pmt_iit_nonwithheld", "kg_pref", "ref_iit", "corp_tax_change"):
        np.testing.assert_array_equal(totals[f"n_{name}"], [2 + 4 + 16])
        np.testing.assert_allclose(
            totals[name], [amounts @ (weights * filers)], rtol=1e-14
        )
    for name in ("liab_pr", "liab_wealth"):
        np.testing.assert_array_equal(totals[f"n_{name}"], [2 + 4 + 16 + 32])
        np.testing.assert_allclose(totals[name], [amounts @ weights], rtol=1e-14)
    np.testing.assert_array_equal(totals["n_itemizing"], [500_000])
    np.testing.assert_array_equal(totals["n_est_returns"], [500_000])
    np.testing.assert_array_equal(totals["est_returns"], [500])
    np.testing.assert_array_equal(totals["n_tax_units"], [weights.sum()])
    np.testing.assert_array_equal(totals["n_returns"], [weights @ filers])


def test_only_published_dollar_counts_use_the_threshold():
    columns = tax_totals.DOLLAR_COUNT_COLUMNS
    assert "wages" in columns
    assert "liab_pr" in columns
    assert "liab_wealth" in columns
    assert columns.isdisjoint(
        {"itemizing", "simple_filer", "est_returns", "est_tax_exp"}
    )
