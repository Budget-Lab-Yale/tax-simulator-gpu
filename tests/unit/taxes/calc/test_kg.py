import dataclasses

import jax.numpy as jnp
import numpy as np

from taxmodel.taxes.calc.kg import CapitalGainsLaw, calc_kg

# Current law: a $3,000 limit on a net loss, no exclusion, no basis indexing.
LAW = CapitalGainsLaw(
    kg_loss_limit=jnp.asarray(3_000.0),
    kg_excl_rate=jnp.asarray(0.0),
    index_kg=jnp.asarray(0.0),
    index_kg_min_years_held=jnp.asarray(0.0),
    index_kg_purchased_after=jnp.asarray(0.0),
    index_kg_no_loss=jnp.asarray(0.0),
)


def records(**values):
    names = ["kg_st", "kg_lt", "kg_st_carryover", "kg_lt_carryover", "kg_lt_basis",
             "kg_lt_years_held", "kg_lt_cpi_ratio"]
    defaults = {"kg_lt_basis": np.nan, "kg_lt_years_held": np.nan, "kg_lt_cpi_ratio": 1.0}
    return {
        name: jnp.asarray(values.get(name, defaults.get(name, 0.0)), dtype=jnp.float64)
        for name in names
    }


def test_a_short_term_carryover_is_netted_before_the_loss_limit():
    # $5,000 of short-term gain this year less a $20,000 short-term carryover
    # is a short-term net loss of $15,000 (Schedule D line 7). With $10,000 of
    # long-term gain the overall net is a $5,000 loss: AGI takes $3,000 of it,
    # and nothing gets the preferred rates.
    out = calc_kg(
        records(kg_st=5_000.0, kg_st_carryover=20_000.0, kg_lt=10_000.0), LAW, 2019
    )
    np.testing.assert_allclose(out["txbl_kg"], -3_000.0)
    np.testing.assert_allclose(out["kg_pref"], 0.0)
    # Without a binding loss limit, the amount entering AGI is the whole
    # Schedule D net loss of $5,000.
    no_limit = dataclasses.replace(LAW, kg_loss_limit=jnp.asarray(1e9))
    out = calc_kg(
        records(kg_st=5_000.0, kg_st_carryover=20_000.0, kg_lt=10_000.0), no_limit, 2019
    )
    np.testing.assert_allclose(out["txbl_kg"], -5_000.0)


def test_a_long_term_carryover_reduces_the_preferred_amount():
    # $30,000 of long-term gain this year less a $12,000 long-term carryover
    # leaves $18,000 of long-term net gain; with $2,000 of short-term gain the
    # overall net is $20,000, of which $18,000 gets the preferred rates.
    out = calc_kg(
        records(kg_st=2_000.0, kg_lt=30_000.0, kg_lt_carryover=12_000.0), LAW, 2019
    )
    np.testing.assert_allclose(out["txbl_kg"], 20_000.0)
    np.testing.assert_allclose(out["kg_pref"], 18_000.0)


def test_carryovers_give_what_schedule_d_amounts_give():
    # The same returns written as Schedule D lines 7 and 15, with the
    # carryovers already subtracted and carryovers of zero, give the same
    # results.
    this_year = records(
        kg_st=[5_000.0, 2_000.0, -1_000.0],
        kg_lt=[10_000.0, 30_000.0, 4_000.0],
        kg_st_carryover=[20_000.0, 0.0, 0.0],
        kg_lt_carryover=[0.0, 12_000.0, 9_000.0],
    )
    schedule_d = records(
        kg_st=[-15_000.0, 2_000.0, -1_000.0], kg_lt=[10_000.0, 18_000.0, -5_000.0]
    )
    got, want = calc_kg(this_year, LAW, 2019), calc_kg(schedule_d, LAW, 2019)
    for name in ("txbl_kg", "kg_pref"):
        np.testing.assert_allclose(got[name], want[name])
    np.testing.assert_allclose(got["txbl_kg"], [-3_000.0, 20_000.0, -3_000.0])
