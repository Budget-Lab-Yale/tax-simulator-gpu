"""The annual simulation's timing and independent wealth accounts."""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax.numpy as jnp
import numpy as np

from taxmodel.scenario import law_by_year
from taxmodel.years import wealth_arithmetic, wealth_state, worlds
from tests.unit.years.one_scenario import (
    no_estate,
    passthrough_frame_builder,
    taxes_then_prices,
    unchanged_frame,
)

N_AGES = len(wealth_arithmetic.age_grid())
N_BINS = 2
REFORM_LAW = jnp.asarray(1.0)
BASELINE_LAW = jnp.asarray(0.0)


@dataclass(frozen=True)
class GainsLaw:
    """The rate and corporate factor the gains-margin test needs."""

    calculator: jnp.ndarray
    corporate: law_by_year.CorporateYearFactors


def records(*, age: float = 40.0, assets: float = 100.0):
    return {
        "weight": jnp.array([1.0]),
        "age1": jnp.array([age]),
        "age2": jnp.array([0.0]),
        "filing_status": jnp.array([1.0]),
        "dep_status": jnp.array([0.0]),
        "income": jnp.array([0.0]),
        "net_worth": jnp.array([assets]),
        "value.cash": jnp.array([assets]),
    }


def taxes(frame, law):
    base = jnp.asarray(frame["income"]) + jnp.asarray(frame["value.cash"])
    liability = jnp.asarray(law) * base
    zero = jnp.zeros_like(liability)
    return {
        "liab_iit_net": liability,
        "liab_pr": zero,
        "liab_wealth": zero,
    }


def prices(frame, law):
    """A stand-in price calculator: one named rate, so the wiring is visible."""
    del law
    return {"mtr_wages_base1": jnp.zeros_like(frame["weight"])}


def profile(saving_share: float = 0.5):
    return wealth_state.WealthProfileYear(
        saving_shares=jnp.full((N_AGES, N_BINS), saving_share),
        transition=jnp.eye(N_BINS),
        r_total=jnp.asarray(0.0),
        ages=jnp.asarray(wealth_arithmetic.age_grid()),
        aging=wealth_arithmetic.build_aging_matrix(N_AGES),
        fmax=jnp.asarray(0.9),
        pass_through_weight=jnp.asarray(0.2),
    )


def zero_state():
    zero = jnp.zeros((N_AGES, N_BINS))
    return worlds.SimulationState(zero, zero)


def run_one(raw, state):
    return worlds.annual_step(
        raw,
        REFORM_LAW,
        BASELINE_LAW,
        taxes(raw, BASELINE_LAW),
        state,
        profile(),
        jnp.asarray(2026.0),
        passthrough_frame_builder,
        taxes,
        prices,
        unchanged_frame,
        taxes_then_prices(taxes, prices),
        no_estate,
    )


def test_conventional_sweeps_state_is_independent():
    raw = records()
    row = 40 - wealth_arithmetic.WEALTH_DYN_AGE_MIN
    occupied_bin = N_BINS - 1
    changed = jnp.zeros((N_AGES, N_BINS)).at[row, occupied_bin].set(20.0)
    zero = jnp.zeros_like(changed)

    _, all_zero = run_one(raw, worlds.SimulationState(zero, zero))
    _, mechanical_changed = run_one(raw, worlds.SimulationState(changed, zero))
    _, conventional_changed = run_one(raw, worlds.SimulationState(zero, changed))

    np.testing.assert_array_equal(
        mechanical_changed.conventional["liab_iit_net"],
        all_zero.conventional["liab_iit_net"],
    )
    np.testing.assert_array_equal(
        conventional_changed.mechanical["liab_iit_net"],
        all_zero.mechanical["liab_iit_net"],
    )
    assert not np.array_equal(
        mechanical_changed.mechanical["liab_iit_net"],
        all_zero.mechanical["liab_iit_net"],
    )
    assert not np.array_equal(
        conventional_changed.conventional["liab_iit_net"],
        all_zero.conventional["liab_iit_net"],
    )


def test_state_handoff_makes_year_t_burden_change_only_year_t_plus_one_taxes():
    raw = records(assets=100.0)
    state_after_2026, result_2026 = run_one(raw, zero_state())

    # Baseline tax is 0 and reform tax is 100.  With s = 0.5, the 2026 burden
    # therefore puts 0.5 * (100 - 0) = 50 into the cell at year end.  It cannot
    # change 2026 tax.  The inflow is recorded one age up, because the
    # household is a year older when the shortfall lands.  So the household enters 2027 aged 41,
    # meets its own $50 shortfall there, cash falls from 100 to 50, and reform
    # tax falls from 100 to 50.
    raw_2027 = dict(raw)
    raw_2027["age1"] = raw["age1"] + 1.0
    _, result_2027 = worlds.annual_step(
        raw_2027,
        REFORM_LAW,
        BASELINE_LAW,
        taxes(raw_2027, BASELINE_LAW),
        state_after_2026,
        profile(),
        jnp.asarray(2027.0),
        passthrough_frame_builder,
        taxes,
        prices,
        unchanged_frame,
        taxes_then_prices(taxes, prices),
        no_estate,
    )

    np.testing.assert_allclose(result_2026.mechanical["liab_iit_net"], [100.0])
    np.testing.assert_allclose(result_2027.mechanical["liab_iit_net"], [50.0])


def test_corporate_sale_volume_scales_gains_only_after_the_gains_applier():
    raw = {
        **records(),
        "kg_lt": jnp.array([100.0]),
        "kg_st": jnp.array([20.0]),
        "kg_lt_basis": jnp.array([40.0]),
    }
    corporate = replace(
        law_by_year.CorporateYearFactors.identity(),
        gain_quantity_factor=jnp.asarray(0.9),
    )
    reform_law = GainsLaw(calculator=jnp.asarray(1.0), corporate=corporate)
    baseline_law = GainsLaw(calculator=jnp.asarray(0.0), corporate=corporate)

    def taxes_with_gains(frame, law):
        base = frame["value.cash"] + frame["kg_lt"] + frame["kg_st"]
        zero = jnp.zeros_like(base)
        return {
            "liab_iit_net": law.calculator * base,
            "liab_pr": zero,
            "liab_wealth": zero,
        }

    def gains_applier(frame, *_unused, **_also_unused):
        written = dict(frame)
        written["kg_lt"] = written["kg_lt"] + 20.0
        written["kg_st"] = written["kg_st"] + 10.0
        written["kg_lt_basis"] = written["kg_lt_basis"] + 30.0
        # This is the separately priced gain from death, not a sale.
        written["kg_deemed_full"] = jnp.array([80.0])
        return written

    _, result = worlds.annual_step(
        raw,
        reform_law,
        baseline_law,
        taxes_with_gains(raw, baseline_law),
        zero_state(),
        profile(),
        jnp.asarray(2026.0),
        passthrough_frame_builder,
        taxes_with_gains,
        prices,
        behavior_builder=gains_applier,
        taxes_and_prices=taxes_then_prices(taxes_with_gains, prices),
        estate_calculator=no_estate,
        frozen_gains_builder=gains_applier,
        runs_the_gains_model=True,
    )

    # The first-order world receives the gains applier's law arithmetic, but
    # not the corporate transmission that changes the number of shares sold.
    np.testing.assert_allclose(result.raw_frame["kg_lt"], [120.0])
    np.testing.assert_allclose(result.raw_frame["kg_st"], [30.0])
    np.testing.assert_allclose(result.raw_frame["kg_lt_basis"], [70.0])

    for frame in (result.mechanical_frame, result.behavior_frame):
        np.testing.assert_allclose(frame["kg_lt"], [108.0])
        np.testing.assert_allclose(frame["kg_st"], [27.0])
        np.testing.assert_allclose(frame["kg_lt_basis"], [63.0])
        np.testing.assert_allclose(frame["kg_deemed_full"], [80.0])


@dataclass(frozen=True)
class TwoCorporatePathsLaw:
    """A law carrying both corporate incidence paths, as a scenario's does."""

    calculator: jnp.ndarray
    corporate: law_by_year.CorporateYearFactors
    corporate_mechanical: law_by_year.CorporateYearFactors


def test_each_world_reads_its_own_corporate_incidence_path():
    """The mechanical worlds take the fixed-base markdown, the conventional
    world the eroded-base one, and the first-order world neither."""
    raw = records(assets=100.0)

    def marked_down(markdown):
        return replace(
            law_by_year.CorporateYearFactors.identity(),
            markdown_rate=jnp.asarray(markdown),
        )

    reform_law = TwoCorporatePathsLaw(
        calculator=jnp.asarray(1.0),
        corporate=marked_down(0.1),
        corporate_mechanical=marked_down(0.2),
    )
    baseline_law = TwoCorporatePathsLaw(
        calculator=jnp.asarray(0.0),
        corporate=marked_down(0.0),
        corporate_mechanical=marked_down(0.0),
    )

    def frame_builder(raw_arrays, law, year, *, apply_adjusters):
        del year
        frame = dict(raw_arrays)
        if apply_adjusters:
            frame["value.cash"] = frame["value.cash"] * (
                1.0 - law.corporate.markdown_rate
            )
        return frame

    def taxes_on_cash(frame, law):
        liability = law.calculator * frame["value.cash"]
        zero = jnp.zeros_like(liability)
        return {"liab_iit_net": liability, "liab_pr": zero, "liab_wealth": zero}

    _, result = worlds.annual_step(
        raw,
        reform_law,
        baseline_law,
        taxes_on_cash(raw, baseline_law),
        zero_state(),
        profile(),
        jnp.asarray(2026.0),
        frame_builder,
        taxes_on_cash,
        prices,
        unchanged_frame,
        taxes_then_prices(taxes_on_cash, prices),
        no_estate,
    )

    np.testing.assert_allclose(result.first_order["liab_iit_net"], [100.0])
    np.testing.assert_allclose(result.mechanical_ex_saving["liab_iit_net"], [80.0])
    np.testing.assert_allclose(result.mechanical["liab_iit_net"], [80.0])
    np.testing.assert_allclose(result.conventional["liab_iit_net"], [90.0])


def test_the_mechanical_world_measures_gains_at_death_after_the_drawdown():
    """The mechanical world's frozen gains pass sees the drawn-down balance
    sheet; the mechanical-ex-saving world's sees the balance sheet before it."""
    raw = records(assets=100.0)
    row = 40 - wealth_arithmetic.WEALTH_DYN_AGE_MIN
    shortfall = jnp.zeros((N_AGES, N_BINS)).at[row, N_BINS - 1].set(20.0)

    def frozen_gains(frame, *_unused, **_also_unused):
        # A stand-in for the frozen gains pass: it records the asset value the
        # gain at death would be measured on.
        return {**frame, "value_at_death": frame["value.cash"]}

    _, result = worlds.annual_step(
        raw,
        REFORM_LAW,
        BASELINE_LAW,
        taxes(raw, BASELINE_LAW),
        worlds.SimulationState(shortfall, jnp.zeros_like(shortfall)),
        profile(),
        jnp.asarray(2026.0),
        passthrough_frame_builder,
        taxes,
        prices,
        unchanged_frame,
        taxes_then_prices(taxes, prices),
        no_estate,
        frozen_gains_builder=frozen_gains,
    )

    np.testing.assert_allclose(result.flows_frame["value_at_death"], [100.0])
    np.testing.assert_allclose(
        result.mechanical_frame["value_at_death"], result.mechanical_frame["value.cash"]
    )
    assert float(result.mechanical_frame["value_at_death"][0]) < 100.0


def test_deemed_death_pricing_avoids_derivatives_and_calls_estate_directly():
    """Deemed-death evaluation points use tax_calculator, not taxes_and_prices,
    and the §2053 estate recomputation calls estate_calculator directly."""
    from taxmodel.behavior.kg import applier
    from taxmodel.reporting import estate_allocator_jax

    # Only the gain under the filer's own exclusion reaches the upper bracket.
    income_tax_rate = 0.25
    upper_rate = 0.40
    threshold = 300.0
    estate_tax_rate = 0.40
    initial_estate_base = 1_000.0
    realized_lt_gain = 50.0
    own_exclusion_gain = 400.0
    married_exclusion_gain = 200.0
    widowhood_probability = 0.25
    mortality = 0.10

    raw = {
        **records(assets=100.0),
        "kg_lt": jnp.array([realized_lt_gain]),
    }

    def with_deemed_gain(frame, *_unused, **_also_unused):
        return {
            **frame,
            applier.DEEMED_FULL_COLUMN: jnp.array([married_exclusion_gain]),
            applier.DEEMED_FULL_OWN_EXCLUSION_COLUMN: jnp.array([own_exclusion_gain]),
            applier.DEEMED_FULL_MARRIED_EXCLUSION_COLUMN: jnp.array(
                [married_exclusion_gain]
            ),
            applier.WIDOWHOOD_COLUMN: jnp.array([widowhood_probability]),
            applier.MORTALITY_COLUMN: jnp.array([mortality]),
        }

    counts = {"taxes": 0, "taxes_and_prices": 0, "estate": 0}
    deductions_seen: list[float] = []

    def compute_estate(frame, law):
        del law
        deduction = jnp.asarray(
            frame.get(worlds.ESTATE_DEDUCTION_COLUMN, jnp.zeros_like(frame["kg_lt"])),
            dtype=jnp.float64,
        )
        taxable = jnp.maximum(initial_estate_base - deduction, 0.0)
        return {
            "liab_estate_nodsue": estate_tax_rate * taxable,
            "liab_estate_dsue": estate_tax_rate * taxable,
            "estate_p_dsue": jnp.zeros_like(taxable),
            "estate_distributable": jnp.full_like(taxable, initial_estate_base),
        }

    def compute_taxes(frame, law):
        gain = frame["kg_lt"]
        liability = law * (
            income_tax_rate * jnp.minimum(gain, threshold)
            + upper_rate * jnp.maximum(gain - threshold, 0.0)
        )
        zero = jnp.zeros_like(liability)
        return {
            "liab_iit": liability,
            "liab_iit_net": liability,
            "pmt_iit_nonwithheld": zero,
            "liab_pr": zero,
            "liab_wealth": zero,
            **compute_estate(frame, law),
        }

    def counted_taxes(frame, law):
        counts["taxes"] += 1
        return compute_taxes(frame, law)

    def counted_taxes_and_prices(frame, law):
        counts["taxes_and_prices"] += 1
        return compute_taxes(frame, law), prices(frame, law)

    def counted_estate(frame, law):
        counts["estate"] += 1
        deductions_seen.append(float(frame[worlds.ESTATE_DEDUCTION_COLUMN][0]))
        return compute_estate(frame, law)

    _, result = worlds.annual_step(
        raw,
        REFORM_LAW,
        BASELINE_LAW,
        compute_taxes(raw, BASELINE_LAW),
        zero_state(),
        profile(),
        jnp.asarray(2026.0),
        passthrough_frame_builder,
        counted_taxes,
        prices,
        with_deemed_gain,
        counted_taxes_and_prices,
        counted_estate,
        frozen_gains_builder=with_deemed_gain,
        runs_the_gains_model=True,
    )

    # taxes_and_prices runs once for the mechanical world's base evaluation,
    # never for the two deemed-death evaluation points.
    assert counts["taxes_and_prices"] == 1
    # Three living returns plus two final returns per world.
    assert counts["taxes"] == 3 + 4 * 2
    # estate_calculator runs once per reform world for the §2053 deduction.
    assert counts["estate"] == 4

    # The living return used $50 of the $300 lower bracket. Tax each gain
    # before averaging the two liabilities by the probability of widowhood.
    lower_bracket_left = threshold - realized_lt_gain
    tax_own = income_tax_rate * lower_bracket_left + upper_rate * (
        own_exclusion_gain - lower_bracket_left
    )
    conditional_deemed_tax = (
        widowhood_probability * income_tax_rate * married_exclusion_gain
        + (1.0 - widowhood_probability) * tax_own
    )
    expected_deemed_tax = mortality * conditional_deemed_tax
    expected_estate_tax = estate_tax_rate * (
        initial_estate_base - conditional_deemed_tax
    )

    np.testing.assert_allclose(deductions_seen, [conditional_deemed_tax] * 4)
    np.testing.assert_allclose(
        result.mechanical[estate_allocator_jax.DEEMED_GAINS_COLUMN],
        [expected_deemed_tax],
    )
    np.testing.assert_allclose(
        result.mechanical["liab_iit_net"],
        [income_tax_rate * realized_lt_gain + expected_deemed_tax],
    )
    np.testing.assert_allclose(
        result.mechanical["liab_estate_nodsue"],
        [expected_estate_tax],
    )
