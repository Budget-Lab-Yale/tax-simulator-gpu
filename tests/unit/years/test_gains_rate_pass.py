"""The first gains pass measures the same rates as the full projection."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from taxmodel.behavior.kg import applier
from taxmodel.reporting import estate_allocator_jax
from taxmodel.scenario import law_by_year
from taxmodel.years import loop, one_year, worlds
from tests.unit.years import test_one_year, test_worlds
from tests.unit.years.one_scenario import no_estate, taxes_then_prices, unchanged_frame


class _GainsRateExports:
    """Read the frames, rates and tax results that feed the gains solve."""

    def year_exports(
        self,
        *,
        cell_weights,
        mechanical_frame,
        mechanical_prices_reform,
        mechanical_prices_baseline,
        pre_injection_frame,
        reform_law,
        mechanical_results,
    ):
        return {
            "weights": cell_weights,
            "after_the_frozen_pass": mechanical_frame["kg_lt"],
            "reform_rate": mechanical_prices_reform["mtr_kg_lt"],
            "baseline_rate": mechanical_prices_baseline["mtr_kg_lt"],
            "before_the_frozen_pass": pre_injection_frame["kg_lt"],
            "law": reform_law.calculator,
            "taxable_income": mechanical_results["txbl_inc"],
            "deemed_tax": mechanical_results[estate_allocator_jax.DEEMED_GAINS_COLUMN],
        }


def test_the_first_gains_pass_keeps_mechanical_rates_and_wealth():
    counts = {"frame": 0, "tax": 0, "frozen": 0, "behavior": 0}

    def build_frame(raw, law, year, *, apply_adjusters):
        counts["frame"] += 1
        frame = test_one_year.FRAME_BUILDER(
            raw, law.calculator, year, apply_adjusters=apply_adjusters
        )
        if apply_adjusters:
            frame["value.cash"] *= 1.0 - law.corporate.markdown_rate
        return frame

    def taxes(frame, law):
        counts["tax"] += 1
        result = test_one_year.taxes(frame, law.calculator)
        result["liab_iit_net"] += law.calculator * frame["kg_lt"]
        result["txbl_inc"] = frame["income"] + frame["kg_lt"]
        return result

    def prices(frame, law):
        return {
            **test_one_year.prices(frame, law),
            "mtr_kg_lt": jnp.full_like(frame["kg_lt"], law.calculator),
        }

    def frozen(frame, gain_at_death, *_prices_and_parameters, with_corporate_markdown):
        counts["frozen"] += 1
        realized = frame["kg_lt"] + 0.1 * frame["value.cash"] * with_corporate_markdown
        return {
            **frame,
            "kg_lt": realized,
            applier.DEEMED_FULL_COLUMN: jnp.full_like(realized, gain_at_death),
            applier.MORTALITY_COLUMN: jnp.full_like(realized, 0.1),
        }

    def behavior(*args):
        counts["behavior"] += 1
        return unchanged_frame(*args)

    program = loop.ScenarioProgram(
        switch_fingerprint="first gains pass",
        frame_builder=build_frame,
        tax_calculator=taxes,
        price_calculator=prices,
        behavior_builder=behavior,
        taxes_and_prices=taxes_then_prices(taxes, prices),
        estate_calculator=no_estate,
        frozen_gains_builder=frozen,
        runs_the_gains_model=True,
        gains_rate_pricers=_GainsRateExports(),
    )
    years = test_one_year.YEARS
    population = one_year.population_arrays_for_years(test_one_year.population(), years)
    profiles = test_one_year.profiles(0.5)
    identity = law_by_year.CorporateYearFactors.identity()
    baseline_law = test_worlds.TwoCorporatePathsLaw(jnp.asarray(1.0), identity, identity)
    reform_law = test_worlds.TwoCorporatePathsLaw(
        jnp.asarray(1.2),
        replace(identity, markdown_rate=jnp.asarray(0.05)),
        replace(
            identity,
            markdown_rate=jnp.asarray(0.1),
            gain_quantity_factor=jnp.asarray(0.75),
        ),
    )
    initial = one_year.zero_initial_state(profiles)
    conventional_wealth = jnp.full_like(initial.conventional_wealth, 20.0)
    full_state = rate_state = worlds.SimulationState(
        initial.mechanical_wealth, conventional_wealth
    )

    for i, year in enumerate(years):
        raw = jax.tree.map(lambda value, index=i: value[index], population)
        raw["kg_lt"] = jnp.array([10.0, 20.0])
        profile = jax.tree.map(lambda value, index=i: value[index], profiles)
        args = (
            raw,
            reform_law,
            baseline_law,
            {},
            profile,
            jnp.asarray(year),
            jnp.asarray(15.0),
            jnp.array([1.0, 2.0]),
            None,
        )
        full_state, full = one_year.one_year_step(program, full_state, *args)
        counts = dict.fromkeys(counts, 0)
        rate_state, rates = one_year.one_year_step(
            program, rate_state, *args, gains_rates_only=True
        )

        # Baseline and mechanical build frames. The extra tax calculation is
        # the mechanical tax on gains deemed realized at death.
        assert counts == {"frame": 2, "tax": 3, "frozen": 1, "behavior": 0}
        assert rates._fields == ("gains_rate_exports",)
        assert rates.gains_rate_exports.keys() == full.gains_rate_exports.keys()
        assert np.all(rates.gains_rate_exports["deemed_tax"] > 0.0)
        for name, expected in full.gains_rate_exports.items():
            np.testing.assert_array_equal(rates.gains_rate_exports[name], expected)
        np.testing.assert_array_equal(
            rate_state.mechanical_wealth, full_state.mechanical_wealth
        )
        np.testing.assert_array_equal(
            rate_state.conventional_wealth, conventional_wealth
        )
