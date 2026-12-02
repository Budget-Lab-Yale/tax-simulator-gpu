"""Static behavior chain: fixed order, priced rates, and builder identity."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import jax.numpy as jnp
import numpy as np
import pytest

from taxmodel.behavior import balance_sheet as bs
from taxmodel.behavior import loader, parameters
from taxmodel.behavior.gains import builders
from taxmodel.taxes import marginal_rates
from tests.unit.behavior.test_neutral_identity import (
    BASELINE_RATE,
    RATE_GAP,
    frame,
)


class _RecordingPrices(Mapping[str, jnp.ndarray]):
    """Price dictionary that records every marginal-rate key accessed."""

    def __init__(self, values: Mapping[str, jnp.ndarray]) -> None:
        self._values = dict(values)
        self.accessed: set[str] = set()

    def __getitem__(self, key: str) -> jnp.ndarray:
        self.accessed.add(key)
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


def _all_priced_rates(rate: float, n_households: int = 3) -> dict[str, jnp.ndarray]:
    """One uniform marginal rate for every rate name the tax model computes."""
    return {
        name: jnp.full(n_households, rate, dtype=jnp.float64)
        for name in marginal_rates.priced_rate_names()
    }


def test_family_order_matches_static_registry() -> None:
    """FAMILY_ORDER starts with kg_dynamics followed by the nine response steps."""
    assert loader.FAMILY_ORDER == ("kg_dynamics", *loader.RESPONSE_FAMILIES)
    assert [step.family for step in loader.RESPONSE_STEPS] == list(
        loader.RESPONSE_FAMILIES
    )
    for step in loader.RESPONSE_STEPS:
        assert loader.response_step(step.family) is step
        assert callable(step.function)
        assert isinstance(step.defaults, Mapping)
        assert isinstance(step.zero_response, Mapping)


def test_response_step_rejects_unknown_family() -> None:
    with pytest.raises(ValueError, match="not a behavioral margin"):
        loader.response_step("something_new")


def test_every_marginal_rate_read_by_the_chain_is_priced() -> None:
    """Every marginal rate name read by the full behavior chain is in priced_rate_names."""
    records = frame()
    reform = _RecordingPrices(_all_priced_rates(BASELINE_RATE + RATE_GAP))
    baseline = _RecordingPrices(_all_priced_rates(BASELINE_RATE))

    # Run every response margin at its module defaults so every price lookup runs.
    active_params = {
        step.family: dict(step.defaults) for step in loader.RESPONSE_STEPS
    }
    conversions = jnp.full((3, 5), 1_000.0, dtype=jnp.float64)

    after = loader.apply_behavior_chain(
        records,
        reform,
        baseline,
        active_params,
        conversions=conversions,
    )

    priced = set(marginal_rates.priced_rate_names())
    assert reform.accessed
    assert reform.accessed == baseline.accessed
    assert reform.accessed <= priced

    # Spot-check that every price-reading family's rate was actually exercised.
    expected_subset = {
        "mtr_tips1",
        "mtr_tips2",
        "mtr_ot1",
        "mtr_ot2",
        "mtr_auto_int_exp",
        "mtr_kg_lt",
        "mtr_part_active",
        "mtr_sole_prop1",
        "mtr_rent",
        "mtr_char_cash",
        bs.ESTATE_TAXABLE_BASE_RATE_KEY,
        bs.wealth_tax_rate_key("value.equities"),
        bs.wealth_tax_rate_key("value.pass_throughs"),
    }
    assert expected_subset <= reform.accessed
    assert "estate_concealed_frac" in after


def test_plain_behavior_builder_preserves_object_and_neutral_identity() -> None:
    """plain_behavior_builder always returns the same function and is neutral at zero."""
    first = loader.plain_behavior_builder()
    second = loader.plain_behavior_builder()
    assert first is second

    records = frame()
    reform = _all_priced_rates(BASELINE_RATE + RATE_GAP)
    baseline = _all_priced_rates(BASELINE_RATE)

    after = first(records, None, reform, baseline, parameters.all_neutral())
    for name, value in records.items():
        np.testing.assert_array_equal(np.asarray(after[name]), np.asarray(value))


def test_gains_builders_preserve_function_identity_for_equal_specs() -> None:
    """Equal GainsChainSpec values map to identical builder function objects."""
    spec_a = builders.read_gains_chain_spec()
    spec_b = builders.read_gains_chain_spec()
    assert spec_a == spec_b

    frozen_a = builders.frozen_gains_builder_for(spec_a)
    frozen_b = builders.frozen_gains_builder_for(spec_b)
    behavioral_a = builders.behavioral_gains_builder_for(spec_a)
    behavioral_b = builders.behavioral_gains_builder_for(spec_b)

    assert frozen_a is frozen_b
    assert behavioral_a is behavioral_b
    assert frozen_a is not behavioral_a
    assert behavioral_a is not loader.plain_behavior_builder()


def test_scenario_parameter_overrides_module_default() -> None:
    """Scenario parameters supplied at call time override module defaults."""
    records = frame()
    reform = _all_priced_rates(BASELINE_RATE + RATE_GAP)
    baseline = _all_priced_rates(BASELINE_RATE)

    neutral = parameters.all_neutral()
    at_neutral = loader.apply_behavior_chain(records, reform, baseline, neutral)

    strong = {
        **neutral,
        "charity": {**neutral["charity"], "elasticity": jnp.asarray(-1.0)},
    }
    at_strong = loader.apply_behavior_chain(records, reform, baseline, strong)

    np.testing.assert_array_equal(
        np.asarray(at_neutral["char_cash"]), np.asarray(records["char_cash"])
    )
    assert not np.allclose(
        np.asarray(at_strong["char_cash"]), np.asarray(records["char_cash"])
    )


def test_chain_runs_evasion_before_wealth_and_estate() -> None:
    """Downstream modules read columns written by earlier modules in FAMILY_ORDER."""
    records = frame()
    reform = _all_priced_rates(BASELINE_RATE + RATE_GAP)
    baseline = _all_priced_rates(BASELINE_RATE)

    # Evasion runs before wealth and estate. Turning on evasion alone must
    # propagate hidden closely held income into wealth's reported net worth and
    # estate's concealed fraction even when wealth and estate elasticities are zero.
    only_evasion = parameters.all_neutral()
    only_evasion["evasion"] = {
        "elasticity_sole_prop_and_farm": jnp.asarray(0.20),
        "elasticity_pass_through": jnp.asarray(0.20),
        "elasticity_rent": jnp.asarray(0.20),
        "top_end_multiplier": jnp.asarray(1.0),
        "max_adjustment": jnp.asarray(1.0),
    }

    after = loader.apply_behavior_chain(records, reform, baseline, only_evasion)
    assert np.all(np.asarray(after["net_worth"]) < np.asarray(records["net_worth"]))
    assert np.all(np.asarray(after["estate_concealed_frac"]) > 0.0)


def test_frame_law_columns_cover_every_behavior_and_frame_constant() -> None:
    """FRAME_LAW_COLUMNS includes every law-column constant read off the frame."""
    from taxmodel.behavior.auto.hanson import AUTO_INTEREST_DEDUCTION_LIMIT
    from taxmodel.behavior.overtime.cahuc_carcillo import OVERTIME_DEDUCTION_LIMIT
    from taxmodel.behavior.tips.fringe_low import TIPS_DEDUCTION_LIMIT
    from taxmodel.frame.steps_jax import REPEAL_HEAD_OF_HOUSEHOLD_COLUMN
    from taxmodel.law.batch import FRAME_LAW_COLUMNS
    from taxmodel.years.corporate.channel import CORPORATE_RATE_COLUMN

    expected = {
        AUTO_INTEREST_DEDUCTION_LIMIT,
        OVERTIME_DEDUCTION_LIMIT,
        TIPS_DEDUCTION_LIMIT,
        CORPORATE_RATE_COLUMN,
        REPEAL_HEAD_OF_HOUSEHOLD_COLUMN,
        "amt.exempt",
        "item.salt_limit",
        "item.salt_workaround_allowed_non_sstb",
        "item.salt_workaround_allowed_part",
        "item.salt_workaround_allowed_sstb",
    }
    assert expected <= set(FRAME_LAW_COLUMNS)


def test_run_supplied_conversions_not_overwritten_by_defaults() -> None:
    """Conversions passed by the runner take effect even when defaults hold None."""
    records = frame()
    reform = _all_priced_rates(BASELINE_RATE + RATE_GAP)
    baseline = _all_priced_rates(BASELINE_RATE)
    active_params = {
        step.family: dict(step.defaults) for step in loader.RESPONSE_STEPS
    }
    conversions = jnp.full((3, 5), 1_000.0, dtype=jnp.float64)

    without = loader.apply_behavior_chain(
        records, reform, baseline, active_params, conversions=None
    )
    with_conv = loader.apply_behavior_chain(
        records, reform, baseline, active_params, conversions=conversions
    )
    assert not np.allclose(
        np.asarray(with_conv["wages_base1"]), np.asarray(without["wages_base1"])
    )


def test_behavior_chain_reads_only_columns_present_on_the_frame() -> None:
    """Every frame column read by the active response chain exists on the input frame."""
    records = frame()
    accessed_columns: set[str] = set()

    class _RecordingFrame(Mapping[str, jnp.ndarray]):
        def __init__(self, values: Mapping[str, jnp.ndarray]) -> None:
            self._values = dict(values)

        def __getitem__(self, key: str) -> jnp.ndarray:
            accessed_columns.add(key)
            return self._values[key]

        def __contains__(self, key: object) -> bool:
            return key in self._values

        def get(self, key: str, default: object = None) -> object:
            if key in self._values:
                accessed_columns.add(key)
                return self._values[key]
            return default

        def __iter__(self) -> Iterator[str]:
            return iter(self._values)

        def __len__(self) -> int:
            return len(self._values)

    reform = _all_priced_rates(BASELINE_RATE + RATE_GAP)
    baseline = _all_priced_rates(BASELINE_RATE)
    active_params = {
        step.family: dict(step.defaults) for step in loader.RESPONSE_STEPS
    }
    conversions = jnp.full((3, 5), 1_000.0, dtype=jnp.float64)

    # Wrap each step's input frame by checking that every accessed key came
    # either from the initial frame or from an earlier step's outputs.
    produced = set(records)
    working = dict(records)
    draws = {k: records[k] for k in loader.MODULE_DRAW_COLUMNS if k in records}
    gains_out = loader.kg_applier_at_neutral(working, reform, baseline, {}, draws)
    working.update(gains_out)
    produced.update(gains_out)
    for step in loader.RESPONSE_STEPS:
        params = dict(active_params[step.family])
        if step.family == "conversion":
            params["conversions"] = conversions
        recording = _RecordingFrame(working)
        changed = step.function(recording, reform, baseline, params, draws)
        working.update(changed)
        produced.update(changed)

    assert accessed_columns <= produced
