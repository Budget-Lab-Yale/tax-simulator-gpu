"""Static composition of the behavior modules into the chain the year loop calls.

A behavior module is a function from household columns, marginal tax rates,
parameters, and random draws to the columns it changed. Every family runs in
every scenario, in one fixed order. A scenario without a response gives that
family its neutral parameter values, at which the module returns its columns
unchanged. Two scenarios that differ only in a parameter value share one
compiled program.

Parameter values arrive when the chain is called, as per-scenario arrays
alongside the law (``years/loop.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from taxmodel.behavior import provision_applies, run_fact
from taxmodel.behavior.auto import hanson as auto_hanson
from taxmodel.behavior.charity import tax_price as charity_tax_price
from taxmodel.behavior.conversion import sigma as conversion_sigma
from taxmodel.behavior.entity_shifting import pearce_prisinzano as entity_shifting_pp
from taxmodel.behavior.estate import avoidance as estate_avoidance
from taxmodel.behavior.evasion import debacker as evasion_debacker
from taxmodel.behavior.kg.applier import (
    EQUIVALENT_TAX_RATE_BASELINE_COLUMN,
    EQUIVALENT_TAX_RATE_SCENARIO_COLUMN,
)
from taxmodel.behavior.overtime import cahuc_carcillo as overtime_cahuc_carcillo
from taxmodel.behavior.tips import fringe_low as tips_fringe_low
from taxmodel.behavior.wealth import avoidance as wealth_avoidance

__all__ = [
    "FAMILY_ORDER",
    "MODULE_DRAW_COLUMNS",
    "RESPONSE_FAMILIES",
    "RESPONSE_STEPS",
    "RESPONSE_STEPS_BY_FAMILY",
    "Array",
    "BehaviorChain",
    "BehaviorStep",
    "GainsStep",
    "Prices",
    "Records",
    "apply_behavior_chain",
    "kg_applier_at_neutral",
    "plain_behavior_builder",
    "provision_applies",
    "response_step",
    "run_fact",
]

Array = jnp.ndarray
Records = Mapping[str, Array]
Prices = Mapping[str, Array]
BehaviorChain = Callable[..., dict[str, Array]]
GainsStep = Callable[[Records, Prices, Prices, Mapping[str, Array]], dict[str, Array]]

# The per-household random numbers a behavior module may read. The frame draws
# these once per record and carries them all year (``frame/prepare.py``). The
# tips module uses them to decide which untipped workers start receiving tips.
MODULE_DRAW_COLUMNS: tuple[str, ...] = ("r.behavior1", "r.behavior2")


@dataclass(frozen=True)
class BehaviorStep:
    """One behavioral margin in the fixed chain."""

    family: str
    function: Callable[..., dict[str, Array]]
    defaults: Mapping[str, Any]
    zero_response: Mapping[str, Any]


# The nine response margins in the fixed order they run after kg_dynamics.
# A family reading a column runs after the family that writes it:
#
#   kg_dynamics      writes realized gains and the deferred-dollar tax rates
#                    that entity shifting reads
#   tips             relabels part of an earner's base wages as tips
#   overtime         relabels part of an earner's base wages as overtime
#   auto             changes deductible auto-loan interest
#   conversion       moves salary out of remaining base wages into unrealized
#                    capital gains
#   entity_shifting  moves business income between corporate and pass-through
#                    form, priced using the deferred-dollar tax rates
#   evasion          hides a share of reported low-visibility income
#   wealth           hides a share of reported net worth, reading what evasion
#                    hid
#   charity          responds to the tax price of charitable giving
#   estate           reads concealed wealth and evaded income from above
#
# Tips and overtime run before conversion because all three draw from an
# earner's base wages.
RESPONSE_STEPS: tuple[BehaviorStep, ...] = (
    BehaviorStep(
        "tips",
        tips_fringe_low.tips,
        tips_fringe_low.DEFAULTS,
        tips_fringe_low.ZERO_RESPONSE,
    ),
    BehaviorStep(
        "overtime",
        overtime_cahuc_carcillo.overtime_cahuc_carcillo,
        overtime_cahuc_carcillo.DEFAULTS,
        overtime_cahuc_carcillo.ZERO_RESPONSE,
    ),
    BehaviorStep(
        "auto",
        auto_hanson.auto_interest_hanson,
        auto_hanson.DEFAULTS,
        auto_hanson.ZERO_RESPONSE,
    ),
    BehaviorStep(
        "conversion",
        conversion_sigma.apply_conversions,
        conversion_sigma.DEFAULTS,
        conversion_sigma.ZERO_RESPONSE,
    ),
    BehaviorStep(
        "entity_shifting",
        entity_shifting_pp.shift_entity_form,
        entity_shifting_pp.DEFAULTS,
        entity_shifting_pp.ZERO_RESPONSE,
    ),
    BehaviorStep(
        "evasion",
        evasion_debacker.evasion,
        evasion_debacker.DEFAULTS,
        evasion_debacker.ZERO_RESPONSE,
    ),
    BehaviorStep(
        "wealth",
        wealth_avoidance.wealth_avoidance,
        wealth_avoidance.DEFAULTS,
        wealth_avoidance.ZERO_RESPONSE,
    ),
    BehaviorStep(
        "charity",
        charity_tax_price.charity_tax_price,
        charity_tax_price.DEFAULTS,
        charity_tax_price.ZERO_RESPONSE,
    ),
    BehaviorStep(
        "estate",
        estate_avoidance.estate_avoidance,
        estate_avoidance.DEFAULTS,
        estate_avoidance.ZERO_RESPONSE,
    ),
)

RESPONSE_STEPS_BY_FAMILY: dict[str, BehaviorStep] = {
    step.family: step for step in RESPONSE_STEPS
}

# The response margins that run after kg_dynamics, in execution order.
RESPONSE_FAMILIES: tuple[str, ...] = tuple(step.family for step in RESPONSE_STEPS)

# Every behavioral family in execution order, including the capital-gains slot.
FAMILY_ORDER: tuple[str, ...] = ("kg_dynamics", *RESPONSE_FAMILIES)


def response_step(family: str) -> BehaviorStep:
    """Look up one response margin's step definition by family name."""
    step = RESPONSE_STEPS_BY_FAMILY.get(family)
    if step is None:
        raise ValueError(
            f'"{family}" is not a behavioral margin in this model. '
            "The margins are: " + ", ".join(RESPONSE_FAMILIES)
        )
    return step


def kg_applier_at_neutral(
    records: Records,
    prices_reform: Prices,
    prices_baseline: Prices,
    params: Mapping[str, Any],
    draws: Mapping[str, Array],
) -> dict[str, Array]:
    """The gains applier's slot for a scenario that runs no gains model.

    Writes the two equivalent tax rate columns as zeros. Realized gains are
    unchanged and no gain is deemed realized at death. Entity shifting reads
    missing equivalent tax rates as zero, so the numbers match the no-gains
    case while keeping the frame columns uniform across scenarios.
    """
    del prices_reform, prices_baseline, params, draws
    template = jnp.zeros_like(jnp.asarray(records["kg_lt"], dtype=jnp.float64))
    return {
        EQUIVALENT_TAX_RATE_BASELINE_COLUMN: template,
        EQUIVALENT_TAX_RATE_SCENARIO_COLUMN: template,
    }


def apply_behavior_chain(
    records: Records,
    prices_reform: Prices,
    prices_baseline: Prices,
    parameters: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    gains_step: GainsStep | None = None,
    conversions: Array | None = None,
    response_families: Sequence[str] = RESPONSE_FAMILIES,
) -> dict[str, Array]:
    """Run the fixed behavior chain on one year's household frame.

    The ``kg_dynamics`` slot runs first: ``gains_step`` when supplied by a
    capital-gains scenario, or :func:`kg_applier_at_neutral` otherwise. Each
    family in ``response_families`` then runs in order, seeing every column
    written by earlier steps.
    """
    frame = dict(records)
    supplied_draws = {
        name: records[name] for name in MODULE_DRAW_COLUMNS if name in records
    }

    if gains_step is None:
        gains_changes = kg_applier_at_neutral(
            frame, prices_reform, prices_baseline, {}, supplied_draws
        )
    else:
        gains_changes = gains_step(
            frame, prices_reform, prices_baseline, supplied_draws
        )
    frame.update(gains_changes)

    by_family = {} if parameters is None else parameters
    for family in response_families:
        step = response_step(family)
        params = dict(step.defaults)
        if family == "conversion" and conversions is not None:
            params["conversions"] = conversions
        params.update(by_family.get(family, {}))
        changed = step.function(
            frame,
            prices_reform,
            prices_baseline,
            params,
            supplied_draws,
        )
        frame.update(changed)
    return frame


def _plain_behavior_step(
    records: Records,
    gains_year: Any,
    prices_reform: Prices,
    prices_baseline: Prices,
    parameters: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Array]:
    """The shared behavior step for scenarios that do not run the gains model."""
    del gains_year
    return apply_behavior_chain(records, prices_reform, prices_baseline, parameters)


def plain_behavior_builder() -> BehaviorChain:
    """Return the behavior step for scenarios that do not solve the gains model.

    Always returns the same function object, so scenarios grouped by
    ``years/loop.py`` compare equal on ``behavior_builder`` identity and share
    one compiled program.
    """
    return _plain_behavior_step
