"""Branchless integrations of statutory rate schedules."""

from typing import NamedTuple

import jax.numpy as jnp

from taxmodel.taxes.calc._corners import capped_at, floored_at

Array = jnp.ndarray


class Schedule(NamedTuple):
    """A rate schedule with unused NaN slots neutralized and upper bracket edges appended."""

    brackets: Array
    upper: Array
    rates: Array
    live: Array


def live_slots(brackets: Array, rates: Array) -> tuple[Array, Array]:
    """Neutralize the slots of a schedule that hold no bracket.

    The compiled law gives every schedule MAX_BRACKETS slots and fills the
    unused ones with NaN (law/compile.py). An empty slot gets a lower edge of
    infinity, so no income ever falls in it, and a rate of zero, so it
    contributes nothing to the sum.
    """
    brackets = jnp.asarray(brackets)
    rates = jnp.asarray(rates)
    live = ~(jnp.isnan(brackets) | jnp.isnan(rates))
    return (
        jnp.where(live, brackets, jnp.inf),
        jnp.where(live, rates, 0.0),
    )


def last_live_rate(rates: Array) -> Array:
    """Return the rate in the last slot that holds one.

    The top rate is the rate in the last filled slot; NaN padding is skipped.
    """
    rates = jnp.asarray(rates)
    last = _last_live_slot(rates)
    return jnp.take_along_axis(rates, last[..., None], axis=-1)[..., 0]


def _last_live_slot(rates: Array) -> Array:
    """The index of the last slot of a NaN-padded schedule that holds a rate."""
    live = ~jnp.isnan(rates)
    return rates.shape[-1] - 1 - jnp.argmax(live[..., ::-1], axis=-1)


def upper_edges(brackets: Array) -> Array:
    """Append the unbounded upper edge of the final statutory bracket."""
    infinity = jnp.full(brackets.shape[:-1] + (1,), jnp.inf, dtype=brackets.dtype)
    return jnp.concatenate((brackets[..., 1:], infinity), axis=-1)


def prepare_schedule(brackets: Array, rates: Array) -> Schedule:
    """Neutralize unused NaN slots and append upper bracket edges."""
    brackets = jnp.asarray(brackets)
    rates = jnp.asarray(rates)
    live = ~(jnp.isnan(brackets) | jnp.isnan(rates))
    live_brackets = jnp.where(live, brackets, jnp.inf)
    live_rates = jnp.where(live, rates, 0.0)
    return Schedule(live_brackets, upper_edges(live_brackets), live_rates, live)


def top_bracket_edge(schedule: Schedule) -> Array:
    """Return the lower edge of the last live bracket, or infinity when none is live."""
    last = schedule.live.shape[-1] - 1 - jnp.argmax(schedule.live[..., ::-1], axis=-1)
    return jnp.take_along_axis(schedule.brackets, last[..., None], axis=-1)[..., 0]


def top_bracket_stacked_tax(
    income: Array,
    total_income: Array,
    top_edge: Array,
    rate: Array,
) -> Array:
    """Tax the portion of `income` at the top of `total_income` above `top_edge`."""
    income = jnp.asarray(income)
    total_income = jnp.asarray(total_income)
    bottom = floored_at(total_income - income, 0.0)
    return rate * floored_at(total_income - floored_at(bottom, top_edge), 0.0)


def schedule_tax_prepared(income: Array, schedule: Schedule) -> Array:
    """Integrate a prepared marginal rate schedule over income."""
    # Each rate applies only to the slice between its statutory lower and upper
    # bracket edges; the final bracket has no upper bound. Income sitting exactly
    # on a bracket edge has filled the bracket below and started the one above,
    # so the rate it faces on its next dollar is the higher one.
    income = jnp.asarray(income)
    taxable_in_bracket = floored_at(
        capped_at(income[..., None], schedule.upper) - schedule.brackets, 0.0
    )
    return jnp.sum(taxable_in_bracket * schedule.rates, axis=-1)


def schedule_tax(income: Array, brackets: Array, rates: Array) -> Array:
    """Integrate a marginal rate schedule over income."""
    return schedule_tax_prepared(income, prepare_schedule(brackets, rates))


def stacked_tax_exclusive_prepared(
    income: Array,
    lower_income: Array,
    schedule: Schedule,
    rates: Array | None = None,
) -> Array:
    """Tax income stacked above an amount excluded from the supplied income.

    When `rates` is supplied, it overrides `schedule.rates` on the live slots
    of `schedule`, with unused or NaN rate slots set to zero.
    """
    # This is the Schedule D convention for a component whose lower-priority
    # income has already filled the ordinary-rate brackets.
    income = jnp.asarray(income)
    lower_income = jnp.asarray(lower_income)
    if rates is None:
        applied_rates = schedule.rates
    else:
        override = jnp.asarray(rates)
        applied_rates = jnp.where(
            schedule.live & ~jnp.isnan(override), override, 0.0
        )
    # The room left in each bracket shrinks as the lower-priority income
    # grows, so the corner convention runs the other way: without
    # sinks_against_the_limit, the derivative for a household with an empty bracket
    # reports tax on income it does not have.
    lower = floored_at(
        schedule.brackets - lower_income[..., None], 0.0, sinks_against_the_limit=True
    )
    upper = floored_at(
        schedule.upper - lower_income[..., None], 0.0, sinks_against_the_limit=True
    )
    taxable_in_bracket = floored_at(capped_at(income[..., None], upper) - lower, 0.0)
    return jnp.sum(taxable_in_bracket * applied_rates, axis=-1)


def stacked_tax_exclusive(
    income: Array,
    lower_income: Array,
    brackets: Array,
    rates: Array,
) -> Array:
    """Tax income stacked above an amount excluded from the supplied income."""
    return stacked_tax_exclusive_prepared(
        income, lower_income, prepare_schedule(brackets, rates)
    )


def stacked_tax_inclusive_prepared(
    income: Array,
    total_income: Array,
    schedule: Schedule,
) -> Array:
    """Tax the top portion of total income represented by income."""
    # This form taxes the upper slice of a combined income measure, as required
    # when preferred income is stacked on top of ordinary income.
    income = jnp.asarray(income)
    total_income = jnp.asarray(total_income)
    bottom = floored_at(total_income - income, 0.0)
    # A bracket's slice starts wherever the lower-priority income already
    # reaches, or at the bracket's own lower edge, whichever is higher.
    slice_starts_at = floored_at(bottom[..., None], schedule.brackets)
    taxable_in_bracket = floored_at(
        capped_at(total_income[..., None], schedule.upper) - slice_starts_at,
        0.0,
    )
    return jnp.sum(taxable_in_bracket * schedule.rates, axis=-1)


def stacked_tax_inclusive(
    income: Array,
    total_income: Array,
    brackets: Array,
    rates: Array,
) -> Array:
    """Tax the top portion of total income represented by income."""
    return stacked_tax_inclusive_prepared(
        income, total_income, prepare_schedule(brackets, rates)
    )
