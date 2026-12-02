"""Behavioral response modules: how households change what they report when
tax prices change.

These channels run only in the conventional world, so the conventional world
minus the mechanical world is the behavioral effect.

A module is a function with this signature:

    changed_columns = module(records, prices_reform, prices_baseline,
                             params, draws)

It reads the year's household columns and the marginal tax rates computed
under reform law and under baseline law on those same households, and returns
a dictionary holding only the columns it changed. The year writes those
columns onto the frame before the next module runs. Each module also defines
``DEFAULTS`` (default parameter values, with citations) and ``ZERO_RESPONSE``
(the parameter values that turn the response off).

Each subpackage holds one margin: ``kg`` is the capital-gains realization
solver, ``gains`` is the capital-gains behavior module built on it (its
settings, and the pieces that run inside the compiled year; the host-side
solve between the year loop's two executions is ``years/gains_solve.py``),
``conversion`` is salary relabeled as capital gain, ``entity_shifting`` is
business income moving between corporate and pass-through form, and the rest
are the single-file modules (tipped pay, overtime, charity, noncompliance,
auto-loan interest, wealth-tax and estate-tax avoidance).

The corporate tax scorer and its incidence paths are a mechanical channel and
sit with the year loop in ``years/corporate/``.

``loader`` imports the nine response modules directly and runs them in a
fixed order after the capital-gains step.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp

Array = jnp.ndarray
Records = Mapping[str, Array]


def run_fact(
    records: Records, params: Mapping[str, Any], name: str, module: str
) -> Array:
    """Read a run-supplied value from the frame, falling back to ``params``.

    The current calendar year is a record column, and a statutory deduction
    limit is a bound-law column joined onto the frame under the law's own
    name. The fallback to ``params`` supports callers testing a module on a
    hand-built frame that carries neither. ``module`` names the module in the
    error message.
    """
    if name in records:
        return jnp.asarray(records[name])
    if name in params:
        return jnp.asarray(params[name])
    raise KeyError(
        f"the {module} module needs {name!r}, either as a record column or in params"
    )


def provision_applies(
    records: Records, params: Mapping[str, Any], limit_name: str, module: str
) -> Array:
    """Whether the deduction this module responds to is in force this year.

    Two conditions must hold: the calendar year has reached the response's
    first year, and the statutory deduction limit is nonzero for at least one
    household in the population. When anyone's limit is nonzero, every
    affected household responds regardless of its own limit.
    """
    year = run_fact(records, params, "year", module)
    deduction_limit = run_fact(records, params, limit_name, module)
    return (year >= jnp.asarray(params["first_year"])) & jnp.any(
        deduction_limit != 0
    )
