"""Compiling several laws to one shared layout.

Scenarios that run in one compiled program must pass their laws as arguments
of identical shape. `compile_batch` compiles a list of laws together and
gives them one layout.

Filing status and bracket slots are uniform across laws: every compiled law
holds every parameter across all four filing statuses and MAX_BRACKETS slots.
The set of levers can vary across laws, because a reform can create a lever
that baseline law does not have. A law without that lever carries it as NaN so
every law in the batch shares the same field list.

A batch must also agree on the decisions taken in Python before the
calculator chain is traced, because those change which functions run. There
is one such decision: whether a filer may choose between the above-the-line
and the itemized charitable deduction, which makes the model run the whole
1040 twice. `charity_double_run` answers it per law, and `program_fingerprint`
is the label under which scenarios that run the same code share a compiled
program.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..config.law_layers import ResolvedLaw
from .compile import FILING_STATUSES, MAX_BRACKETS, CompiledLaw, compile_resolved
from .errors import LawError
from .indexation import IndexTable

# The scalar law parameters held on `AnnualLaw.frame_columns` and joined onto
# the household frame by `frame/steps_jax.py` (plus `corp.rate`, which
# `years/worlds.py` also reads off the baseline law object for entity shifting).
FRAME_LAW_COLUMNS: tuple[str, ...] = (
    "agi.auto_int_ded_limit",
    "amt.exempt",
    "below.ot_ded_limit",
    "below.tip_ded_limit",
    "corp.rate",
    "filing.repeal_hoh",
    "item.salt_limit",
    "item.salt_workaround_allowed_non_sstb",
    "item.salt_workaround_allowed_part",
    "item.salt_workaround_allowed_sstb",
)

# `filing.repeal_hoh` is optional so minimal test laws can omit it (padded to
# NaN inside a batch and defaulted to zero when absent; `steps_jax.py` tests
# `== 1`, so both NaN and zero leave head-of-household status intact).
OPTIONAL_FRAME_LAW_COLUMNS: frozenset[str] = frozenset({"filing.repeal_hoh"})

# The two compiled fields that decide whether a filer may choose where to
# report a charitable gift. `charity_double_run_applies` in
# `taxes/statutory_order.py` asks the same question of a bound law.
CHARITY_ABOVE_THE_LINE_LIMIT = "char.above_limit"
CHARITY_ITEMIZED_LIMIT = "char.item_limit"


@dataclass(frozen=True)
class CompiledBatch:
    """Laws compiled to one layout.

    `laws` are the compiled laws in the order they were asked for, each
    carrying the shared field set. `charity_double_run` says, law by law,
    whether the law makes the model compute the 1040 twice for the charitable
    choice. Laws that agree can share a compiled program.
    """

    laws: tuple[CompiledLaw, ...]
    charity_double_run: tuple[bool, ...]


def compile_batch(
    resolved_laws: Sequence[ResolvedLaw],
    years: Sequence[int],
    index_table: IndexTable,
    max_brackets: int = MAX_BRACKETS,
    lint: bool = True,
    lint_scope: Iterable[str] | None = None,
) -> CompiledBatch:
    """Compile a list of resolved laws to one layout they all share.

    The arguments through `lint_scope` are passed to `compile_resolved`, which
    compiles each law. This function then aligns their field sets and answers
    the charitable double-run question for each.
    """
    if not resolved_laws:
        raise LawError("a batch needs at least one law")

    laws = [
        compile_resolved(resolved, years, index_table, max_brackets, lint, lint_scope)
        for resolved in resolved_laws
    ]

    shared = tuple(_give_every_law_the_same_fields(laws))
    double_run = tuple(charity_double_run(law) for law in shared)
    return CompiledBatch(laws=shared, charity_double_run=double_run)


# --------------------------------------------------------------------------
# Shared field set
# --------------------------------------------------------------------------


def _give_every_law_the_same_fields(
    laws: Sequence[CompiledLaw],
) -> list[CompiledLaw]:
    """Give every law the whole batch's field list, NaN where it has no lever.

    A reform may create a lever baseline law does not have (`new_subparameter`
    in `config/law_layers.py`), and restating a parameter file's filing-status
    mapper can leave a law without a field the other laws have. The law that
    lacks the lever carries it as NaN.

    A missing field read by a calculator or required on the household frame is
    refused, since padding it with NaN would produce wrong taxes (for example,
    a NaN `item.salt_limit` fails the infinity check and enables the SALT
    workaround). Padding is applied only to levers no calculator or frame step
    requires.

    Every law comes back with its fields in one order: the first law's, with
    levers only later laws have appended.
    """
    from ..taxes import (
        law_for_calculators,  # here, so the law layer still imports on its own
    )

    field_order: dict[str, CompiledLaw] = {}
    for law in laws:
        for name in law.schema:
            field_order.setdefault(name, law)

    required_fields = set(law_for_calculators.declared_fields()) | (
        set(FRAME_LAW_COLUMNS) - OPTIONAL_FRAME_LAW_COLUMNS
    )
    shared: list[CompiledLaw] = []
    for law in laws:
        missing = [name for name in field_order if name not in law.schema]
        unsupplied = sorted(set(missing) & required_fields)
        if unsupplied:
            raise LawError(
                f"law '{law.alternative}' has no value for "
                f"{', '.join(unsupplied)}, which the calculators or frame steps "
                "read, so it cannot share a compiled program with laws that do. "
                "Padding the field with NaN would give this law a wrong tax "
                "rather than the tax it states."
            )
        empty = np.full(
            (len(law.years), len(FILING_STATUSES), law.max_brackets),
            np.nan,
            np.float64,
        )
        values = {}
        active = {}
        schema = {}
        for name in field_order:
            if name in law.schema:
                values[name] = law.values[name]
                active[name] = law.active[name]
                schema[name] = law.schema[name]
                continue
            values[name] = empty.copy()
            active[name] = np.zeros_like(empty, dtype=bool)
            # The description of the field comes from the law that has the
            # lever, while the count of slots filled is this law's own, and it
            # fills none.
            schema[name] = replace(field_order[name].schema[name], slots_used=1)
        shared.append(replace(law, values=values, active=active, schema=schema))
    return shared


# --------------------------------------------------------------------------
# The structural switches
# --------------------------------------------------------------------------


def charity_double_run_offered(above_the_line_limit, itemized_limit) -> bool:
    """Whether a filer can choose where to report a charitable gift.

    When the law offers both an above-the-line charitable deduction and a
    Schedule A one, the two are mutually exclusive on the form, so the filer
    computes the return both ways and reports whichever costs less. That means
    running the whole 1040 twice. The choice is offered when both limits are
    positive for some filer.
    """
    above = np.asarray(above_the_line_limit)
    item = np.asarray(itemized_limit)
    return bool(np.any((above > 0) & (item > 0)))


def program_fingerprint(charity_double_run: bool, gains_model: bool) -> str:
    """The label under which scenarios share one compiled program.

    Two things decide which functions a scenario's program runs: whether the
    1040 is computed twice for the charitable choice, and whether the
    capital-gains model is composed into the year. Scenarios with the same
    label run the same code.
    """
    return (
        f"charity_double_run={'yes' if charity_double_run else 'no'};"
        f"gains_model={'yes' if gains_model else 'no'}"
    )


def charity_double_run(law: CompiledLaw) -> bool:
    """Whether this law makes the model compute the 1040 twice.

    The law offers the choice when a filer may deduct a charitable gift either
    above the line or on Schedule A. Laws that answer differently run
    different programs and cannot share a compiled batch. The question is
    asked of all four filing statuses, as `taxes/statutory_order.py` asks it.

    The answer must be the same in every year of the run. A law offering the
    choice in some years and not others is refused.
    """
    for name in (CHARITY_ABOVE_THE_LINE_LIMIT, CHARITY_ITEMIZED_LIMIT):
        if name not in law.values:
            raise LawError(
                f"law '{law.alternative}' has no field '{name}', so whether a "
                "filer may choose where to report a charitable gift cannot be "
                "answered"
            )
    # Both limits are single-valued parameters, so slot 0 holds the value
    # `taxes/law_for_calculators.py` gives the calculators. The middle axis
    # is the four filing statuses.
    above = law.values[CHARITY_ABOVE_THE_LINE_LIMIT][:, :, 0]
    itemized = law.values[CHARITY_ITEMIZED_LIMIT][:, :, 0]
    by_year = [
        charity_double_run_offered(above[y], itemized[y]) for y in range(len(law.years))
    ]

    if len(set(by_year)) > 1:
        offered_in = [
            year for year, offered in zip(law.years, by_year, strict=True) if offered
        ]
        raise LawError(
            f"law '{law.alternative}' offers both the above-the-line and the "
            f"itemized charitable deduction in {offered_in} but not in every "
            "year of the run. That changes which functions run from year to "
            "year, and the engine settles the question once per run, so this "
            "law needs the run split into windows that answer it the same way."
        )
    return by_year[0]


__all__ = [
    "FRAME_LAW_COLUMNS",
    "OPTIONAL_FRAME_LAW_COLUMNS",
    "CompiledBatch",
    "charity_double_run",
    "charity_double_run_offered",
    "compile_batch",
    "program_fingerprint",
]
