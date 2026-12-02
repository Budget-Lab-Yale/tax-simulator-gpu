"""`tax_law.csv`: the resolved law each scenario ran, by year.

Every scenario writes out the resolved year-by-parameter law it ran under, so
a reader can look up the standard deduction in 2031 in this run without
re-reading the YAML tree and re-doing the indexation.

The table has no `world` column. The five worlds differ in the household frame
the tax is calculated on, not in the law: the `baseline` world runs baseline
law and the other four run the reform's law. The `law` column says which of
the two a row belongs to. A scenario that names no reform folder runs the same
law twice, and its two blocks of rows are identical.

Rows are long in year and filing status, with one column per compiled law
field and a field with several brackets spread across numbered columns. A
bracket slot the law does not use, or a year before the first one the
parameter file states a value for, is written as NA. A limit that does not
bind is written as Inf.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from taxmodel.law.compile import FILING_STATUSES

# The values of the `law` column. The reform block is the law the scenario's
# reform folders produced; the baseline block is current law, against which
# the reform's revenue effect is measured.
LAW_BASELINE = "baseline"
LAW_REFORM = "reform"


def tax_law_table(scenario_law: Any, baseline_law: Any) -> pd.DataFrame:
    """Both compiled laws of one scenario, as one long table.

    Each argument is a `law.compile.CompiledLaw`. The columns are `law`,
    `year`, `filing_status`, and then one column per compiled law field, in
    the order the compiler lays them out. When the two laws fill different
    numbers of bracket slots for a field, both blocks widen that field to the
    larger slot count so every row shares one uniform column layout.
    """
    field_names, slots_by_field = _shared_layout(baseline_law, scenario_law)
    blocks = [
        _one_law(baseline_law, LAW_BASELINE, field_names, slots_by_field),
        _one_law(scenario_law, LAW_REFORM, field_names, slots_by_field),
    ]
    return pd.concat(blocks, ignore_index=True)


def _shared_layout(
    baseline_law: Any, scenario_law: Any
) -> tuple[list[str], dict[str, int]]:
    """Unified field order and slot count across baseline and reform laws."""
    field_names: list[str] = list(baseline_law.schema)
    seen = set(field_names)
    for name in scenario_law.schema:
        if name not in seen:
            field_names.append(name)
            seen.add(name)

    slots_by_field: dict[str, int] = {}
    for name in field_names:
        baseline_slots = (
            baseline_law.schema[name].slots_used if name in baseline_law.schema else 0
        )
        scenario_slots = (
            scenario_law.schema[name].slots_used if name in scenario_law.schema else 0
        )
        slots_by_field[name] = max(1, baseline_slots, scenario_slots)
    return field_names, slots_by_field


def _column_names(
    field_names: Sequence[str], slots_by_field: Mapping[str, int]
) -> list[str]:
    """Column names for the wide law table, in field order."""
    columns: list[str] = []
    for name in field_names:
        slots = slots_by_field[name]
        if slots <= 1:
            columns.append(name)
        else:
            columns.extend(f"{name}{i + 1}" for i in range(slots))
    return columns


def _one_law(
    law: Any,
    label: str,
    field_names: Sequence[str],
    slots_by_field: Mapping[str, int],
) -> pd.DataFrame:
    header = ["year", "filing_status", *_column_names(field_names, slots_by_field)]
    rows: list[list[Any]] = []
    for y, year in enumerate(law.years):
        for f, status in enumerate(FILING_STATUSES):
            row: list[Any] = [year, status]
            for name in field_names:
                slots = slots_by_field[name]
                if name not in law.values:
                    row.extend([float("nan")] * slots)
                    continue
                values = law.values[name][y, f, :slots].tolist()
                if len(values) < slots:
                    values.extend([float("nan")] * (slots - len(values)))
                row.extend(values)
            rows.append(row)
    table = pd.DataFrame(rows, columns=header)
    table.insert(0, "law", label)
    return table
