"""The number of scenarios one compiled projection year runs at once.

The run loop compiles one projection year and calls it once per year, with a
fixed number of scenarios running side by side as lanes (`years/loop.py`).
The default retains the original grouping because the order of GPU sums
affects some reported counts. With TAXMODEL_ADAPTIVE_GROUPS=on, recent
runs on the same GPU tell us the memory cost per lane. The constants below
cover a first run, a new machine or a different workload.

One compiled program holds a single year, so the memory cost of a lane does not
depend on the length of the window. The population block does: it sits on the
device for every year of the run on a machine with device memory of its own.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from taxmodel.run.history import Sample
from taxmodel.years.device import HOST_MEMORY_BUDGET_BYTES

# ---------------------------------------------------------------------------
# Measured memory constants
#
# Measured on an H200 over the full 221,831-household bridge population, from
# production runs of the ordinary command at several lane counts, with and
# without the capital-gains model, over thirty-year and eleven-year windows.
# Production runs are used because the reporting reductions and the run
# directory's writing are part of the peak. Leaving them out understates a
# capital-gains lane by a factor of about 1.8.
#
# The reading is `counters.peak_device_bytes_in_use` in each run's manifest.
# Regressing peaks on lane counts gives a line whose slope is the cost of one
# lane and whose intercept is the memory held at any lane count. The gains and
# plain intercepts agree to within 4%, and the larger is used.
#
# The constants are fitted to the thirty-year runs. The reported tables
# accumulate a year at a time, so an eleven-year run's requirement is
# over-stated by about 6%, which is the safe direction for a memory budget.
# ---------------------------------------------------------------------------

# Device memory one more scenario lane adds to a compiled year that runs no
# behavior modules.
PLAIN_LANE_DEVICE_BYTES = 2_526_631_232  # measured: 2.35 GiB

# The same for a lane running the capital-gains model, which holds extra
# per-household state, mainly the conversion channel's per-household leg rates
# kept from the first execution pass until the behavioral solve reads them, and
# runs the year step twice. A gains lane costs 3.3 times a plain one.
GAINS_LANE_DEVICE_BYTES = 8_328_733_650  # measured: 7.76 GiB

# Device memory held at any lane count: the first year of households, the
# compiled year itself, and the run's fixed structures. The other years of the
# population block are charged below. Of the 0.99 GiB, 0.28 GiB is the first
# year and 0.71 GiB is everything else.
SHARED_DEVICE_BYTES = 1_060_295_437  # measured: 0.99 GiB

# Device memory for one year of the population block: the difference in
# resident bytes between the thirty-year and eleven-year runs, divided by the
# nineteen years between them. The gains and plain runs agree to within 0.1%.
POPULATION_BYTES_PER_YEAR = 305_740_239  # measured: 0.28 GiB

# The population the constants above were measured over. Scaling them in
# proportion to a different household count is an assumption.
MEASURED_HOUSEHOLD_COUNT = 221_831

MAX_WIDTH = 32


def scenarios_per_program(
    n_years: int,
    n_households: int,
    runs_the_gains_model: bool,
    device_total_bytes: int,
    has_its_own_device_memory: bool = True,
    n_scenarios: int | None = None,
    *,
    samples: tuple[Sample, ...] = (),
) -> int:
    """How many lanes fit, before dividing a family into equal-width groups."""
    if not has_its_own_device_memory:
        # On CPU, compiler memory binds. Eight lanes have taken 67 GB of RAM.
        return 1

    scale = n_households / MEASURED_HOUSEHOLD_COUNT
    shared = SHARED_DEVICE_BYTES * scale + (
        (n_years - 1) * POPULATION_BYTES_PER_YEAR * scale
    )
    lane = (
        GAINS_LANE_DEVICE_BYTES if runs_the_gains_model else PLAIN_LANE_DEVICE_BYTES
    ) * scale
    capacity = math.floor((device_total_bytes - shared) / lane)
    if samples:
        # The allocator peak includes the population. The compiled program's
        # demand for outputs and temporaries excludes it. Budget for whichever
        # implies the larger cost per lane, with 15% to spare.
        observed = max(
            max(s.peak_bytes - s.resident_bytes, s.demand_bytes)
            / s.width
            * n_households
            / s.households
            for s in samples
        )
        shared = max(
            shared, max(s.resident_bytes * n_households / s.households for s in samples)
        )
        # Let a new vintage learn its way up from the conservative first
        # run. Beyond the fallback, try at most one more lane than has run
        # successfully. A higher observed cost can shrink the group at once.
        ceiling = max(capacity, max(s.width for s in samples) + 1)
        capacity = min(
            ceiling, math.floor((device_total_bytes - shared) / (1.15 * observed))
        )
    return max(1, min(capacity, MAX_WIDTH, n_scenarios or MAX_WIDTH))


@dataclass(frozen=True)
class GroupPlan:
    capacity: int
    width: int
    history_samples: int


def plan(
    *,
    years: int,
    households: int,
    scenarios: int,
    gains: bool,
    charity: bool,
    detail: bool,
    device_bytes: int,
    gpu: bool,
    history: tuple[Sample, ...],
    adaptive: bool,
) -> GroupPlan:
    """Choose the fewest groups, then the smallest common width for them."""
    # Only compare like windows and code paths. Detail output can request
    # arbitrary columns, so keep it on the original memory budget.
    matches = [
        s
        for s in history
        if adaptive
        and gpu
        and not detail
        and s.gains == gains
        and s.charity == charity
        and s.years == years
        and 0.8 * households <= s.households <= 1.25 * households
    ]
    matches.sort(
        key=lambda s: (abs(s.households - households), abs(s.scenarios - scenarios))
    )
    # Several recent runs of ten scenarios use five lanes even when eight
    # fit. Keep one observation of the widest comparable success so those
    # runs do not make the estimator forget what already fit.
    if len(matches) > 8:
        widest = max(matches, key=lambda s: s.width)
        if widest not in matches[:8]:
            matches[7] = widest
    samples = tuple(matches[:8])
    capacity = scenarios_per_program(
        years, households, gains, device_bytes, gpu, samples=samples
    )
    if not adaptive and scenarios > capacity:
        # Reproduce the original power-of-two menu for families that split.
        capacity = max(n for n in (1, 2, 4, 8, 16, 32) if n <= capacity)
    groups = math.ceil(scenarios / capacity)
    return GroupPlan(capacity, math.ceil(scenarios / groups), len(samples))


def read_device_total_bytes(device) -> int:
    """The device's total memory, or the host budget when it reports none.

    A GPU reports its memory limit through JAX's memory statistics. Under JAX's
    default up-front reservation that limit is three-quarters of the card, the
    same number the constants above were measured against. JAX's CPU backend
    reports nothing, so on a laptop the answer is the host memory budget.
    """
    stats = device.memory_stats()
    if stats is not None and "bytes_limit" in stats:
        return int(stats["bytes_limit"])
    return HOST_MEMORY_BUDGET_BYTES
