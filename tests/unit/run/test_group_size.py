"""Tests for the group-size arithmetic in taxmodel.run.group_size.

These tests state their expectations in terms of the module's own constants,
so they hold for any measured values in which a gains lane needs more memory
than a plain one. One test checks that directly.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from taxmodel.run import group_size, grouping, history
from taxmodel.years.device import HOST_MEMORY_BUDGET_BYTES

GIB = 1024**3

# Shorthand for calling the function at the household count the constants were
# measured at, where no scaling happens. Eleven years is the test runscript's
# window; one test below checks that the lane cost does not depend on it.
MEASURED = {"n_years": 11, "n_households": group_size.MEASURED_HOUSEHOLD_COUNT}


def population_bytes(n_years: int) -> int:
    """What the resident population block adds, beyond the year in the overhead."""
    return (n_years - 1) * group_size.POPULATION_BYTES_PER_YEAR


def device_bytes_for(
    n_scenarios: float,
    per_lane_bytes: int,
    n_years: int = 11,
) -> int:
    """A card just big enough for the overhead, the population, and n lanes."""
    return int(
        group_size.SHARED_DEVICE_BYTES
        + population_bytes(n_years)
        + n_scenarios * per_lane_bytes
    )


# ---------------------------------------------------------------------------
# The arithmetic
# ---------------------------------------------------------------------------


def test_capacity_uses_all_the_whole_lanes_that_fit():
    device = device_bytes_for(11.75, group_size.PLAIN_LANE_DEVICE_BYTES)
    assert (
        group_size.scenarios_per_program(
            **MEASURED, runs_the_gains_model=False, device_total_bytes=device
        )
        == 11
    )


def test_an_exact_fit_is_kept():
    device = device_bytes_for(8, group_size.PLAIN_LANE_DEVICE_BYTES)
    assert (
        group_size.scenarios_per_program(
            **MEASURED, runs_the_gains_model=False, device_total_bytes=device
        )
        == 8
    )


def test_room_beyond_the_maximum_width_is_unused():
    device = device_bytes_for(1000, group_size.PLAIN_LANE_DEVICE_BYTES)
    assert (
        group_size.scenarios_per_program(
            **MEASURED, runs_the_gains_model=False, device_total_bytes=device
        )
        == group_size.MAX_WIDTH
    )


def test_a_machine_too_small_for_the_arithmetic_still_runs_groups_of_one():
    # A device smaller than the shared overhead makes the subtraction
    # negative; the answer is still 1, never 0 or negative. This is the
    # laptop, and a group of one is exactly what it runs.
    device = group_size.SHARED_DEVICE_BYTES // 2
    assert (
        group_size.scenarios_per_program(
            **MEASURED, runs_the_gains_model=False, device_total_bytes=device
        )
        == 1
    )
    assert (
        group_size.scenarios_per_program(
            **MEASURED, runs_the_gains_model=True, device_total_bytes=device
        )
        == 1
    )


def test_gains_scenarios_get_smaller_groups_than_plain_ones():
    assert group_size.GAINS_LANE_DEVICE_BYTES > group_size.PLAIN_LANE_DEVICE_BYTES
    device = device_bytes_for(8, group_size.PLAIN_LANE_DEVICE_BYTES)
    plain = group_size.scenarios_per_program(
        **MEASURED, runs_the_gains_model=False, device_total_bytes=device
    )
    gains = group_size.scenarios_per_program(
        **MEASURED, runs_the_gains_model=True, device_total_bytes=device
    )
    assert plain == 8
    assert gains < plain


def test_a_lane_costs_the_same_however_long_the_window_is():
    """Only the resident population needs extra space for twenty more years."""
    device = device_bytes_for(8, group_size.GAINS_LANE_DEVICE_BYTES)
    extra = 20 * group_size.POPULATION_BYTES_PER_YEAR
    households = group_size.MEASURED_HOUSEHOLD_COUNT
    assert group_size.scenarios_per_program(11, households, True, device) == 8
    assert group_size.scenarios_per_program(31, households, True, device) == 7
    assert group_size.scenarios_per_program(31, households, True, device + extra) == 8


def test_fewer_households_leave_room_for_more_lanes():
    device = device_bytes_for(5, group_size.PLAIN_LANE_DEVICE_BYTES)
    at_full_population = group_size.scenarios_per_program(
        **MEASURED, runs_the_gains_model=False, device_total_bytes=device
    )
    at_half_population = group_size.scenarios_per_program(
        n_years=11,
        n_households=group_size.MEASURED_HOUSEHOLD_COUNT // 2,
        runs_the_gains_model=False,
        device_total_bytes=device,
    )
    assert at_full_population == 5
    assert at_half_population > at_full_population


def test_a_machine_with_no_device_memory_runs_one_scenario_at_a_time():
    """The laptop rule, and it does not depend on how big the budget looks.

    On a CPU the width is limited by what the XLA compiler holds while it
    builds the program, not by what the run holds while it executes, which is
    what these constants measure. A four-year, three-scenario run sized at eight
    lanes by the arithmetic below reached 67 GB of host memory compiling it and
    was killed (Slurm job 21946963), so the answer there is one, whatever
    number the machine reports.
    """
    for budget in (12 * GIB, 64 * GIB, 512 * GIB):
        for gains in (False, True):
            assert (
                group_size.scenarios_per_program(
                    n_years=31,
                    n_households=group_size.MEASURED_HOUSEHOLD_COUNT,
                    runs_the_gains_model=gains,
                    device_total_bytes=budget,
                    has_its_own_device_memory=False,
                )
                == 1
            )


# ---------------------------------------------------------------------------
# Reading the device's total memory
# ---------------------------------------------------------------------------


class FakeGpu:
    """A device that reports its memory, the way a real GPU does."""

    def memory_stats(self):
        return {"bytes_limit": 80 * GIB, "bytes_in_use": 5 * GIB}


class FakeCpu:
    """A device that reports nothing, the way JAX's CPU backend does."""

    def memory_stats(self):
        return None


def test_a_device_that_reports_memory_is_believed():
    assert group_size.read_device_total_bytes(FakeGpu()) == 80 * GIB


def test_a_device_that_reports_nothing_gets_the_laptop_budget():
    assert group_size.read_device_total_bytes(FakeCpu()) == HOST_MEMORY_BUDGET_BYTES


@pytest.mark.parametrize(
    ("count", "expected"),
    [(1, 1), (3, 3), (8, 8), (9, 5), (10, 5), (15, 8), (16, 8), (17, 6)],
)
def test_family_width_avoids_padding_without_adding_groups(count, expected):
    family = grouping.Family(False, None, True, tuple(range(count)))
    population = SimpleNamespace(
        universe=SimpleNamespace(n_slots=group_size.MEASURED_HOUSEHOLD_COUNT)
    )
    machine = grouping.RunMachine(
        device_total_bytes=device_bytes_for(8, group_size.GAINS_LANE_DEVICE_BYTES),
        has_its_own_device_memory=True,
    )
    assert (
        grouping.group_plan_for(
            family, tuple(range(2027, 2038)), population, machine
        ).width
        == expected
    )


def test_balancing_keeps_cpu_families_at_one_lane():
    family = grouping.Family(False, None, True, tuple(range(10)))
    population = SimpleNamespace(universe=SimpleNamespace(n_slots=1))
    machine = grouping.RunMachine(512 * GIB, False)
    assert grouping.group_plan_for(family, (2027,), population, machine).width == 1


@pytest.mark.parametrize(
    ("count", "expected"), [(10, 10), (11, 11), (12, 6), (18, 9), (22, 11)]
)
def test_splitting_also_uses_capacity_between_powers_of_two(count, expected):
    family = grouping.Family(False, None, True, tuple(range(count)))
    population = SimpleNamespace(
        universe=SimpleNamespace(n_slots=group_size.MEASURED_HOUSEHOLD_COUNT)
    )
    machine = grouping.RunMachine(
        device_bytes_for(11, group_size.GAINS_LANE_DEVICE_BYTES),
        True,
        adaptive_groups=True,
    )
    assert (
        grouping.group_plan_for(
            family, tuple(range(2027, 2038)), population, machine
        ).width
        == expected
    )


def test_exact_family_fit_still_respects_maximum_program_width():
    assert (
        group_size.scenarios_per_program(
            **MEASURED,
            runs_the_gains_model=True,
            device_total_bytes=512 * GIB,
            n_scenarios=40,
        )
        == 32
    )


def test_six_lanes_run_ten_scenarios_in_two_groups_without_padding():
    plan = group_size.plan(
        years=11,
        households=group_size.MEASURED_HOUSEHOLD_COUNT,
        scenarios=10,
        gains=True,
        charity=False,
        detail=False,
        gpu=True,
        history=(),
        adaptive=True,
        device_bytes=device_bytes_for(6, group_size.GAINS_LANE_DEVICE_BYTES),
    )
    assert plan == group_size.GroupPlan(capacity=6, width=5, history_samples=0)


def observation(**changes):
    sample = history.Sample(
        written_at="2026-12-17",
        commit="abc",
        dirty=0,
        location="bouchet",
        backend="gpu",
        device_kind="GPU",
        cpu_model="CPU",
        jaxlib="0.7.0",
        tax_data_vintage="old",
        households=221831,
        years=30,
        scenarios=10,
        gains=1,
        charity=0,
        detail=0,
        width=10,
        resident_bytes=9_231_292_530,
        peak_bytes=50_056_630_784,
        demand_bytes=53_560_020_710,
        free_bytes=54_527_406_080,
        compile_seconds=120,
        execute_seconds=27,
    )
    return replace(sample, **changes)


def plan_for(*measurements, **changes):
    options = {
        "years": 30,
        "households": 221831,
        "scenarios": 16,
        "gains": True,
        "charity": False,
        "detail": False,
        "gpu": True,
        "device_bytes": 63_700_000_000,
        "history": measurements,
        "adaptive": True,
    }
    return group_size.plan(**{**options, **changes})


def test_observed_demand_allows_two_groups_instead_of_three():
    assert plan_for() == group_size.GroupPlan(6, 6, 0)
    assert plan_for(observation()) == group_size.GroupPlan(8, 8, 1)
    # Although ten once fit, they left very little headroom.
    assert plan_for(observation(), scenarios=10) == group_size.GroupPlan(8, 5, 1)


def test_measurements_can_reduce_capacity_and_limit_extrapolation():
    assert plan_for(observation(demand_bytes=100_000_000_000)).capacity == 4
    assert plan_for(observation(peak_bytes=110_000_000_000)).capacity == 4
    assert (
        plan_for(
            observation(width=4, peak_bytes=24_000_000_000, demand_bytes=20_000_000_000)
        ).capacity
        == 6
    )
    assert plan_for(observation(), device_bytes=2_000_000_000).capacity == 1


def test_only_similar_workloads_count_and_laptops_ignore_history():
    runs = [
        observation(gains=0),
        observation(charity=1),
        observation(years=11),
        observation(households=1000),
    ]
    assert plan_for(*runs) == plan_for()
    assert plan_for(observation(), detail=True) == plan_for()
    assert plan_for(observation(), gpu=False) == group_size.GroupPlan(1, 1, 0)


def test_bounded_sample_prefers_similar_workloads_and_budgets_for_the_worst():
    near = observation(scenarios=16)
    expensive = replace(near, demand_bytes=100_000_000_000)
    assert plan_for(expensive, near).capacity == 4
    distant = replace(expensive, scenarios=2, width=2)
    assert plan_for(distant, *[near] * 8) == group_size.GroupPlan(8, 8, 8)


@pytest.mark.parametrize(("households", "capacity"), [(400_000, 3), (463_907, 2)])
def test_first_run_on_a_larger_population_uses_scaled_fallback(households, capacity):
    result = plan_for(observation(), households=households)
    assert result.history_samples == 0
    assert result.capacity == capacity


def test_a_new_vintage_can_grow_one_lane_at_a_time():
    sample = observation(
        households=400_000,
        width=3,
        demand_bytes=29_000_000_000,
        resident_bytes=17_000_000_000,
        peak_bytes=39_000_000_000,
    )
    assert plan_for(sample, households=400_000).capacity == 4


def test_all_widths_minimize_groups_then_padding():
    for capacity in range(1, group_size.MAX_WIDTH + 1):
        budget = device_bytes_for(capacity, group_size.GAINS_LANE_DEVICE_BYTES, 30)
        for count in range(1, 101):
            width = plan_for(scenarios=count, device_bytes=budget).width
            groups = (count + width - 1) // width
            assert 1 <= width <= capacity
            assert (groups - 1) * capacity < count
            assert (width - 1) * groups < count


def test_default_keeps_the_original_batches_and_skips_the_lookup(monkeypatch):
    device = SimpleNamespace(
        device_kind="H100", memory_stats=lambda: {"bytes_limit": 63_700_000_000}
    )
    monkeypatch.setattr(grouping.jax, "devices", lambda: [device])
    calls = []

    def recent(*args):
        calls.append(args)
        return [observation()]

    monkeypatch.setattr(history, "recent", recent)
    monkeypatch.delenv("TAXMODEL_ADAPTIVE_GROUPS", raising=False)
    machine = grouping.read_the_machine("old", None)
    family = grouping.Family(False, None, True, tuple(range(8)))
    population = SimpleNamespace(universe=SimpleNamespace(n_slots=221831))
    years = tuple(range(2027, 2057))
    assert grouping.group_plan_for(family, years, population, machine).width == 4
    assert calls == []

    monkeypatch.setenv("TAXMODEL_ADAPTIVE_GROUPS", "on")
    machine = grouping.read_the_machine("old", None)
    assert grouping.group_plan_for(family, years, population, machine).width == 8
    assert len(calls) == 1
    assert calls[0][2] == "old"


def test_default_reproduces_every_original_width():
    for capacity in range(1, group_size.MAX_WIDTH + 1):
        budget = device_bytes_for(capacity, group_size.GAINS_LANE_DEVICE_BYTES, 30)
        for count in range(1, 101):
            width = plan_for(
                observation(), scenarios=count, device_bytes=budget, adaptive=False
            ).width
            limit = count if count <= capacity else 2 ** (capacity.bit_length() - 1)
            groups = (count + limit - 1) // limit
            assert width == (count + groups - 1) // groups


def test_repeated_small_groups_do_not_erase_a_wider_success():
    smaller = observation(
        width=5, peak_bytes=30_000_000_000, demand_bytes=27_000_000_000
    )
    wider = observation(
        scenarios=8, width=8, peak_bytes=42_000_000_000, demand_bytes=43_000_000_000
    )
    recent = [replace(smaller, written_at=str(i)) for i in range(12)]
    assert plan_for(*recent, wider, scenarios=10) == group_size.GroupPlan(8, 5, 8)
