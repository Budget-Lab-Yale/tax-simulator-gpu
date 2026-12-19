# Performance

This document holds the model's speed and memory goals, the current
measurements, the settings that affect run time, and the rules for
performance work. The earlier work log is in git history.

## 1. Goals

1. **A ten-scenario, thirty-year, full-behavior run in 3 minutes on a
   GPU, compile included.** Four minutes is acceptable. The time is the
   wall clock from launch to the last file written, with the compile
   cache empty.
2. **One more scenario costs seconds**, whether added to a run or run
   alone.
3. **The model runs on an ordinary 16 GB laptop**, not necessarily in
   3 minutes, but fast enough to work with.
4. **Published numbers never change for speed.** A change must show that
   its outputs are within the measured run-to-run variation of the
   unchanged code. Approximations such as subsampling or lower precision
   are adopted only as a labeled opt-in.
5. **Simple speed is preferred to parallel coordination.** Where there is
   a choice, take the design that is fast on one core or one device.

## 2. What the model does, computationally

One simulated year is four kinds of work:

1. **Taxing each household** under a handful of laws. No household affects
   another. The arithmetic takes milliseconds on a GPU and seconds on a
   CPU.
2. **The derivative of that calculation**, for marginal tax rates. It
   costs two to three times a plain calculation, and is the most expensive
   part to compile.
3. **Sums** to totals and tables.
4. **A small amount of state carried to the next year**: the wealth
   shortfall and the capital-gains stock. This is why years run in order.

On a GPU the arithmetic is fast and the time goes to compiling, host-side
Python, and moving data. On a laptop CPU the arithmetic itself takes the
time, and memory is the binding limit.

## 3. Where a run's time goes

The compiled programs are the projection year and the small programs
that form the population totals, the tax at death spread to heirs, and the
distribution and marginal-rate sums (ARCHITECTURE.md D18). Everything else
is plain Python.

```
plain Python    read the runscript, compile the laws, read the population,
                stack all scenarios' laws once
compile         the projection year, population totals and report programs.
                On a GPU, compile the totals, reports and gains selling
                schedule alongside the year when their input shapes are known
execution 1     plain Python loop over the years calling the projection year.
                A scenario with the capital-gains model keeps only the
                inputs for the selling decision from this pass. A scenario
                without that model forms all its tables here
gains solve     the host prepares the measured rates and runs the selling
                decision on the selected device (GPU on a GPU run)
execution 2     the same loop again with the solved gains tables, forming
                every reported number (capital-gains scenarios only)
plain Python    arrange the answers into tables and write files on a
                helper thread
```

On a GPU reading the full bridge, the first family can start compiling
as soon as the laws, household slots and column names are known. The
compiler uses the shapes and data types of one year at the planned group
width. While it runs, the host finishes reading the population, loads the
heirs, prepares gains inputs, solves the frozen pass and stacks the first
year's inputs. The first year waits for the executable just before calling
it. Later groups in the family reuse the same programs.

The compile timer includes work that overlaps input preparation. The
separate wait timer measures how long the first year still had to wait.
Adding the compile time to the host times would count the overlap twice.
Use process wall time to measure the saving.

These H200 measurements used the ten-scenario, thirty-year runscript.
They predate the September 2026 capital-gains rebuild and the redesign
of the distribution table.

| Measurement | Result | Slurm job |
| --- | --- | --- |
| Whole run, compile cache empty | 209 to 221 s | 25476909 |
| Whole run, compile cache warm | about 100 s | 25479852, 25480171 |
| Projection year before it runs, cache empty | 17.5 s tracing plus 82 s compiling | 25479852, 25480171 |
| Projection year before it runs, cache warm | 24 s: 17.5 tracing, 3.6 loading from the cache, 3.5 building sample inputs | 25479852, 25480171 |
| One pass of thirty years, beyond compile | 18.8 s | 25168544 |

Tracing is the Python step that records the year's array operations before
XLA compiles them or loads them from the cache. An earlier profile found
about 157,000 operations in one simulated year, at about 90 microseconds
each (jobs 25551884, 25552321). The same tax calculation appears several
times in a year. For example, each of the four reform worlds calculates
income tax under two possible exclusions for gains at death. When the
inputs have the same columns, shapes and types, JAX can trace the
calculator once and use it throughout that year's program.

## 4. Settled findings

Each row settles a question by measurement. The job logs hold the detail.

| Finding | Number | Slurm job or commit |
| --- | --- | --- |
| Capping the XLA autotuner does not shorten the compile | about 124 s cold at the default level, level 1 and level 0 | 21336460 |
| Stacking all scenarios' laws once per run, not slicing them year by year in Python | a pass from 88.5 s to 36.1 s | commit 4c1e338 |
| Moving the report sums out of the year program | year compile from 131 s to 100 s; the marginal-rate table alone compiles in about 1 s | commit e020ab9 |
| A shared grouped-sum program for all report tables does not help; the apparent saving came from deleting the gradients | 136.6 s with the gradients kept, against a 129.7 s control | 21399979 |
| Removing the per-year synchronization waits does not change the time | 94.6 s against 94.9 s | not recorded |
| The number of calls to the device does not matter at this scale | 420 calls cost the same as 30 | not recorded |
| One compiled program solving every scenario's gains decision at once | 46.6 s to 8.7 s; whole run 312 s to 270 s | 22018125 |
| Small programs compile fast at production size | the four batched gains-solve programs compile in 3.5 s together | 22019578 |
| Reading the population's year files on eight threads | 13.8 s to 9.9 s; four threads get nearly all of it | 22018968, 22019209 |
| Writing files on a helper thread, and Parquet for the large tables | about 33 s off writing | 21993118, 21993168 |
| Walking the registered discrete changes in a fixed order makes every compiled program identical between runs, so the cache can hit | all 495 programs byte-identical across two runs | 22018583 |
| The compile cache | whole run 229 s cold against 139 s warm; year compile 93.9 s to 22.0 s | 22021628 |
| Cutting each year out of the stacked laws in one compiled operation, and returning the totals as one array per world | a pass from 28.6 s to 18.8 s; whole run from about 215 s to 191 s | 25168544 |
| The first execution of a gains scenario forms no reported numbers | first execution from about 143 s to 127 s | 25476909 |
| Tracing on a background thread does not help, because tracing and the work it overlapped both hold Python's interpreter lock | 99.8 s against 100.5 s warm | 25482161, 25482160 |
| The compile cache on the test suite, sixteen workers | 24 minutes to under 3 | not recorded |
| A faster no-heir distribution sum on the GPU (kept) | 1.120 ms to 0.59 ms; two other small-table changes were reverted because their outputs moved beyond the run-to-run variation | 25024550, 25026393 |
| Two duplicated computations in the year program (an extra payroll calculation and the wealth channel run twice) | about 15 s of compile, not merged | not recorded |
| Tracing the tax and marginal-rate calculators once per input layout and sharing wealth rankings | CPU tracing fell from 14.1 s to 10.5 s. Two three-year reforms took 128.4 s before and 125.3 s after, including compilation. All 25 tables matched exactly. | 37535382, 37535166, 37535584 |
| The same change on one H100, ten scenarios over thirty years | Projection-year compilation averaged 131.0 s before and 126.4 s after. Whole runs took 315.4 and 286.9 s before, 275.7 and 286.0 s after. Startup varied by over 20 s, so the whole-run saving is uncertain. | 37535846 |
| The same change on CPU without the gains model, `perf_reporting_30yr.csv` | One run each took 608.3 s before and 616.3 s after. Both compiled the projection year in 46.3 s. All 34 tables matched exactly. | 37538282, 37538317 |
| Evaluating the two death-gain exclusions with `vmap` or `lax.map` | Both reduced cold CPU compile time but changed counts of filers with nonzero amounts. We kept separate evaluations. | 37534175 |
| Six CPU cores for compilation, then overlapping independent compiles on one H200 | Original build 175.62 s. Parallel compilation and the numerical fixes took 154.70 and 152.15 s. Overlapping the remaining compiles took 138.26 s. | 37654834 |
| Repeating the H200 run with overlapping compilation | 138.20 s, with all ten scenarios in one group. | 37656290 |
| Four CPU cores on one H100 | Original build 274.26 s. With parallel and overlapping compilation, groups of 4 + 4 + 2 took 230.10 s and groups of 5 + 5 took 165.21 s. | 37654833 |
| Final build on a second H100 with six CPU cores | 178.60 s. The runner selected two groups of five from eight comparable measurements. | 37661352 |
| Ten scenarios on an H200 with a smaller memory budget | With 43% of device memory, groups of 4 + 4 + 2 took 175.40, 175.31, 176.55 and 184.36 s. Groups of 5 + 5 took 137.43 and 138.80 s. | 37656290, 37659032 |
| Computing only baseline and mechanical on the first pass (removed) | Saved about 1 s on the H200. On the thirty-year CPU run, differences in marginal rates changed income conversion and moved a receipt by $5.55 million. Both passes reuse the same compiled year. | 37654834, 37656290, 37655547, 37655548, 37658973 |
| Starting the first GPU compile from the bridge layout, cold cache | On one H200 the control took 133.77 and 130.50 s. Early compilation took 114.82 and 115.81 s. The average saving was 16.82 s (12.7%). | 37698080 |
| Early compilation with deterministic GPU operations, cold cache | On a second H200 the control took 164.89 s and early compilation took 142.13 s. All 10,947,660 numeric values across 121 tables matched exactly. | 37699065, 37699069 |
| Early compilation with the cache enabled | The first run of each version took 132.21 s on the control and 117.23 s on the branch. Repeat runs took 73.33 and 74.35 s on the control and 69.07 s on the branch. | 37699116 |

The December 18 comparisons used `ten_top_tax_30yr.csv` in fresh Python
processes on the same card within each comparison. Timings include startup,
compilation and writing the results. JAX and CUDA compilation caches were
off except in the cache-enabled comparison. These performance tests
accepted the existing estate and capital-gains calibration warnings
and reused the 2055 heir data in 2056.

**Starting the first compile earlier.** We compared `cae7dd3a` with
`e18c7c27` using six CPU cores, 221,831 household slots and a single
group of ten scenarios. With cold caches, we ran the control first and
last. Compilation itself took about 71 s in all four runs. On the branch,
the first year waited 43.6 and 44.5 s for the programs. The population
read took 17.5 and 17.4 s during compilation, up from 9.3 and 9.0 s on
the control. This absorbed some of the 27 s of overlap. Peak GPU memory
stayed near 50 GB for both versions.

The cache-enabled comparison used the same H200 with a fresh job-local
cache. The branch still took 73.7 s to compile after the control had run.
On the repeat, the branch took 13.2 s to trace and load the programs and
the first year waited less than 0.1 s. Its 4.77 s saving against the
mean warm control is based on one warm branch run.

With normal GPU operations, all 411,600 counts matched in both comparisons
(jobs 37698166 and 37699118). Across the five control and four branch runs
on that card, we compared every pair of controls and every control with
every branch run (job 37700830). The median root mean square difference
over 12,000 receipt amounts was $1,317.53 between controls and $1,317.80
between versions. The largest gaps were $100,439 and $101,084 respectively,
both on the 2046 conventional total budget effect for `s_ord_r50` (about
$12 trillion). The largest distribution-table gaps were $116.2 million
between controls and $113.0 million between versions.

**Checking the compilation changes.** To isolate performance from the
changes to counts, payment timing and gains retiming, both the control and
the new code used the updated rules. On the H200, all counts matched.
The largest absolute receipt difference was $4,804 with overlapping
compilation and $100,105 between controls. The largest distribution-table
differences were $66.2 million and $87.6 million respectively (job 37654836).
With deterministic GPU operations, all 10,947,660 numbers matched at the
same group size (jobs 37658049 and 37658051).

On the four-core H100 run, weighted counts matched the corrected
control across all 121 tables. Comparing two groups of five to the
control, the largest absolute receipt difference was $34,798, compared
with $100,127 between controls. The largest distribution-table gap was
$58.3 million, above the $43.8 million between controls. Overlapping the
compiles while keeping the original group sizes gave a $71.1 million
gap in that table (job 37654835).

To check removal of the experimental paths, we ran the selected
implementation before and after cleanup on the second H100. With
deterministic operations and groups of four in both runs, all 10,947,660
numbers across 121 tables matched exactly (jobs 37661352 and 37661353).

**Checking the grouping changes.** Limiting the H200 with
`XLA_CLIENT_MEM_FRACTION=0.43` forced the ten scenarios to split.
All 411,600 entries in columns beginning with `n_` matched across six runs.
We measured the root mean square difference over 24,000 receipt entries
for each pair. The median was $904.48 for the six pairs of four-wide
runs and $903.70 for the eight pairs comparing four with five. The
largest absolute gaps were $100,105 between four-wide runs, $100,750
across widths and $100,773 between five-wide runs. Among receipts that
matched exactly in all four controls, the largest change was $0.22.
Some individual distribution rows fell outside the four-control range
(job 37659049).

The earlier December 2026 calculator benchmarks used fresh Python processes with
`TAXMODEL_COMPILE_CACHE=off`, `JAX_ENABLE_COMPILATION_CACHE=false` and
`--accept-stale-calibration` throughout. The three-year CPU run combined
`pc_cgr50_deemede5` and `prx_corp_deemed_e5` for 2027–2029. Both tax gains
at death. The GPU run used `config/runscripts/archive/tests/ten_top_tax_30yr.csv`
in groups of four, four and two. These two benchmarks ran the original code,
the revision twice, then the original again on the same node. Wall times
include Python startup, compilation and writing the results. In all three
workloads, the operations leading to each annual output matched when
lowered to StableHLO on CPU (job 37537517).

**GPU reproducibility.** The order of floating-point sums can change from
run to run. In the H100 comparison, the largest receipt difference as a
fraction of its column maximum was 1.28 × 10⁻⁷ between controls and
8.23 × 10⁻⁸ between versions. A count of nonzero amounts is much more
sensitive when a tiny residual counts as nonzero. Under the former
exact-zero rule, in the 2034 conventional results for `s_wealth_r2_t50`, four unchanged
runs counted 38.9 to 61.3 million filers in `n_kg_pref`. The two revised
runs counted 64.7 and 65.8 million. The corresponding dollar totals agreed
to ten significant digits across all six runs (jobs 37534200, 37535846,
37535859, 37537281 and 37539817).

**Keep the GPU settings fixed when comparing versions.** In a separate
H100 check with `XLA_FLAGS=--xla_gpu_deterministic_ops=true`, the original
and revised code matched exactly across all 121 tables (jobs 37539950
and 37539952). But the original code produced materially different
receipts in that job than in the default job for all ten scenarios.
For example, the 2056 conventional `total_budget_effect` in
`s_cg_r40/receipts.csv` differed by $125.9 billion (job 37541394).
That comparison used different nodes. A follow-up on fixed inputs
reproduced an error in the step that shifts gains between years under
the deterministic flag (job 37550763). Each age group's total gains
should stay the same when only the timing changes.

`behavior/kg/timing.py` now keeps the gains that stay in their original
year in place and adds moved gains once at the destination. A synthetic
test checks every age and year in two scenarios. With deterministic
operations enabled, the old code failed on 3,602 of 3,780 entries. The
revised version passed with the flag both on and off (job 37550991).
The flag remains off by default.

## 5. Settings that affect run time

**GPU.** `jobs/runscript_run.sbatch`, which `taxmodel-run --slurm`
submits, asks for one H200 on the `gpu_h200` partition with 6 CPUs and
240 GB of host memory. The `gpu` partition holds L40S cards. On B200 nodes
the pinned JAX build can crash at compile time; disabling XLA
command-buffer capture (`--xla_gpu_enable_command_buffer=`) avoids the
crash at some cost in speed.

**Parallel GPU compilation.** The Slurm job uses `SLURM_CPUS_PER_TASK`
for XLA's parallel LLVM compilation. With one CPU or no count, it leaves
the compiler settings alone. The job looks for `ptxas` and `nvlink` in
the toolkit named by `CUDA_HOME`, `CUDA_PATH` or `EBROOTCUDA`, in that
order, defaulting to Bouchet's CUDA 12.9.1. It skips this optimization
if either tool is missing or `XLA_FLAGS` already sets the CUDA directory
or compilation parallelism. Other XLA flags are preserved.

**Scenarios per compiled program.** Scenarios with the same code paths
share one compiled year. The runner uses the fewest groups that fit in
memory, then the smallest common width that serves them. With room for
six scenarios, ten run in two groups of five. Sizing requires no extra
compilation. The manifest records `estimated_capacity`, `history_samples`
and `scenarios_per_program` for each family.

**Weighted counts.** A tax unit contributes its survey weight to a dollar
count in `form1040.csv`, `payroll.csv` or `wealth.csv` when the absolute
amount is at least $0.01 before weighting. Dollar sums still include all
amounts at full precision. The simple-filer indicator applies this test to
income and deduction amounts that disqualify a return. Filing and itemizing
flags, counts of units and dependents, and mortality-weighted estate
figures keep their own definitions. The run
manifest records `reporting.minimum_counted_dollars` so readers can tell
which count rule was used.

**Payment timing.** `taxes/calc/remit.py` estimates the share paid at
filing by dividing interest, dividends and taxable gains by adjusted
gross income (AGI). When both the combined amount and AGI are below
$0.000001 in absolute value, the model now applies its zero-AGI rule
and assigns the whole payment to withholding or quarterly payments.
Exactly zero AGI still triggers this rule regardless of the numerator.
This preserves the annual payment and can change fiscal-year receipts.

**Memory history.** A first run scales the measured costs in
`run/group_size.py` by the number of tax units and the projection length.
A new Tax-Data vintage always starts fresh, even at the same population
size. CPU runs stay at one scenario because compiler memory limits them.

For example, with ten scenarios over thirty years, a sizing test for a new
400,000-unit vintage selected a width of three on the H100 and five on
the H200. This checked the memory calculation only. The simulation data
in the benchmarks contained 221,831 units (job 37661716).

The GPU estimator reads `resources/performance/run_history.csv` and up to
eight completed runs of the same script in the output directory. It looks
back 50 commits for the same Tax-Data vintage, GPU model, JAX library
version, year count, gains model switch and charitable double-run switch.
It uses up to eight measurements from similarly sized populations, favoring
similar scenario counts, the same cluster and CPU model, and recent commits.
One place is reserved for the widest comparable success, so repeated
small batches do not erase evidence that a wider group fits.
The estimator excludes historical measurements for custom detail columns
or an unknown Tax-Data vintage. A run with several families has one
shared peak, so its individual families cannot supply peak measurements.

For each match the estimator compares two costs per scenario. One is the
allocator peak less the resident population. The other is the compiled
program's demand for temporary storage and outputs. It scales the larger
to the current population and adds 15% to the highest cost across the
matches. Above the first-run estimate, it allows at most one more scenario
than the widest successful measurement, up to 32 total. An unexpected
change in the compiled program can still exhaust memory.

**Updating the shared history.** Runs write counters in their own manifests.
Periodically run `python -m taxmodel.run.history OUTPUT_ROOT` from the
checkout to merge them into the CSV. The command also accepts individual
run manifest paths. Repeating an import leaves one copy of each measurement.
Review the CSV with the code changes. It records hardware, versions, run
dimensions, memory and timing, without scenario names, file paths or tax
results. Older measurements lack a CPU model, so that field is blank.

**Compile cache.** On by default, in `~/.cache/tax-simulator-gpu/xla` (or
under `XDG_CACHE_HOME`). Set `TAXMODEL_COMPILE_CACHE` to a path to use
another directory, or to `off` to run without it. The cache is keyed on
the program text, the compiler version and the device, so changed code
always recompiles. Programs that compiled in under 2 seconds are not
stored. The 2 GB size limit is enforced only when the `filelock` package
is installed. Deleting the directory is always safe
(`run/compile_cache.py`).

**Laptop.** With no graphics card the population is read one year at a
time instead of all at once, and each program runs one scenario with
a 12 GB host memory budget (`years/device.py`). Section 6 covers host
memory.

**Memory diagnostics.** `TAXMODEL_MEMORY_LEDGER=on` prints memory at each
phase of a run; `TAXMODEL_MEMORY_TRIM_EVERY_YEAR=on` asks the C library to
return freed memory after every year; `TAXMODEL_MEMORY_PYTHON_HEAP=on`
traces Python's own allocations (`run/host_memory.py`).

## 6. Host memory on a machine with no graphics card

The peak host memory of a projection run has been measured on Bouchet
with no graphics card.

- The largest holder was the C library, keeping the freed temporaries of
  every projection year. The run now asks it at startup to serve blocks of
  128 KB and over with `mmap`, which are returned when freed
  (`run/host_memory.set_the_c_library_allocation_thresholds`, called from
  `taxmodel/__init__.py`). On Linux with no graphics card that took the
  thirty-year two-scenario run from 26.0 GB to 13.5 GB of peak resident
  memory, with the same numbers and about a tenth more time (jobs 24852776
  and 24852778, the second under a hard 16 GB cap).
- The call has to come before JAX is imported. Made after, the same run
  peaks at 15.1 GB (job 24848951), because the C library keeps the
  thresholds it was using for memory it has already taken.
- Windows and macOS have different allocators, and neither has been
  measured.

### Measuring it on a laptop

`config/runscripts/tests/laptop_gains_30yr.csv` is the runscript to use:
the baseline and one capital-gains reform, 2026 through 2055, which is
the largest thing a laptop is asked to do. Run it with the ledger on:

```
set TAXMODEL_MEMORY_LEDGER=on
taxmodel-run config/runscripts/tests/laptop_gains_30yr.csv --accept-stale-calibration
```

The ledger prints one line at each named phase of the run: resident
memory, the peak so far, the total size of the live JAX arrays, and
Arrow's pool. Send back the whole log. The three numbers that matter are
the highest peak any line reports, which phase it belongs to, and the
wall clock the run prints at the end.

On Windows the ledger reads the operating system's memory figures through
`ctypes`; on macOS it reports only the peak. That code has never run on
either. If a line shows `n/a` where a gigabyte figure belongs, or the run
stops in `run/host_memory.py`, report it.

The two one-scenario runscripts beside it (`laptop_plain_30yr.csv`,
`laptop_gains_only_30yr.csv`) split the peak between the baseline and the
gains scenario, and `laptop_gains_3yr.csv` is the same two scenarios over
three years, for a quick check that a machine runs the model at all. On
Bouchet the same measurement runs as a Slurm job:
`jobs/run_with_memory_sampling.sbatch` for one run's peak, and
`jobs/memory_decomposition.sbatch` to break a peak into holders.

## 7. Rules for performance work

1. One change per worktree.
2. Every change is measured on the ten-scenario, thirty-year H200 run
   against a same-node control, and every published file is compared
   with `jobs/compare_run_outputs.py` against the measured run-to-run
   variation (section 4).
3. The full test suite runs green in a Slurm job before any merge.
4. A speed claim cites a Slurm job ID, or says it is an estimate.
5. A settled measurement gets a row in section 4.
