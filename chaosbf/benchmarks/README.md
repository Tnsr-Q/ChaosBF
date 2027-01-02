# Adaptive search benchmark

The [preregistered protocol](PROTOCOL.md) compares depth 0 and depth 4 in the
same Python zoom-grid implementation. Both arms count discovery on the same
256 original bins. The protocol was committed before the held-out evaluation.

From the repository root with Python 3.12:

```sh
python -m pip install -r requirements.txt numpy==2.3.5
python3 -m unittest discover -s chaosbf/tests -p test_adaptive_benchmark.py
python3 chaosbf/benchmarks/adaptive_search.py --output results/adaptive-benchmark
```

Use a new output directory for each run. The
[Actions workflow](../../.github/workflows/adaptive-search-benchmark.yml)
publishes the benchmark artifact for each relevant PR. It can also be run
manually on a selected revision.

| Artifact file | Contents |
| --- | --- |
| `manifest.json` | Tested Git revision, runtime versions, reproduction command, and SHA-256 and size for every payload file |
| `protocol.json` | Exact experiment configuration |
| `per_seed.csv` | One row per run, including raw budgets, coverage, capacities, fitness, runtime, proposal counts and edit-size distributions |
| `paired_deltas.csv` | Adaptive-minus-fixed differences within each seed, budget and policy |
| `paired_summary.csv` | Paired means, seed counts by direction and percentile bootstrap intervals |
| `runs/*.json` | Full grid archive, completed schedule windows, and VM telemetry for each evaluation |

Runtime measures the sequential grid run and its instrumentation, excluding
artifact encoding and analysis. The tick budget includes founders and any
terminal evaluation shortened by the remaining budget. `short_budget_caps`
counts shortened caps. `budget_truncations` counts evaluations that reached that
cap and could still execute. `early_vm_halts` counts evaluations that ended
before their assigned cap. Empty CSV acceptance rates and intervals indicate
unavailable quantities. Edit histograms distinguish search-level substitutions
(including zero edits) from actual eligible VM proposals. Radius updates count
completed tuning windows, while radius changes count actual changes.

## Results

The exploratory run reproduced the specified five seeds and evaluation count.
Its common-grid mean was 4.00 bins in each arm. One seed favored refinement,
two tied and two favored depth zero. The paired mean was 0.00 bins with a
95% interval of [−0.80, 1.00]. Actual VM ticks ranged from 17,377 to 18,240
in the fixed arm and 17,261 to 18,240 in the adaptive arm. These measurements
use the settings from the current regression fixture where historical details
were unavailable.

In the 12 held-out baseline seed pairs, common-grid occupancy averaged 4.17
bins in both arms for both budgets. The paired delta was **0.00 bins** with a
95% interval of **[−0.67, 0.75]** in both comparisons. Adaptive search found
more coarse bins in four pairs, tied in three and found fewer in five.
Adaptive leaf occupancy increased by 3.58 at the matched offspring budget
and 3.67 at the matched tick budget. The increased leaf counts describe
finer archive subdivisions.

| Held-out policy | Paired coarse-bin delta at 300 offspring | Paired coarse-bin delta at 18,000 VM ticks |
| --- | ---: | ---: |
| Baseline | 0.00 [−0.67, 0.75] | 0.00 [−0.67, 0.75] |
| Controller off | 0.00 [−0.67, 0.75] | 0.00 [−0.67, 0.75] |
| Gate off | +0.08 [−0.67, 0.92] | +0.08 [−0.67, 0.92] |
| Frozen emitters | −0.17 [−0.83, 0.58] | −0.08 [−0.75, 0.67] |
| Random only | +0.08 [−0.58, 0.75] | 0.00 [−0.58, 0.58] |

Every matched-tick run spent exactly 18,000 ticks. Held-out baseline runs with
matched offspring counts varied in tick cost, and the matched-tick baseline
varied in offspring count (296–301 fixed and 296–310 adaptive). The gate
rejected proposals in enabled runs, and curriculum transitions occurred in
eligible windows. PID and variance shaping recorded no updates and VM
radius tuning recorded no completed windows. The controller-off comparison
therefore leaves controller effects unobserved at this horizon. The best
fitness improved in one baseline pair and tied in eleven for both budgets.
These short runs leave the historical adaptive discovery claim unverified.

## Independent mutation experiments

The [frozen mutation protocol](MUTATION_PROTOCOL.md) selects one winning
edit per independent search and compares it with a random eligible event.
See the [results, data dictionary and reproduction commands](MUTATION_RESULTS.md)
for the 72-search study, including unchanged controls and v2 rescoring.
Run [the evidence audit](mutation_audit.py) with `--report` to inspect all
winning edits offline, including which executions used their random seed.

## Cross-score confirmation

[Search 530047](CONFIRMATION_RESULTS.md) retests one exploratory edit on
1,024 reserved seeds, then screens 48 independent founder populations.
The [preregistration](CONFIRMATION_PROTOCOL.md) separates the two experiments.
