# Active workload results

The active benchmark completed 276 runs across 138 matched seed pairs. The
[protocol](ACTIVE_PROTOCOL.md) was committed before the held-out runs.
Reproduce it with:

```sh
python -m pip install -r requirements.txt numpy==2.3.5
python3 -m unittest discover -s chaosbf/tests -p test_active_workloads.py
python3 chaosbf/benchmarks/active_workloads.py --output results/active-workloads
```

The exploratory branch-rich, controller-on cohort reproduced the ten-run
audit, with 15,583 branch trials and 2,862 PID updates. The corresponding
controller-off runs recorded 15,964 branch trials and zero PID updates.

In the held-out short branch-rich workload, the controller-on runs recorded
38,375 branch trials and 8,755 PID updates across both depths and budgets.
The minimal founders produced zero branch trials and zero PID updates, so the
controller intervention was unobserved there. The long mutation-rich
workloads completed 3,396 gated radius windows with 3,393 actual radius
changes for each controller setting. The positive test also checks multi-site
proposals and the ungated control. These observations establish activation
within the specified workload.

The eight held-out controller-on branch-rich seed pairs showed a mean
adaptive-minus-fixed coarse occupancy of +0.25 bins at the offspring budget
(95% paired bootstrap interval −2.125 to +2.5) and +0.5 at the tick budget
(interval −1.75 to +2.625). These intervals include adverse and null outcomes.
Across the minimal workload the mean was −0.75 bins for both budgets
(interval −1.625 to 0). The long mutation-rich workload had a mean delta of
+0.375 bins at the offspring budget and +0.5 bins at the tick budget. Neither
interval excludes zero. These seed-paired results do not establish a general
benefit from subdivision.

Initial occupancy and genome lengths differ by family. The minimal founders
occupied two initial coarse bins, the branch-rich founders occupied two to
four, and mutation-rich founders occupied one to four depending on seed and
horizon. These settings are compared within family. The full raw rows
include individual founder lengths, occupancy on each axis, unchanged outer
edits, total ticks, VM decisions, edit sizes, windows, changes, and splits.
The JSON archive for every run preserves evaluation lineage and per-VM
observations. The Actions artifact contains the raw rows, paired deltas,
intervals, frozen configuration and a SHA-256 file manifest.
