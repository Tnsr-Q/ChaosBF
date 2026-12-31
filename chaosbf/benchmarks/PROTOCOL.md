# Adaptive search benchmark protocol

The [frozen configuration](adaptive_search_protocol.json) defines two comparisons
on the same four-dimensional Python zoom-grid runner. Depth zero gives a fixed
grid. Depth four enables refinement. Both use the same ordered founders,
evaluation settings, and seed-specific selection, mutation and VM RNG streams.
Refinement may change the subsequent trajectory by changing available parents.

## Descriptors and budgets

Use feature version 1 and fitness version 1 with VM cost policy 2. The four
coordinates are the signed branch target error divided by 0.3 (−2.5 without a
branch reading), twice information per energy minus one, twice the entropy
slope, and ten times branch volatility. Fitness is the signed complexity EMA
over the floored absolute window energy-change rate. There is no learned model
or fitted transform. Clip for indexing into four equal-width original bins per
axis over [−3, 3]. Count an original bin once if any evaluation reaches it,
regardless of its depth, replacements, or internal subdivisions.

The exploratory cohort runs the protocol specified in issue #25: seeds 0, 1,
2, 3 and 42, four founders, and 300 offspring per arm. Use the repository's
short zoom-grid regression configuration for settings absent from the issue,
including its founder inputs, 60 ticks per evaluation, split threshold 2, and
improvement delta 0.01. Use the zoom runner's ungated VM default for this
cohort. The earlier exploratory means are context, since the original
configuration and raw per-run data are unavailable.

The held-out cohort crosses both depths with each policy and both budget modes.

- **Offspring count.** Run all four founders and exactly 300 offspring. Charge
  actual completed VM ticks, including founder evaluations.
- **Total VM ticks.** Charge the same 18,000 completed ticks per arm, including
  founders. Cap each evaluation at the lesser of 60 ticks and the remaining
  budget. Retain any terminal short evaluation with its measured fitness and
  descriptors. Early VM halts leave ticks available for later offspring. Stop
  at the exact cap without selecting another parent. An unexpectedly stalled
  evaluation fails the benchmark rather than making a budget match ambiguous.

The held-out baseline uses PID, variance shaping, the VM's Metropolis gate,
and the adaptive emitter curriculum. Controller-off disables both temperature
controllers. Gate-off also removes acceptance-driven VM radius tuning, which
requires gating. The frozen-emitter arm keeps the early 40/40/20 mix. The
random-only arm selects uniformly from occupied leaf champions. The
search-level mutation kernel still attempts a replacement on each eligible
position with probability 0.1, independent of the VM gate. Eligible VM
proposals use the VM's quantized radius rule with the minimum of one edit.
Collect both edit-size distributions including unchanged outer children and
record actual radius updates, radius changes, controller updates, and
curriculum transitions.

## Analysis and exclusions

Use all declared seeds with no post hoc exclusions. Missing or incomplete arms
fail the run. Keep zero proposal denominators undefined. Report actual
completed ticks, truncations, bin and leaf occupancy, logical capacity,
subdivisions, unique input genomes, best fitness across evaluations, proposal
decisions, runtime, and adaptation activity. Split counts and final leaf
occupancy are layout measurements. The primary behavior-discovery endpoint is
occupied original bins. Fitness and proposal outcomes are descriptive
secondary endpoints, and runtime is machine-dependent.

For every cohort, budget and policy, form adaptive-minus-fixed differences
within seed. Report every paired difference, its mean, counts of positive,
zero and negative differences, and a percentile 95% paired bootstrap interval
for the mean. Draw complete seed pairs with replacement 10,000 times using
PCG64 with seed 25001. When fewer than two pairs exist, report the interval as
unobserved. Do not pool budgets or count individual offspring as independent
replicates. Only the held-out baseline pairs support a direct comparison of
refinement in this setup. The two budget endpoints and ablations are shown
with unadjusted descriptive intervals. Report null and adverse results even
when other endpoints improve. This experiment excludes learned descriptors,
browser and WASM execution, and general performance or release claims.
