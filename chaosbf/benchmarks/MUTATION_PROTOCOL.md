# Independent mutation experiments · preregistration for #53

Freeze [the configuration](mutation_protocol.json) and this plan before
collecting outcomes. Use the Python v3 interpreter and zoom grid at
`a487b02fde8659f55236aac9535c664751f6da07`. The 539 → 662 edit selected
on seed 42 and its 10000–10063 trials are exploratory only. Exclude those
seeds from every arm and exclude proposals involving either of the two
listed demo inputs from selection.

## Sampling and budget

Index 72 independent searches by i = 0…71 in file order, 24 per founder
stratum. Use discovery seed 530000 + i and an exclusive block of 32 fresh
seeds, 531000 + 32i through 531031 + 32i. Never recycle unused blocks.
The minimal and branch-rich inputs follow #39. The replication-rich inputs
shorten its 100-opcode workload to 20 while preserving the repeated stars
and 90/10 mix. With independent 0.1 replacements, exactly one substitution
among 20 editable sites has probability 0.270, versus 0.000295 among 100.
Strata represent different workloads. Their comparison is descriptive.

Each search starts from four ordered founders, then evaluates 120 offspring
including unchanged proposals. Use four manual axes, eight initial bins,
depth four, occupancy threshold ten, improvement delta 0.1 and the standard
emitter curriculum. Each evaluation and replay starts at E=320, T=0.65 with
a blank tape, 360-tick cap, cost policy 2, PID, variance shaping, grammar-aware
mutation and Metropolis on. Record actual ticks and early stops. All starts
within a discovery search share its VM seed. The outer mutation and parent
selection streams follow the grid's existing seed partition.

The fixed budget buys breadth across searches. With 72 independent eligible
winners a proportion near 0.5 has approximate 95% half-width 0.116, or
0.141 with 48 winners. Each fresh mean uses 32 trials to reduce within-edge
sampling noise. This cannot resolve small effects or guarantee subgroup
precision. No optional stopping, outcome-based replacements or extra seeds.

## Selection and audit

1. Compare initial inputs, counting differing opcodes at equal length.
   An eligible event is a non-demo offspring with exactly one difference.
   Retain repeated proposals as events. Log each proposal, its parent,
   gain, eligibility, family, edit count and selection. Count eligible v1
   wins, ties and losses using exact comparison. Record unchanged,
   multi-edit and excluded cases separately.
2. Select the largest strictly positive child-minus-parent terminal fitness
   v1 gain among eligible events. Count all events sharing that maximum and
   break ties by lowest evaluation ID. No positive event means no winner.
   Report every search, including no eligible event and no winner.
3. For each winner, select one random other eligible event regardless of
   sign, excluding identical ordered genome pairs. Prefer events with the
   same parent evaluation ID. If none, draw from all remaining candidates
   and flag unmatched. Draw once in ascending child ID order using NumPy
   PCG64(540000 + i), integers(0, pool length). Report pool sizes and absent
   comparators. Keep winners without comparators in the primary analysis.
4. Separately select the first non-demo unchanged proposal in each search
   as a negative control, even without a winner. Keep all zero gains.
   Any difference within an unchanged pair, failed discovery reproduction,
   invalid archive or incomplete run invalidates the run. Never silently
   drop a search.

## Replay and estimands

Replay each selected edge on its discovery seed and the 32 fresh seeds.
Start both members independently with the same seed, shared across the
roles within a search. Subsequent random draws may diverge. Require exact
discovery v1 score and tick agreement. Save each terminal score, tick count,
halt reason, bytes emitted, output buffer length, byte diversity, entropy
and compression savings. Report fresh gain mean, sample SD, standard error
and sign counts per search and role. Separate discovery from fresh data.

The **primary statistic** is the share of searches with a winner whose
32-seed mean fitness v1 gain is strictly positive, conditional on a winner.
Ties count against survival. Report numerator, denominator, ties, negative
means and missingness. This estimates finite-panel survival for the
specified selection procedure. A positive panel mean alone does not
establish a positive population effect for that edit.

Secondary contrasts use a single observation per independent search.
Compute fresh minus discovery gain for each winner and comparator. Where
both exist, subtract comparator gain from winner gain within each trial
before averaging fresh contrasts. Also report the discovery contrast,
change in contrast and parent-matched-only sensitivity. Show results by
founder stratum and winning founder index within stratum, with counts.
Analyze unchanged controls separately. Repeat summaries for #38 fitness
v2 on exactly the same trajectories and selected events, without reselection.
V1 uses the VM's signed complexity EMA divided by its floored energy rate.
V2 substitutes entropy times output length throughout, without the v1
switch to zlib savings at 20 bytes. The primary analysis always uses v1.

For each reported aggregate mean or proportion, uniformly resample whole
independent search rows with replacement from its contributing searches,
after all within-search pairing. Reset PCG64(550000) for each endpoint,
20,000 draws of the original search count, linear 2.5th and 97.5th percentiles
of means. Report unavailable intervals below two searches. No pooled trial
inference or multiplicity adjustment. Sensitivity intervals are descriptive.
Publish rows, selection audit, intervals and plots regardless of direction.
No claims about arbitrary genomes, other budgets, other mutation policies
or the performance of searches driven by v2.
