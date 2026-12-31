# Active workload preregistration

This protocol freezes the seed split, inputs and runtime settings in
[active_protocol.json](active_protocol.json) before held-out runs. It extends
the neutral Phase 1.5 benchmark, which remains unchanged.

The short exploratory branch-rich cohort uses the four Observatory founders,
seeds 0, 1, 2, 3 and 42, energy 200, temperature 0.5, 60 ticks, the gated VM,
300 offspring and both fixed depth 0 and adaptive depth 4. Repeat with the PID
and variance controllers disabled. The held-out cohort uses seeds 200–207
for the minimal, branch-rich and mutation-rich founder families. For each
family, compare both depths with controller on and off under both 300
offspring and 18,000 actual VM-tick budgets.

The long mutation-rich cohort uses energy 10,000 and a 2,000-tick horizon, with
30 offspring or 60,000 actual VM ticks. Its repeated replication instructions drive gated VM proposal bursts. Structural braces are conserved by search mutation, so
minimal founders provide an inactive branch and PID control. These families
differ in length and initial occupancy; comparisons are paired by seed within
a family and budget, not across families. The default emitter curriculum is
enabled, and the same score v1, four manual axes and cost policy 2 apply.

The common coarse grid uses four bins on each axis over [−3, 3]. Record unique
genomes, unchanged outer mutations, branch trials, PID updates, VM proposal
attempts and accepts, proposal edit-size histograms, radius tuning windows and
actual radius changes, axis-specific occupied bins, complete coarse cells,
adaptive leaves, splits, logical capacity, evaluations, and actual ticks.
Unchanged offspring still consume evaluations and ticks.

Report adaptive-minus-fixed paired effects and percentile 95% bootstrap
intervals with complete seed pairs as sampling units. Draw 10,000 paired
resamples with PCG64 seed 39001. Report null and adverse effects, along with
positive effects. Activation is an observation, not a benefit claim. Label
inactive interventions unobserved. No seeds or runs may be excluded after
inspection. Report an error for any incomplete arm.
