# Cross-score confirmation of search 530047

Freeze this plan and [the input file](confirmation_protocol.json) before
running either arm. Base revision 5d96087. The #53 audit singled out one
of 72 discovery winners after observing its scores. **None of those trials
count toward confirmation.** This experiment asks two separate questions.

## A · Can this exact one-instruction edit beat its parent on both scores?

Use the recorded parent #10, child #95 and same-parent random comparator
#103 of search 530047, with their **initial** genomes as listed. The
candidate replaces instruction 2 (`?` → `.`). Run each once per seed on
1,024 new paired seeds 690000–691023. At a success probability of 0.5 the
normal approximation gives a 95% half-width of about 3.1 percentage points.
This arm estimates repeatability across seeds for **one** selected edit.

For each of fitness v1 and v2 count strict child wins over the parent.
Ties are nonwins. The sole confirmatory claim requires the win probability
to exceed one half on **each** definition. For each score use the exact
upper binomial tail at p=0.5. Reject the union null only if the larger of
the two one-sided p-values is at most 0.05. This intersection test does
not assume independence between scores. It treats independent seeded
starts as draws from the specified VM seed process. Report same-seed
joint wins separately. Two marginal majorities do not imply that most
individual seeds win on both. The comparator is descriptive.

## B · How often do independent searches find such edits?

Use 48 independent populations of four distinct branch-rich founders.
These are new backgrounds, not reruns of arm A. The frozen list was made
from the four #39 branch-rich templates in order. For population i=0…47,
use Python random.Random(698000+i). For each template, sample two positions
without replacement among non-bracket, non-brace instructions, replace
each uniformly with a different character from `<>+-.,:;?*=~`, then append
six uniform characters from that alphabet. All 192 inputs are distinct
and longer than the #53 inputs. They share structural motifs. No selection
of founders by performance is allowed.

Run the #53 search with discovery seed 692000+i, four founders and 120
offspring, under the settings below. Use its exact one-edit eligibility,
strictly positive maximum v1 gain, earliest tie break and exclusion of
duplicate ordered winner pairs from the comparator pool. Prefer a random
other event from the same parent, otherwise sample from the remaining
eligible events. Use PCG64(697000+i) as in #53. Replay winner and comparator
when available, and the first unchanged proposal as a control. Each
population gets a private block of 64 fresh seeds starting at 693000+64i.
Verify discovery endpoints and keep these separate from fresh trials.

A panel passes if its child wins **more than 32 times under each** of
v1 and v2 on the 64 fresh seeds. This is a descriptive selection frequency,
not a separate binomial test per search. Report successes out of all 48
attempts (no winner counts as a failure), conditional counts for winners,
and paired winner-minus-comparator differences in pass indicators where
both exist, including a separate matched-parent analysis. Count all missing
and unmatched cases. Estimate mean gains and contrasts within each search
before averaging across searches. At 48 independent populations the worst
approximate 95% half-width of a frequency is 14.2 percentage points. This
is a screening study. It neither counts 64 rediscoveries per winner nor
tests transfer of the specific #95 substitution to every background.

## Common measurements and controls

Use #53 Python v3, cost policy 2, E=320, T=0.65, 360 tick cap, default PID,
variance shaping, grammar-aware mutation and Metropolis enabled. Use eight
initial bins, depth four, occupancy threshold ten, improvement delta 0.1
and the standard curriculum. Each execution starts on a blank tape with
the same initial seed within a trial. Log actual ticks, halt, RNG state
change, all emitted bytes and final buffer, including empty outputs. Keep
every seed regardless of RNG activity. Scores share one VM trajectory.

Apply v1 and v2 unchanged from #53. Independently probe three other
definitions using **all** emitted bytes in order, retaining bytes across
buffer clears. Higher is better. These secondary scores have no role in
selection, stopping or the primary test.

- Diversity rate is 100 times the number of distinct emitted bytes per
  executed tick.
- LZ78 rate is 100 times the count of newly inserted phrases per executed
  tick. Starting with only the empty prefix, extend until the phrase is
  new, insert it and restart. A final already-known suffix adds nothing.
  Both rates are zero for empty output or zero ticks.
- Counter accuracy is the fraction of the first 32 positions equal to the
  target bytes 1, 2, …, 32. Missing positions score zero and excess output
  is ignored. This simple task is motivated by the 530008 counter example.
  It is only one functional probe. Diversity and parsing rates are proxies
  and cannot by themselves establish improved computation.

For each metric report win/tie/loss counts, mean child-minus-parent gain,
and the difference in gains against the comparator. Use 20,000 percentile
bootstrap draws with replacement for descriptive 95% mean intervals.
Reset NumPy PCG64(699000) for each analysis, resampling whole seed trials
in A and whole independent populations in B. Use linear percentiles and
omit intervals with fewer than two contributors. No multiplicity adjustment
on secondary results. Preserve null or adverse results and distinguish
ties. Fail on incomplete data, discovery mismatch or diverging unchanged
controls. No outcome-dependent changes or additional seeds. Do not pool
arms or use either arm to tune the other.
