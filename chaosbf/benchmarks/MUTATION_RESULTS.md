# How often did winning edits hold up?

**45 of 72 selected edits (62.5%)** had a positive mean fitness v1 gain over
32 fresh seeds. The preregistered 95% search bootstrap interval was **51.4%
to 73.6%**. The other 27 means were negative. None were zero. Each search
contributed one winner, including searches without a parent-matched comparator.

The result depends strongly on founder inputs. All 24 minimal winners retained
a positive mean gain. Only 7 of 24 replication-rich winners did, and that
group's mean gain went below zero.

| Founder stratum | Positive fresh means, v1 | Discovery gain | Fresh gain [95% interval] | Positive fresh means, v2 |
| --- | ---: | ---: | ---: | ---: |
| Minimal | 24/24 | 5.937 | 5.563 [4.616, 6.536] | 0/24 |
| Branch-rich | 14/24 | 3.976 | 0.262 [−0.013, 0.571] | 7/24 |
| Replication-rich | 7/24 | 1.342 | −0.049 [−0.084, −0.015] | 9/24 |
| All | 45/72 | 3.752 | 1.925 [1.269, 2.617] | 16/72 |

Gains in the two middle columns are child minus parent under v1. The last
column applies the candidate entropy score to the same trajectories with the
same v1-selected edits. Only nine winners had a positive fresh mean under
both scores. V2 yielded 16 positive, one zero and 55 negative means.
V1 switches to compression savings at 20 bytes. V2 continues using byte
entropy times length. Their scales differ. This sensitivity analysis cannot
tell us which edits a search optimizing v2 would select.

## Paired comparisons

Mean winner gain declined by 1.827 from discovery to fresh seeds (fresh
minus discovery interval [−2.343, −1.360]). The corresponding mean change
for random eligible comparators was −0.330 [−0.667, −0.024].

| Mean winner gain minus comparator gain | Discovery | Fresh [95% interval] |
| --- | ---: | ---: |
| Fitness v1, all 72 searches | 3.076 | 1.580 [1.020, 2.175] |
| Fitness v1, 45 parent matches | 3.158 | 2.149 [1.350, 2.983] |
| Fitness v2, all 72 searches | −3.207 | −3.404 [−6.258, −0.987] |
| Fitness v2, 45 parent matches | −3.585 | −2.940 [−6.196, −0.332] |

The v1 fresh advantage over random edits was concentrated in the minimal
group (+4.513). It was smaller for branch-rich inputs (+0.306) and reversed
for replication-rich inputs (−0.080). The interval for the latter was
[−0.119, −0.038]. Unchanged controls returned exactly zero under both
scorers in every search and trial.

## Selection audit and scope

The [protocol](MUTATION_PROTOCOL.md) was published in
[682c1cd](https://github.com/Tnsr-Q/ChaosBF/commit/682c1cd20d4443560cbc9819819f218c0a6344e3)
before the first experimental run. The exploratory 539 → 662 example,
discovery seed 42 and trial seeds 10000–10063 were excluded from confirmation.

- Of 8,640 proposals, 2,534 had one edit, 2,883 were unchanged and 3,223 had
  multiple edits. No proposed edge involved an excluded demo input.
- Eligible events had 1,002 gains, 658 ties and 874 losses at discovery.
  Four searches had tied highest gains. The earliest evaluation won each tie.
  All 72 searches had eligible events, winners, comparators and unchanged
  controls. There were 66 distinct winning ordered genome pairs.
- 45 searches supplied another eligible event with the same parent.
  The other 27 used a random eligible comparator from the search. Differences
  with unmatched comparators can reflect differences between parents.
- Search cost was 1,944,192 actual VM ticks. Replaying 216 discovery and
  6,912 fresh pairs cost another 3,001,183 ticks. Of the 14,256 replayed VMs,
  13,685 exhausted their energy and 571 reached the tick cap.

The 72 independent searches are the sampling units. Repeated trials measure
variation within each edit. Fixed founder inputs, a fixed search budget and a
finite seed panel constrain the interpretation. Even a 24/24 result has limited
resolution. The percentile bootstrap has no variation in an all-positive
stratum. All subgroup and sensitivity intervals are descriptive and unadjusted.
The figures cannot establish a universal success rate for arbitrary genomes.

## Did either program use its seed?

**Exploratory analysis after the registered run.** The original 45/72
estimate includes 23 searches in which neither VM advanced its random
number generator (RNG) in any fresh trial. All 23 had positive v1 means.
For the remaining searches, 22 of 49 had positive v1 means. A fresh seed
cannot perturb an execution that never consults it.

| Winner and parent on fresh seeds | Searches | Positive v1 | Positive v2 | Positive on both |
| --- | ---: | ---: | ---: | ---: |
| Neither RNG state changed | 23 | 23 | 0 | 0 |
| At least one RNG state changed | 49 | 22 | 16 | 9 |

The split compares each VM's RNG state before and after execution, without
drawing extra numbers. State changes do not guarantee output changes.
22 of the 23 unchanged cases came from the minimal stratum. Founder and
edit composition differ, so these groups cannot isolate a causal effect
of randomness. The registered denominator and estimates remain unchanged.

Among the 49 searches with RNG activity, the mean v1 winner gain was
+0.085 (descriptive 95% search bootstrap interval [−0.040, +0.228]).
The paired winner-minus-comparator mean was +0.083 [−0.050, +0.222].
Across all searches, 42 winner means changed sign between v1 and v2,
one became zero and nine were positive under both. Only search 530047
won a strict majority of fresh trials under both scores (23/32 and 21/32).
This last criterion is post hoc. Use new, reserved data for confirmation.

### A counter loses to 320 zeros

Open search 530008, fresh seed 531256. The parent `+.` counts up from
byte 1 through 106. The child `..` emits 320 zero bytes. On all 32 fresh
seeds the child's v1 gain is +9.994 and its v2 gain is −38.415. The
child's final buffer saves 307 bytes under compression and has zero
empirical byte entropy. The scores also depend on when the buffer changes.
In 21 of the 24 minimal searches the winning child's final buffer had a
single distinct byte on every fresh seed. A high v1 score is compatible
with very repetitive output.

## Reproduce and inspect

The [tested runner](https://github.com/Tnsr-Q/ChaosBF/commit/e9c8911c5e0ff760e99a481014cac90321487e2f)
used Python 3.12.14, NumPy 2.3.5, Matplotlib 3.10.8 and zlib 1.3.2.
Run from the repository root into a new directory.

```sh
python3 -m pip install -r requirements.txt numpy==2.3.5 matplotlib==3.10.8
python3 -m unittest discover -s chaosbf/tests -p test_independent_mutations.py
python3 chaosbf/benchmarks/independent_mutations.py --output results/mutations
python3 chaosbf/benchmarks/mutation_audit.py results/mutations --report results/inspection
```

The [workflow](../../.github/workflows/independent-mutations.yml) publishes
the same bundle as the `independent-mutations` artifact. Regenerate both
figures from the extracted rows and summary with
`python3 chaosbf/benchmarks/mutation_plots.py results/mutations`. These
renders go into `rerendered/` so a different Matplotlib build cannot
overwrite the figures covered by the original manifest.

Run the audit on the extracted bundle without regenerating it first.
It checks file digests and both frozen protocol files, regenerates the
searches, reconstructs comparator draws, reruns all selected programs,
recomputes both scores from output samples, and compares the saved rows
and aggregate statistics. It shares the grid, VM and aggregate estimator
with the runner. It cannot authenticate an author's identity or the Git
revision from a self-reported manifest. Keep the CI run link for provenance.

The optional `--report` path must be new. Open `index.html` offline to
inspect every winner, its seed outcomes and the replayed final buffers.
`searches.png` shows every fresh trial in search order. `diagnostics.json`
keeps the exploratory analyses separate. CI publishes these three files
in the `mutation-explorer` artifact. The RNG states and bytes come from
the checked rerun. The registered tables are read-only.

| File | Contents |
| --- | --- |
| `searches.jsonl` | One row per discovery seed, including seed allocation, budgets, counts, matching status, selected sources and gains, within-search SD, SE and signs by score and role |
| `selection.jsonl` | All proposals, one-based change locations, original genomes, parent and child evaluation IDs, founder indices, gains, eligibility and selected roles |
| `pairs.jsonl` | Each discovery and fresh trial by search and role, both endpoints, halts, ticks, current and emitted output diagnostics, terminal scores and gains |
| `summary.json` | Primary estimate and search bootstrap intervals. Groups include stratum and zero-based winning founder index. Null intervals indicate fewer than two contributors |
| `gains.png`, `contrasts.png` | Discovery versus fresh gains and search-level estimates. Identical points can overlap |
| `manifest.json` | Tested revision, protocol commit, environment, command and file digests |

Join `searches.seed` to `selection.search` and `pairs.search`. Match
`selection.selected` with `pairs.role` for a selected edge. The pair's own
`seed` is the VM seed. In each score panel, `mean` is the fresh mean,
`change` subtracts discovery, and `contrast` subtracts the comparator.
The `positive_share` estimate averages a binary indicator. Use the adjacent
`mean` sign counts to distinguish zero gains from losses.
