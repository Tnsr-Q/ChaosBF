# Does the 530047 edit still win when the score changes?

**Yes for the two prespecified fitness scores.** On 1,024 untouched seeds,
the child beat its parent 754 times under v1 and 712 times under v2. Both
members advanced their RNG on every trial. The child won on both measures
on the same seed 618 times (60.4%). Its advantage depended on the objective.
It lost more often than it won on byte diversity and showed little ability
to count.

## One edit, 1,024 paired starts

Search 530047 was selected after the #53 exploratory analysis. Only the new
seeds 690000–691023 contribute to this test. The child replaces instruction
2, changing a probabilistic mutation (`?`) to an output instruction (`.`).

| Input | Initial program |
| --- | --- |
| Parent #10 | `{?}{.}{?},=v=.>:;..` |
| Child #95 | `{.}{.}{?},=v=.>:;..` |
| Same-parent comparator #103 | `{?}{.}{?}%=v=.>:;..` |

| Definition | Child wins | Ties | Losses | Mean gain [95% paired interval] |
| --- | ---: | ---: | ---: | ---: |
| Fitness v1 | 754 | 0 | 270 | +0.607 [0.528, 0.686] |
| Fitness v2 | 712 | 0 | 312 | +0.522 [0.427, 0.617] |
| Distinct bytes per 100 ticks | 367 | 46 | 611 | −0.039 [−0.067, −0.011] |
| New LZ78 phrases per 100 ticks | 884 | 1 | 139 | +1.507 [1.416, 1.596] |
| Counter accuracy, percentage points | 312 | 449 | 263 | +0.150 [0.009, 0.293] |

The [preregistered test](CONFIRMATION_PROTOCOL.md) required **both** marginal
win probabilities to exceed 50%. The two exact one-sided binomial p-values
were 8.50 × 10⁻⁵⁴ and 6.79 × 10⁻³⁷. The larger p-value cleared the 0.05
threshold. The comparator won 268 and 294 trials, respectively. Mean scores
for #95 exceeded #103 by 1.272 under v1 and 0.955 under v2.

The secondary definitions use the entire emitted sequence, including bytes
cleared during execution. The parent matched 1.53% of the target positions on
average, the child 1.68%. The child never matched more than one of the 32
positions on any trial. Neither program learned a reliable counter. Better
output statistics alone provide little evidence of general computational
skill.

## Separate search experiment

All 48 new populations yielded one eligible v1 winner, a random comparator
and an unchanged control. A pass required strictly more than 32 wins out of
64 fresh starts on each original score. We screened new edits without
requiring the specific instruction change found in 530047.

| Population outcome | Count |
| --- | ---: |
| Winner alone passed | 8 |
| Comparator alone passed | 2 |
| Both passed | 2 |
| Neither passed | 36 |

Winners passed in 10/48 populations (20.8%, descriptive 95% bootstrap
interval 10.4–33.3%). Comparators passed in 4/48 (8.3%). The paired
difference was +12.5 percentage points [0, 25.0]. Sixteen comparators had
the same parent and 32 were unmatched. In the same-parent subset the
difference was +31.25 points [0, 56.25]. Both intervals include zero.
Every unchanged control reproduced its parent.

| Gain averaged over searches | Winner vs parent | Winner gain minus comparator gain |
| --- | ---: | ---: |
| Fitness v1 | +0.187 [0.041, 0.362] | +0.176 [0.036, 0.343] |
| Fitness v2 | −0.025 [−0.209, 0.183] | +0.029 [−0.188, 0.265] |

These are descriptive 95% intervals from 20,000 whole-population bootstrap
resamples. The 192 founders were unique but shared branch-rich templates.
The findings apply to these budgets and selection rules. They cannot
establish a universal improvement, transfer of the exact edit across
genomic backgrounds, or the effects of directly optimizing v2.

## Reproduction and evidence

[Protocol and frozen inputs](https://github.com/Tnsr-Q/ChaosBF/commit/4bedc5970d80910adc231d716faff632c88824fe)
preceded the [tested runner](https://github.com/Tnsr-Q/ChaosBF/commit/5f6a82d312c18e0b64d72c393070a86e3f21b244).
Use Python 3.12 from the repository root and an empty output directory.

```sh
python3 -m pip install -r requirements.txt numpy==2.3.5
python3 -m unittest discover -s chaosbf/tests -p test_cross_score.py
python3 chaosbf/benchmarks/cross_score.py --output results/confirmation
```

The [workflow](../../.github/workflows/cross-score.yml) publishes
`cross-score-confirmation`. The manifest identifies the runtime, revision
and file digests. `candidate.jsonl` has one row per seed for the fixed
triple. `populations.jsonl` has one row per search, with matching status,
selected inputs and fresh trial statistics. Join by discovery seed
(`seed` in populations, `search` in the other two tables) to
`proposals.jsonl` and `population_trials.jsonl`. Trial rows identify
the discovery replay separately. The two byte streams are hexadecimal.
`summary.json` preserves the full-precision estimates. Positive, tied
and negative differences are labeled wins, ties and losses. For a binary
pass indicator these count passes, nonpasses and zero negative values.
