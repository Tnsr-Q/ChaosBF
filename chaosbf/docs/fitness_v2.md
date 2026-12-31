# Candidate fitness scorer

Fitness v1 remains the default. Its output complexity estimate changes from
Shannon entropy times length to zlib savings at 20 bytes. At equal energy
expenditure this can reverse program ranking. On Python 3.12 with zlib 1.3.2,
using seed 42, initial energy 400, temperature 0.5 and default controllers:

| Tick | Net energy spent by each | `+:. ` v1 | `><.` v1 | `+:. ` v2 | `><.` v2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50 | 50 | 9.318 | 0.000 | 9.318 | 0.000 |
| 60 | 60 | −5.345 | 1.800 | 11.942 | 0.000 |
| 300 | 300 | −0.025 | 3.399 | 26.641 | 0.000 |

The candidate v2 is opt-in through the analysis-only `ObservedVM`. Its
complexity is the empirical Shannon entropy of the current byte buffer in
bits per byte multiplied by buffer length. It uses the same sample times as
v1, every 10 completed ticks and immediately before `%` clears output.
Both samples occur when the events coincide. Apply EMA alpha 0.2 to
consecutive complexity differences. Divide by the v1 denominator,
`max(1, absolute 100-tick window energy change / 100)`, including in a
partial window. An empty output has zero complexity. Score units are
EMA-smoothed empirical entropy-bit change per energy-rate unit. A clear may
produce a negative increment at the following sample. The per-evaluation
score can be negative.

The expected synthetic ordering was specified by the candidate definition:
empty and constant outputs tie at zero, alternating bytes yield about one bit
per byte, and distinct bytes yield log₂(length) bits per byte. Longer samples
of the same kind have no 20-byte switching discontinuity. Empirical entropy
does not detect ordering, compressibility or algorithmic complexity. A
periodic alternating sequence and any other sequence with equal byte
frequencies tie. Independent random draws may contain collisions and rank
below a counter with all distinct bytes. Neither behavior establishes an
objective complexity ordering.

The original `!` VM promotion rule continues to use v1 `K` independently of
either analysis score. Learning and mutation also use the existing VM
semantics. Candidate v2 changes neither runtime control nor old archives.
The identifiers `FITNESS_V2 = 2` and `FEATURE_V2 = 2` identify this candidate.
Any future archive using the changed score or its derived information axis
must carry both versions and an explicitly defined new archive contract.

The [raw comparison](../benchmarks/fitness_v2_results.json) contains current
output length, distinct bytes, entropy, compression savings, net energy change,
v1/v2 scores and ranks, along with synthetic controls and zlib version. It
re-evaluates the 14 genomes in the checked-in legacy fixed-grid champion file,
using identical seed-42 trajectories and retaining that file's cell keys as
a frozen external grid. These are new measurements, and the historical
archive did not include sufficient metadata to recreate its original runs.
Rank ties are broken by cell key. No model is loaded, and no archive is
rewritten. Examples of changes are below.

| Frozen cell | v1 rank | v2 rank | v1 | v2 |
| --- | ---: | ---: | ---: | ---: |
| 8,8,0,15,0,0 | 2 | 9 | 2.714 | 0.000 |
| 8,8,15,0,0,15 | 4 | 2 | 0.606 | 2.438 |
| 8,8,0,15,0,15 | 14 | 4 | −2.822 | 0.686 |

The sample has one stored champion per legacy cell. The ranks compare
re-evaluated programs across those frozen cells; they do not establish what a
v2 search would have discovered or who would win within an unseen cell.

Recommendation: retain v1 for existing runs and revise the candidate before
adoption. V2 removes the numerical boundary but rewards byte diversity
without assessing temporal order or compression. The small legacy sample
does not validate it as a general evolutionary target.

Reproduce the table and raw report:

```sh
python3 -m unittest discover -s chaosbf/tests -p test_fitness_v2.py
python3 chaosbf/benchmarks/fitness_v2.py --output results/fitness_v2.json
```
