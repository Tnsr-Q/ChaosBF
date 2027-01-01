# Counterfactual mutation replay

An Observatory edge identifies two initial genomes. The child evaluation ID selects
the edge. Its parent comes from the validated recording. Replay regenerates the
original search and checks the complete archive and observations, including parent
selection and admission. The SHA-256 identity covers the canonical recording
including its provenance.

## Reproduce the reference comparison

```sh
python3 chaosbf/src/lineage_observatory.py record --output /tmp/reference.json
python3 chaosbf/src/counterfactual.py run /tmp/reference.json --child 662 --output /tmp/pairs.json
python3 chaosbf/src/counterfactual.py verify /tmp/pairs.json
python3 -m unittest discover -s chaosbf/tests -p test_counterfactual.py
```

The default recording uses discovery seed 42. The initial child genome changes
instruction 14 from `+` to `?` in parent 539. Positions start at one. Each VM
begins with energy 320, temperature 0.65, a blank tape, a 360-tick cap, controller
and Metropolis gate enabled, cost policy 2 and fitness v1. Parent and child begin
each trial with the same seed. They may consume draws differently as execution
diverges. Each replay starts from the initial inputs.

The discovery scores were 0.819763 and 6.172493. Those executions used 515 ticks.
Across fresh seeds 10000 through 10063, the child won 30 times, tied 3 times and
lost 31 times over 31,821 ticks. The median paired difference was zero and the
mean was +0.015428. The 95% percentile interval for the mean was
[−0.287369, +0.315725]. The calculation resamples 64 whole child-minus-parent
differences with replacement 20,000 times using a dedicated NumPy generator
seeded with 1781. The interval includes zero. The estimate concerns this one
selected edge across seeds. A claim about mutation success across independent
searches requires the separate experiment in #53.

## Offline data

The Lineage Observatory workflow publishes the self-contained
`counterfactual.json` and a compact `summary.json`. The version 1 result embeds
the source recording, its digest, the initial genomes, the one-based edit script,
the protocol, a separate discovery pair, all fresh pairs and the fresh summary.
The verifier reruns the experiment and compares these fields, including every
sample, before reporting the result.

Each pair contains its seed, actual combined VM ticks, signed delta and two
members. A member's path starts at tick zero and ends at its own halt. The final
row carries the terminal measurements and current output. Rebuild the tape by
applying each row's changes to the initial zero-fill recipe. When one VM halts
early, its last observation is its endpoint.

Pass another offspring ID with `--child`, set `--stride 1` for every completed
tick, or select a new range with `--first-seed` and `--pairs`. A range containing
the discovery seed is rejected. The regression tests include unchanged and
multiple-edit edges, a falsified discovery genome, altered energy during a fresh
trial, and an inconsistent win count.

## Portable evidence

Fresh seed IDs must fit the JavaScript safe integer range from 0 through
2**53 - 1, including the final seed. The recording must contain provenance
and its lineage source digest must match the installed lineage implementation.
For older recordings, use the recorded source checkout. Python, NumPy and
zlib versions may differ if replay agrees. A null Git revision is allowed
for source exports. The digest covers the files listed in the lineage
recorder. It does not authenticate a Git revision or the author.
