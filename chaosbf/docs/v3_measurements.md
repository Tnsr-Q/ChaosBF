# Python v3 measurements and seeded runs

From the repository root, install the dependencies in `requirements.txt` and run
the regression tests and a single seeded experiment.

```sh
python3 chaosbf/tests/test_passive_vm.py -v
python3 chaosbf/src/chaosbf_v3.py '+.' --energy 500 --steps 100 --seed 42 --json
```

The CLI normally prints a summary. Use `--json` for a single stats object or
`--quiet` for no stdout. Both suppress the text printed by `#` and `%`. The
`%` instruction still updates the derivatives and clears the output buffer.
In Python, `ChaosBFv3(...).run()` is silent by default and returns the current
output buffer. Use `quiet=False` for printed output or `verbose=True` for
additional controller diagnostics.

## Timing

The PID terms start at zero, including when the controller is disabled.
`get_stats()`, `compute_descriptors()`, `snapshot()` and `sense_entropy()`
can be called at tick zero and between steps without changing the next step.
For AURORA, recording a latent sample requires `track_coverage=True`.

The VM measures the absolute net change in simulated energy since the start
of each 100-tick window. On tick 100 the example above has used 150 units.
The fitness proxy `info_per_energy` divides `dK_dt_ema` by
`max(1, window_usage / 100)`, giving about `-0.647384` on every read at
that tick. Tick 101 uses the net change since tick 100. Partial windows use
the same divisor of 100. The score can be negative when the output complexity
estimate decreases.

## Reproducibility

Pass a seed explicitly, including `0`. The VM uses its own Python generator.
AURORA keeps its own NumPy state for weights and batch order. Both MAP-Elites
searches use separate generators for selection and mutation.
[`rng_streams.py`](../src/rng_streams.py) assigns stable NumPy child streams
for search, routing, tuning and diagnostic loss sampling. Only the
reconstruction loss updates model weights. Run IDs use independent randomness
and timestamps, so filenames can vary across repeats.

Use the same revision, program, configuration and Python/NumPy environment
when replaying. Historical traces can differ because entropy sensing no
longer adds Gaussian noise or consumes a VM draw. The zoom grid reserves its
two unused latent slots as zeros. They carry no learned information.
[Grid refinement and learned axes](https://github.com/Tnsr-Q/ChaosBF/issues/18)
and [fixed-grid imports](https://github.com/Tnsr-Q/ChaosBF/issues/22) have
separate verification requirements.
