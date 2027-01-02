# ChaosBF

ChaosBF is a Brainfuck-derived language for experimenting with self-modifying
programs on a byte tape. Instructions can spend or earn simulated energy, change
temperature, mutate code and save copies of the current program.

**Release status · 2026-12-30** — Phase 1 is under review. The
[Phase 1.5 tracker](https://github.com/Tnsr-Q/ChaosBF/issues/11) lists the
verification work required before Phase 2. The review starts from
[revision d831a94](https://github.com/Tnsr-Q/ChaosBF/commit/d831a94e4ce2ed8ecb0e3eabf003e527a3e8b1ef).

| Component | What you can check |
| --- | --- |
| [Python v3 interpreter](chaosbf/src/chaosbf_v3.py) | The quick start checks tape operations, a loop, output and a reset. The branch example below checks one hit and one miss. |
| [Rust/WASM](chaosbf_wasm/) | Experimental implementation with its own runtime semantics. The shipped browser demo still needs end-to-end verification. |
| Search and analysis | Prototype modules exist. The [roadmap](#roadmap) separates pending tests and planned features from the interpreter examples. |

## When 320 zero bytes beat a counter

**In 23 of the 45 winning edits that held up on fresh seeds, neither
program advanced its random number generator on any of the 32 trials.**
Changing the seed gave those executions the same test each time.

In search **530008**, the parent `+.` emitted the bytes 1 through 106. One
edit turned it into `..`, which emitted 320 zeros. Fitness v1 rewards
compression savings once the buffer reaches 20 bytes. The zeros saved 307
bytes under compression. Fitness v2 uses byte entropy throughout, so a
constant buffer scores zero. The winner flipped on every fresh trial.

| Program | Distinct bytes | Fitness v1 | Fitness v2 |
| --- | ---: | ---: | ---: |
| Parent `+.` | 106 | −0.083 | 38.415 |
| Child `..` | 1 | 9.911 | 0.000 |

The [preregistered experiment](chaosbf/benchmarks/MUTATION_PROTOCOL.md)
found a positive mean v1 gain in **45 of 72 independent searches** (62.5%,
95% bootstrap interval 51.4–73.6%). The RNG split is exploratory. Among the
49 searches with RNG activity, 22 winners held up (44.9%). Their mean v1
gain was +0.085 [−0.040, +0.228]. Founder groups differed substantially,
so this comparison cannot isolate the effect of randomness.

[Explore the results](chaosbf/benchmarks/MUTATION_RESULTS.md) or download
`mutation-explorer` from a successful [experiment workflow](https://github.com/Tnsr-Q/ChaosBF/actions/workflows/independent-mutations.yml).
Extract it, open `index.html` offline and switch scores on search 530008.

## Quick start

From the repository root, use Python 3 with `venv` (tested with Python 3.12).
These commands use a POSIX shell.

```sh
python3 -m venv venv
. venv/bin/activate
python -m pip install -r requirements.txt
python chaosbf/src/chaosbf_v3.py '++++++++[>++++++++<-]>+.,' --seed 42 --energy 500 --steps 109
```

Look for `Steps: 109` and `Final Output: A`. The loop adds eight to cell 1
eight times. The final `>+` makes 65, `.` emits the character and `,` clears
the cell. The CLI wraps at the end of the program, so the step budget stops it
after one pass. There are no branch trials here, so the hit rate is
unavailable (`null` in JSON).

## Python v3 operators

The interpreter recognizes **22 distinct operators**. The table describes
[`ChaosBFv3.step()`](chaosbf/src/chaosbf_v3.py). Other characters consume
steps without invoking an operator. Keep explanatory text outside the program.

| Operators | Effect |
| --- | --- |
| `>` `<` | Move the pointer right or left with wraparound. |
| `+` `-` | Increment or decrement the current byte modulo 256. |
| `[` `]` | Skip the body on zero or repeat while the current cell is nonzero. |
| `.` `,` | Append the current byte as a character to the output buffer, or reset the cell to zero. Comma never reads stdin. |
| `^` `v` | Raise or lower temperature within the configured bounds. |
| `:` `;` | Cache a local tape entropy estimate, or add the cached value to the entropy accumulator. |
| `?` | Propose edits with probability `min(0.95, 0.2 + 0.6T)`. Only nonstructural instructions are eligible. The optional acceptance gate can reject the entire proposal. |
| `*` `@` | Above the free energy threshold, `*` saves the current code in the genome bank and attempts edits to the active code. `@` crosses the active code with a bank entry if available. |
| `=` | Remove adjacent cancelling instruction pairs. This can earn an energy credit. |
| `!` `~` | Save a program that passes the elite score threshold, or reload a random saved elite and cool down if free energy is negative. |
| `{` `}` | `{` records one random trial and flips the low bit of the current cell on a hit. `}` incurs an energy cost without a jump. Braces do not form a critical loop. |
| `#` `%` | `#` reports state. `%` dumps and clears the output buffer. |

To check the alphabet, the quick-start result and both outcomes of a branch
trial, run this in the same environment.

```sh
PYTHONPATH=chaosbf/src python - <<'PY'
from chaosbf_v3 import ChaosBFv3, OPS

assert len(OPS) == len(set(OPS)) == 22
assert set(OPS) == set("><+-[].,^v:;?*@=!{}#%~")
vm = ChaosBFv3("++++++++[>++++++++<-]>+.,", seed=42, E=500)
for _ in range(109):
    vm.step()
assert vm.ip == len(vm.code) and vm.p == 1 and vm.M[:2] == [0, 0] and vm.O == "A"

for seed, hit in [(0, 0), (42, 1)]:
    vm = ChaosBFv3("{+}", seed=seed, T=1.0)
    for _ in range(3):
        vm.step()
    assert list(vm.branch_children) == [hit]
    assert vm.M[0] == 1 + hit and vm.ip == 3
print("22 operators, output A, comma reset, branch miss and hit checked")
PY
```

### Interpreting results

- **Energy** uses model units. The VM computes `F = E - T*S`. Under
  [cost policy 2](chaosbf/docs/v3_cost_policy.md), decrement costs 2 and
  restore costs 1 before any write charge. Use `--cost-policy 1` for legacy
  base rewards. Learning credits have their own 1,000-tick budget.
  These rules do not measure physical heat or erasure.
- **Branch hit rate** measures the fraction of hits among the last 200
  `{` trials by default. The hit probability is `min(0.9, 0.3 + 0.4T)`.
  The [PID controller](chaosbf/docs/pid_controller.md) targets 0.60 by
  default and skips updates without new trials.
  A Lyapunov estimate would require separate divergence measurements.
  The frequency alone cannot establish criticality.
- **Replications** count copies saved to the genome bank. Each copy is a
  code string without its own running VM. Count independently evaluated
  offspring separately when comparing search runs.
- **Mutation acceptance** counts decisions on eligible proposals, including
  edits during replication. With `--metropolis` the [gate](chaosbf/docs/mutation_policy.md)
  compares static instruction costs. The measured rate is undefined until
  the first decision.

### Checking Python v3 behavior

Run from the repository root with the Python requirements installed.

```sh
python3 chaosbf/tests/validation_suite.py --verbose --output results/phase1-python.json
python3 chaosbf/tests/negative_controls.py --output results/phase1-controls.json
```

The [Phase 1 validation guide](chaosbf/docs/phase1_validation.md) describes the
required checks, CLI exit codes, separate Rust and WASM job, and CI artifacts.

## Experimental browser demo

See the [Rust/WASM guide](chaosbf_wasm/README.md) for build and serving
instructions. The [worker](chaosbf_wasm/www/worker.js) loads the checked-in
`www/chaosbf_wasm.wasm` relative to the Rust project. The browser renders
the tape. A repeated frame can represent a halted VM, and the worker can
replace seed zero with the current time. Follow
[the browser issue](https://github.com/Tnsr-Q/ChaosBF/issues/21) for verification.
Native tests alone cannot verify a shipped binary or browser behavior.

## Known entry point problems

Paths in this section are relative to [chaosbf/](chaosbf/).

- `src/cli.py` and `src/experiments.py` import the archived v2 interpreter. `src/visualize.py` and `tests/test_chaosbf.py`
  target the older `chaosbf.py`. `examples/seed_programs.py` and
  `quickstart.sh` rely on a machine-specific source path.

## Lineage Observatory

Did the winning edit hold up on other seeds? Open the **Counterfactual
Observatory** in the Lineage Observatory workflow artifact (`observatory.html`).
Compare parent 539 and child 662, replay their VM paths on 64 fresh seeds,
or explore the full population, ancestry and final tape bytes. The
[Observatory guide](chaosbf/docs/lineage_observatory.md) explains how to
build and test the standalone offline demo.

## MAP-Elites archives

Both Python grids export versioned run history. See the [grid migration guide](chaosbf/docs/grid_contracts.md)
for fixed-grid commands, encoder validation, and saved archive inspection.

## Adaptive MAP-Elites

Run four built-in founders followed by 300 offspring, with up to 60 VM ticks each.

```sh
python chaosbf/src/zoom_grid_map_elites.py --iterations 300 --steps 60 --seed 42
```

The default grid indexes four VM measurements.

| Axis | Coordinate |
| --- | --- |
| Branch target error | (Branch hit rate − target) / 0.3, or −2.5 when no branch trials were observed |
| Information per energy | 2 × information per energy − 1 |
| Entropy slope | 2 × measured entropy slope |
| Volatility | 10 × measured volatility |

Use `--n-dims 6 --model path/to/model.npz` to append both AURORA coordinates.
The model needs the companion `_metadata.json` file produced by
`chaosbf/src/aurora.py`. It trains on reconstruction loss by default. For a
controlled comparison, [pair recorded observations](chaosbf/docs/temporal_pairs.md)
and [train with temporal InfoNCE](chaosbf/docs/temporal_training.md). The
search uses a frozen copy of the trained encoder. Each axis uses fixed bounds of
−3 to 3 for indexing. The JSON export retains the original coordinates.

Each occupied leaf keeps its history and a single champion. Equal scores
favor the earlier evaluation. The export separates occupied coarse bins,
occupied adaptive leaves, logical capacities, subdivisions, VM ticks and
evaluation counts. Goal-aware selection uses fixed latent bins in 6D and
fixed manual coarse bins in 4D. The curriculum uses first visits to those
regions in each 100-offspring window. A positive offspring budget requires
a founder or an existing champion.

## Adaptive search benchmark

The [preregistered benchmark](chaosbf/benchmarks/README.md) compares depth 0 and
depth 4 on common bins under matched offspring and VM-tick budgets. The
held-out baseline had equal mean coarse occupancy under both budgets. A
coverage gain from refinement remains unverified.

## Roadmap

### Phase 1 — under review

- [ ] Zoom-grid MAP-Elites — under review
- [ ] Emitter curriculum — under review
- [ ] Controller sanity guards — under review
- [ ] Acceptance-rate targeting — under review

### Phase 2 — open and deferred

- [ ] AURORA temporal stability with contrastive training
- [ ] Lyapunov edge-band tagging and routing based on measured divergence
- [ ] Landauer-exact costing proposal for local entropy changes (ΔH accounting)

### Phase 3 — planned integration

- [ ] Island ecology
- [ ] Reproducibility and checkpoint recovery
- [ ] Critic-in-the-loop evaluation

## Historical results and evidence policy

The [saved validation report](chaosbf/archive/validation/phase1-pre-audit.json) records
**4 passes out of 6**. Two passes use placeholders for Metropolis acceptance
and AURORA coverage. Learning credit and Lyapunov edge-band checks failed.
The PID check had no branch trials. The previously cited **63/64** came from
a separate test set. Neither result establishes current release readiness,
coverage, fitness gains, acceptance rates or controller precision.

The [pre-audit README](https://github.com/Tnsr-Q/ChaosBF/blob/d831a94e4ce2ed8ecb0e3eabf003e527a3e8b1ef/README.md)
and the [alpha](chaosbf/V40_ALPHA_SUMMARY.md), [beta](chaosbf/V40_BETA_SUMMARY.md),
[final](chaosbf/V40_FINAL_SUMMARY.md), [port](chaosbf_wasm/PHASE23_PORT_STATUS.md),
[build](chaosbf_wasm/BUILD_SUCCESS.md) and [gauntlet](GAUNTLET_REPORT.md)
reports preserve historical claims and their original context. Follow the
[release review](https://github.com/Tnsr-Q/ChaosBF/issues/11) for current status.

Before reinstating a performance figure, link the **exact command**, **commit
revision**, **seeds**, **denominator** (actual trials, evaluated offspring or VM
ticks, as appropriate) and **raw output**. For comparisons, report both runs
at matched budgets and measure coverage in the same bins. An adaptive grid
can gain leaves through subdivision alone.

## Acknowledgments

ChaosBF draws on Urban Müller's Brainfuck, John Conway's Game of Life,
Jean-Baptiste Mouret and Jeff Clune's MAP-Elites, and the work of Ilya
Prigogine, Per Bak, Chris Langton and Rolf Landauer on thermodynamics,
criticality, artificial life and computation.

[MIT license](LICENSE) · [Report an issue](https://github.com/Tnsr-Q/ChaosBF/issues)
