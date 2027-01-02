# Grid runs and archive migration

From any working directory, set `repo` to the checkout's absolute path. Install
the repository's Python requirements, then run:

```sh
python "$repo/chaosbf/src/aurora_map_elites.py" --iterations 2 --steps 60 --output runs/fixed
python "$repo/chaosbf/src/zoom_grid_map_elites.py" --iterations 2 --steps 60 --output runs/zoom
python "$repo/chaosbf/src/visualize.py" --archive runs/fixed_grid.json
```

The fixed and zoom entry points default to four manual axes. Both scripts create
missing output directories. The visualization CLI accepts a saved grid, prints
the available champions, and reports missing legacy fields on stderr. Its
existing positional program argument still produces a VM trace with plots.
`aurora.py` trains encoders and retains its latent coverage analysis methods.
The older v2 logging CLI and experiments still require their v2 interpreter.
Archived MAP-Elites scripts and their plot routines are historical entry points.

## Fitness, features and cost

Fitness v1 is the VM's `info_per_energy`:

```text
dK_dt_ema / max(1, abs(window_start_energy - current_energy) / 100)
```

The denominator uses the configured 100-tick window length even during a partial
window. The VM samples complexity every 10 completed ticks and immediately
before a percent instruction clears the output buffer. On a coincident sample
tick, it also samples the cleared buffer. The EMA uses the VM's default alpha of 0.2. The score can be negative after complexity decreases.
Empty output and constant strings shorter than 20 characters have zero
complexity. Below 20 characters, the proxy is Shannon entropy in bits times
length. Starting at 20 characters, it is the nonnegative difference between raw
length and zlib-level-9 Latin-1 compressed length, with string length as the
fallback when encoding fails. This boundary is intentional in v1.

Grid feature v1 orders the axes as signed branch target error, information per
energy, entropy slope, and volatility. The transforms are
`(rate - target) / 0.3` (`-2.5` when branch rate is unavailable),
`2 * fitness - 1`, `2 * entropy_slope`, and `10 * volatility`.
The two latent axes, when available, follow the manual axes. Both grids use
cost policy 2 (see [the VM cost policy](v3_cost_policy.md)). The VM opcode `!`
has its own promotion score.

The fixed grid fits population mean and standard deviation on the evaluated
founder set before any insertion, with unit scale for constant and near-constant
axes. It freezes this transform and saves the calibration parameters. Programmatic
callers can also fit `search.whitener` on a representative matrix before inserting
individual genomes, or disable whitening. The zoom grid uses unnormalized axes.
Both clip to the indexing bounds of −3 to 3 and preserve the original values
in evaluation history.

## Frozen encoders

```sh
python "$repo/chaosbf/src/aurora.py" --epochs 10 --steps 60 --output runs/encoder.npz
python "$repo/chaosbf/src/aurora_map_elites.py" --aurora-model runs/encoder.npz --output runs/fixed6
python "$repo/chaosbf/src/zoom_grid_map_elites.py" --n-dims 6 --model runs/encoder.npz --output runs/zoom6
```

Keep the `_metadata.json` sidecar beside the weights. Model v1 declares a dense
ReLU encoder with a linear latent layer. Its training field identifies
reconstruction training or the versioned [temporal objective](temporal_training.md).
Both use the same inference transform. The input
starts with the final `trace_length` output bytes divided by 255, left-aligned
and zero-padded. The following state features are ordered as energy / 200,
temperature, entropy / 10, branch rate (−1 if unavailable), branch volatility
× 10, output complexity / 100, mutations / 100, replications / 10, entropy
derivative EMA, and complexity derivative EMA. The latent output has no
postprocessing. Weight shapes, finite values, training history, feature order,
transform version, and weight identity are checked before a learned run.
Retrain and export a versioned model when only an unversioned sidecar is available.

## Archive v3 and Phase 2

`grid_archive.read_archive(path)` preserves the JSON data and exposes
`champions()` for inspection. Validation checks VM options, policy versions, feature and fitness consistency,
lineage, tick totals, cell coordinates and membership, champion order, and
logical capacities. Use the Observatory verifier to independently regenerate
the VM measurements. Both runners write the runner type, evaluation
contract, seed, tick budget, index configuration, and model identity. Each
evaluation includes its initial energy and temperature, ID, parent and family,
raw descriptors, score, and ticks. Leaves identify their full coordinate paths,
history IDs, and champion. Ties favor the earliest evaluation. The model
reference is content-based. Use
`read_archive(path, expected_model=encoder.reference())` to verify an encoder
before reusing its coordinates.

Earlier fixed exports retain the coordinate keys and saved elites. Zoom v2
retains recorded evaluation and champion IDs. The reader reports unavailable
policy, model, or initial configuration, and reports unavailable history or
parentage for champion-only files. These files remain readable for historical
inspection. Archive v3 describes completed evaluations and is an analysis
interface. Exact resume state would require a separate checkpoint contract.

Phase 2 consumers should use the explicit fitness, feature, cost, and model
references when comparing runs. Changes to preprocessing or scores require a
new contract version. [Temporal training](temporal_training.md) runs offline.
Refreshing an encoder during a search remains Phase 2 backlog work.
