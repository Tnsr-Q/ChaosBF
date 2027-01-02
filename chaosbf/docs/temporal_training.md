# Temporal AURORA training

AURORA can train on [temporal pairs](temporal_pairs.md) drawn from recorded VM
observations. The control uses the same training rows, initial weights and
batch order with α = 0. The two models below start fresh from seed 0.
The first command records observations and produces a separate collection
model whose weights play no part in the comparison.

```sh
work=$(mktemp -d)
python3 chaosbf/src/aurora.py --seed 0 --steps 60 --epochs 1 \
    --trajectory "$work/rows.jsonl.gz" --output "$work/collection.npz"
for alpha in 0 0.1; do
    python3 chaosbf/src/aurora.py --temporal "$work/rows.jsonl.gz" \
        --trajectory-stride 10 --seed 0 --strict-contrastive \
        --epochs 5 --batch-size 8 --alpha "$alpha" --tau 0.1 \
        --output "$work/model-$alpha.npz"
done
```

For grid trajectories supply the corresponding `--archive run_grid.json`.
Match the recording stride. The default holdout is 20% of connected
founder components. Strict mode requires at least one usable pair across
the training split. A batch with no usable pairs uses reconstruction alone.

From Python, with `chaosbf/src` on the module path, pass a verified dataset
and retain the returned training log.

```python
from aurora import AURORADescriptors
from temporal_pairs import build_dataset
from trajectory import read_trajectory

data = build_dataset(read_trajectory("rows.jsonl.gz"), stride=10, seed=0, strict=True)
model = AURORADescriptors(seed=0)
log = model.train_temporal(data, epochs=5, batch_size=8, alpha=0.1, tau=0.1)
model.save("joint.npz")
restored = AURORADescriptors()
restored.load("joint.npz")
frozen = restored.frozen_snapshot()
assert frozen.reference() == model.reference()
```

## Objective and replay

`temporal_infonce` version 1 minimizes reconstruction MSE over all entries
in the minibatch plus α times mean InfoNCE over its usable anchors.
Defaults are α = 0.1 and τ = 0.1. The weight must be finite and nonnegative.
The temperature must be finite and positive.

For each anchor, divide each latent vector by `max(norm, 1e-8)`. Score the
positive and each negative by dot product with the normalized anchor.
Subtract the highest score before dividing by τ. The term is the log of
the sum of exponentials minus the positive logit. Gradients accumulate
across repeated roles and both encoder layers using the same weights.
Reconstruction alone contributes to the decoder. The optimizer checks all
candidate weights for finiteness before applying a single SGD step.

Keep the [model sidecar](grid_contracts.md) alongside the weights. The
model identity includes the objective settings and a digest of the dataset
manifest. The CLI also writes a version 1 `_training.json` log. It includes
the initialization seed, manifest, model identity and every batch in order.
Batch indices refer to `dataset.row_ids`. Select the pairs whose anchors
are in that batch. Each entry contains MSE, unweighted InfoNCE, total loss,
usable pair count, the unweighted contrastive gradient norm and the norm
of each combined parameter gradient.

## Optimizer checks

Tested at `04544d1b133f0f3c9768159c160646124cc56531` with Python 3.12.14 and
NumPy 2.3.5. Run the following from the repository root. The
[checked JSON](../benchmarks/temporal_training_results.json) contains
the 25 batches, row IDs, pair assignments, parameter deltas and diagnostics.
Floating-point results and model hashes can vary across numerical libraries.

```sh
git rev-parse HEAD
python3 -m unittest discover -s chaosbf/tests -p test_temporal_training.py
python3 chaosbf/tests/test_temporal_training.py --evidence /tmp/temporal-results.json
diff -u chaosbf/benchmarks/temporal_training_results.json /tmp/temporal-results.json
```

The gradient test uses an independent float64 objective with centered
differences of step 10⁻⁶. All 53 parameters lie in a fixture away from ReLU
and normalization boundaries. Each derivative must pass an absolute error
of 10⁻⁷ or a relative error of 10⁻⁴, using the sum of magnitudes as denominator.
Zeroing the InfoNCE gradient while preserving its loss fails the encoder check.

| Parameter | Max absolute error | Max relative error | First step Δ at α = 0 | First step Δ at α = 0.1 |
| --- | ---: | ---: | ---: | ---: |
| W_enc1 | 4.33e-10 | 1.27e-8 | 0 | 0.063944 |
| b_enc1 | 2.84e-10 | 7.55e-9 | 0 | 0.009775 |
| W_enc2 | 8.63e-10 | 5.84e-10 | 0 | 0.047604 |
| b_enc2 | 2.26e-10 | 3.42e-10 | 0 | 0.013166 |
| W_dec1 | 3.80e-10 | 1.02e-7 | 0 | 0 |
| b_dec1 | 6.03e-10 | 5.69e-8 | 0 | 0 |
| W_dec2 | 4.88e-10 | 5.74e-9 | 0 | 0 |
| b_dec2 | 4.30e-10 | 2.57e-10 | 0 | 0 |

Δ is the Euclidean norm of the difference from a reconstruction-only
update on the first real minibatch below. Seven usable pairs give MSE
0.263915 and InfoNCE 3.112379 before the update. At α = 0 all eight tensors
also match reconstruction training exactly after all 25 batches.

## Exploratory generalization check

The test harness records nine genomes for 40 ticks each, sampling every
ten ticks from tick zero. Both arms use seed 0, five epochs, batches of
eight, τ = 0.1 and learning rate 0.01. After training, compute the cosine
similarity to the next observation minus the mean similarity to other
genomes at the same target tick within that split. Average this margin
over adjacent pairs. Larger margins indicate stronger separation.

| Split | Genomes | Pairs | α | MSE | Cosine margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 7 | 28 | 0 | 0.1790 | 0.1740 |
| Train | 7 | 28 | 0.1 | 0.1883 | 0.1563 |
| Held out | 2 | 8 | 0 | 0.1485 | 0.2508 |
| Held out | 2 | 8 | 0.1 | 0.1521 | 0.1006 |

**The joint objective did not improve the held-out margin in this run.**
The gradient checks establish that the optimizer changed both encoder
layers. Two held-out genomes and one seed provide too little evidence to
judge whether temporal training improves stability in general.
