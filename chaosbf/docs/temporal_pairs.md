# Temporal AURORA pairs

The [sampler](../src/temporal_pairs.py) consumes complete evaluations from
[verified trajectory sidecars](trajectories.md). Pass all runs that will share
a split in one call. Use distinct run IDs and keep the file order fixed.

```python
from itertools import chain
from temporal_pairs import build_dataset
from trajectory import read_trajectory

rows = chain(read_trajectory("collection-a.jsonl.gz"),
             read_trajectory("collection-b.jsonl.gz"))
dataset = build_dataset(rows, seed=0, stride=10, holdout_fraction=0.2, strict=True)
report = dataset.manifest()
for train_indices, pairs in dataset.batches(32, epoch=0):
    reconstruction_rows = dataset.X[train_indices]
    # Pair indices refer to the full dataset.X, including auxiliary training rows.
```

Grid sidecars also require their source archive in `read_trajectory`.
Pass the sampling stride used for recording. Each matrix row uses the
[existing feature order and fixed normalization](grid_contracts.md). There is
no fitted transform. An unavailable branch rate remains −1. The default
input has 50 normalized output bytes followed by ten state features.

## Split and sample

1. Read the family and **initial** genome from tick zero. Family indices
   belong to a run. Union families linked by identical inputs transitively,
   including across seeds and runs. Later self-modification cannot change
   the grouping.
2. Shuffle the connected components with the pair-generation stream. Hold
   out the ceiling of the requested fraction of components, keeping at least
   one for training. Row counts may be unbalanced. A positive holdout request
   with only one component fails. Choose `holdout_fraction=0` explicitly for
   a training-only dataset.
3. Pair consecutive training observations only when run, evaluation and VM
   seed match and ticks differ by exactly one stride. A final partial stride
   still contributes to reconstruction. It creates no extra positive.
4. For each positive, sample at most five distinct other training inputs
   uniformly without replacement. Pick one recorded training row uniformly
   per selected input. If no other input exists, count the skipped term.
   Strict mode requires at least one usable term.
5. Shuffle training indices with the dedicated shuffle stream, jumping by
   the epoch index. Keep the final partial batch. A positive appears in the
   batch containing its anchor, even if other members fall outside the batch.
   The split and pair assignments stay fixed across epochs.

## Replay the small manifest

The [checked example](../tests/fixtures/temporal-pairs-v1.json) uses five
evaluations, including a repeated input with a different seed. Each
evaluation has ticks 0, 10 and 15. Twelve training rows yield four usable
positives and eight negative samples. Three rows are held out.

In the manifest, row IDs are `[run, evaluation, seed, tick]`. Pair indices
are zero-based positions in that list. Each evaluation's `start` points
to tick zero. Its split applies until the next evaluation. The feature
digest covers little-endian float64 rows in matrix order.

The sampler was tested at `a5e40e93535c5687ea0c093dfccedbadd764007b`.
Run from the repository root with the project requirements installed.
The Python workflow publishes the regenerated manifest and training
measurements in the `temporal` folder of `phase1-python-validation`.

```sh
git rev-parse HEAD
python3 chaosbf/tests/test_temporal_pairs.py --manifest > /tmp/temporal-pairs.json
cmp /tmp/temporal-pairs.json chaosbf/tests/fixtures/temporal-pairs-v1.json
python3 -m unittest discover -s chaosbf/tests -p test_temporal_pairs.py
```
