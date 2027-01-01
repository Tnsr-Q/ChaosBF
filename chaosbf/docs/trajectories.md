# Trajectory sidecars, version 1

The fixed and zoom grids, Lineage Observatory recording and AURORA training accept
`--trajectory PATH`. A `.gz` suffix selects gzip. The default stride is 10 completed
ticks. Use `--trajectory-stride 1` to capture every tick. Archive v3 and earlier
read-only snapshots can still be opened with `grid_archive.read_archive` on their own.

## Reproduction

Run from the repository root with Python 3.12 and the repository requirements.

```sh
python3 chaosbf/src/zoom_grid_map_elites.py --steps 35 --iterations 3 --seed 0 --cost-policy 3 --output /tmp/zoom --trajectory /tmp/zoom.jsonl.gz
python3 chaosbf/src/trajectory.py /tmp/zoom.jsonl.gz --archive /tmp/zoom_grid.json
python3 chaosbf/src/aurora_map_elites.py --steps 35 --iterations 3 --seed 42 --output /tmp/fixed --trajectory /tmp/fixed.jsonl --trajectory-stride 1
python3 chaosbf/src/trajectory.py /tmp/fixed.jsonl --archive /tmp/fixed_grid.json
python3 chaosbf/src/aurora.py --epochs 1 --steps 35 --output /tmp/encoder.npz --trajectory /tmp/training.jsonl.gz
python3 chaosbf/src/trajectory.py /tmp/training.jsonl.gz
```

The reference search produced 49,216 observations over 466,477 completed ticks
in 1,804 evaluations. At stride 10 the sidecar occupied about 73.51 MB of JSONL
and 4.93 MB compressed. Actual sizes depend on run identity and compression.
The Observatory workflow publishes this file, the recording, revision and verification log.

```sh
python3 chaosbf/src/lineage_observatory.py record --output /tmp/original.json
python3 chaosbf/src/lineage_observatory.py record --output /tmp/recorded.json --trajectory /tmp/reference.jsonl.gz
cmp /tmp/original.json /tmp/recorded.json
python3 chaosbf/src/trajectory.py /tmp/reference.jsonl.gz --archive /tmp/recorded.json
gzip -l /tmp/reference.jsonl.gz
```

## Streaming from Python

With `chaosbf/src` on the Python path, keep a single context open through the
last insertion and export. Each context binds one run. Its optional `run_id`
defaults to a fresh UUID independent of simulation RNGs. Ad hoc `evaluate`
probes have no archive ID and produce no rows. The fixed grid reserves IDs in
input order before fitting its founder calibration. Only the final archive in
the context matches the sidecar. Leaving the context detaches recording.

```python
from grid_archive import read_archive
from trajectory import read_trajectory, record_trajectories
from zoom_grid_map_elites import ZoomGridMAPElites

with record_trajectories("search.jsonl.gz", stride=10) as recorder:
    grid = ZoomGridMAPElites(seed=0, steps_per_eval=35, recorder=recorder)
    grid.run(["+.%", "{.}"], vm_tick_budget=71, verbose=False)
    grid.export_grid("search.json")

archive = read_archive("search.json").data
for row in read_trajectory("search.jsonl.gz", archive):
    if row["halt_reason"]:
        print(row["evaluation_id"], row["tick"], row["stats"]["info_per_energy"])
```

AURORA collection has its own ordered input list in the manifest. Call
`read_trajectory(path)` for this source. To re-encode an observation use
`encoder.features_from_observation(row["output"], row["stats"])`. Grid
VMs reuse the run seed. Seeded AURORA collection uses seed plus input index,
and unseeded collection records each actual VM seed. Search selection and
mutation use separate NumPy streams. Pair generation, shuffling and bootstrap
have dedicated stable stream IDs in `rng_streams.Stream`.

## File contract and checks

* The key is run ID, evaluation ID, VM seed and completed tick. Tick zero includes
  family, actual step cap, genome, pointer and a zero-fill tape recipe. Later rows
  list sorted address and byte pairs that changed since the preceding sample.
  Apply these assignments in order. Each row carries the current genome, instruction
  and tape pointers, current output, cumulative emitted bytes and raw VM statistics.
  A missing branch rate is JSON null. A sampled miss can have rate zero.
* The final observation carries exactly one halt reason, including at tick zero
  or a stride boundary. Reasons are `step_cap`, `energy_exhausted`, `empty_genome`
  and, for standalone VM runs, `end_of_program`.
* The last line contains the manifest and checksum. It records the implementation
  digest, version, stride, seed plan, policy, controller and gate options, feature
  identity and frozen model reference where applicable. The archive digest covers
  the complete validated v3 document as sorted, compact ASCII JSON. The checksum
  covers the observation bytes and canonical manifest. Publication uses a temporary
  file in the target directory and atomic replacement after successful completion.
* Before yielding data the reader checks the checksum and source, then runs each
  VM again from its recorded initial conditions and compares every serialized
  observation. It checks terminal ticks, fitness and manual descriptors against
  the archive. Frozen latent coordinates are bound by the archive and model digests.
  Strict replay compares the implementation digest against the installed source files.
  Keep the tested revision to reproduce old runs. For a behavioral comparison across
  revisions, explicitly pass `--allow-source-mismatch` or `allow_source_mismatch=True`.
  This warns on a different implementation and still requires matching data and replay.
  Digest equality alone does not authenticate the author.
* Recording holds one VM, its previous tape snapshot and the current observation.
  The reader scans a seekable file for validation, replay and consumption, one
  observation at a time. Grid validation needs the existing archive. Standalone
  AURORA retains one input record per genome. Storage grows with the sampled output
  buffers and tape changes.

## Regression evidence

The small VM fixture uses a 16-cell tape and a clear at tick three. The low-level
`TrajectoryWriter` accepts one VM and stores the full initial tape for custom
starts, including twin experiments. The checked fixture covers these raw rows.
The sidecar tests exercise complete manifests, compressed reads, recomputed
checksums on corrupted data and the eight grid, seed and policy combinations.

```sh
python3 chaosbf/tests/trajectory_fixture.py > /tmp/trajectory-v1.jsonl
cmp /tmp/trajectory-v1.jsonl chaosbf/tests/fixtures/trajectory-v1.jsonl
python3 -m unittest discover -s chaosbf/tests -p 'test_trajectory*.py'
python3 -m unittest discover -s chaosbf/tests
```
