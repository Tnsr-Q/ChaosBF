# Phase 1 validation

Install `requirements.txt` from the repository root. Run the Python v3 checks,
negative controls, and seeded smoke search:

```sh
python3 chaosbf/tests/validation_suite.py --verbose --output results/phase1-python.json
python3 chaosbf/tests/negative_controls.py --output results/phase1-controls.json
python3 chaosbf/src/zoom_grid_map_elites.py --iterations 300 --steps 60 --seed 42 --output results/smoke
```

The report goes to stdout by default. With `--output`, the runner creates
missing parent directories. Relative paths resolve against the caller's
working directory. The report identifies the checkout revision when Git
metadata is available and records the Python, NumPy and platform versions,
required test IDs, outcomes, observations and exclusions. The command exits
nonzero on any required failure, error, skip, missing check or empty suite.

The [required manifest](../tests/phase1_checks.txt) names the supported v3
software checks. Fixtures exercise observed branch hits and trials, energy
and entropy changes, learning credits, and eligible mutation proposals.
The branch fixture records a seeded tail frequency and controller updates.
The report does not treat the observed frequency as a performance or
convergence guarantee.

The negative-control runner checks each target on an unchanged copy, then
independently changes one line in a disposable source copy. Each mutant
must fail its named assertion. Missing source matches, imports, skips, test
errors and unrelated assertions fail the negative-control run.

GitHub Actions runs the Python checks on the pushed or PR head revision and
publishes `phase1-python-validation` with both JSON reports and the PID
trace. The `phase1-python-smoke` artifact holds the seed-42 zoom-grid run's
revision, console log and complete archive. The smoke job checks 304 recorded
evaluations, including 300 offspring, and three curriculum updates.
The separate Rust and WASM workflow runs native tests plus Node tests of
rebuilt and shipped modules and publishes its own `phase1-rust-wasm` logs.

Frozen encoder inference and rejection of unsupported contrastive training
are covered by Python regression checks. AURORA coverage improvement,
temporal training, Lyapunov edge-band claims and browser UI verification are
outside this suite's release evidence. The
[historical saved report](../archive/validation/README.md) has its own
provenance and records the pre-audit results.

## Checkout hygiene

Run `python3 chaosbf/tests/check_tracked_caches.py` to reject Python caches
in Git's index. The Python workflow also runs both grid entry points from a
temporary directory and checks tracked files after validation. Ignore rules
allow locally generated caches while keeping them out of version control.
The checked-in WASM modules, datasets, and shared test fixtures are intentional
artifacts used by the separate runtime and regression checks.
