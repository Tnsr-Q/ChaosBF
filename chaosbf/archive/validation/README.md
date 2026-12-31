# Historical validation report

[`phase1-pre-audit.json`](phase1-pre-audit.json) preserves the original bytes
from `chaosbf/output/validation_results.json` in the
[pre-audit revision](https://github.com/Tnsr-Q/ChaosBF/blob/d831a94e4ce2ed8ecb0e3eabf003e527a3e8b1ef/chaosbf/output/validation_results.json).
The historical file records neither a tested revision nor a run command.
Its four reported passes include placeholder Metropolis and AURORA values,
an entropy fixture with no change, and a PID case without observed branch
trials. Learning credit and Lyapunov edge-band checks were reported as failed.

The [v2 invariant checker](../legacy_py/invariant_checker_v2.py) is preserved
as historical source, including its old machine-specific import. Use the
[current Phase 1 Python runner](../../docs/phase1_validation.md) for current
revision-specific evidence.
