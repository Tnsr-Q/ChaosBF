# Python v3 branch hit controller

Each `{` contributes one trial. `branch_rate` (legacy `branching_factor`) is the
hit fraction in the last `lambda_window` trials, 200 by default. `branch_count`
counts that window. `branch_trials` and `branch_hits` are cumulative. With no
trials, the count is zero and both rate fields and `lambda_dev` are null.
The latter is the absolute deviation from the configured target.

The PID loop runs every 50 instructions by default, only when new trials
are available. It uses target minus observed hit rate since increasing
temperature increases the hit probability. The target defaults to 0.60.
The integral is bounded to ±10. Anti-windup skips increments that push the
temperature farther beyond a bound. Optional variance shaping adds
`gamma * (var_target - EMA(error²))` to the correction.

Pass `branch_target`, `integral_limit`, `anti_windup`, `kp`, `ki`, `kd` and
`gamma` at construction or use `vm.configure_controller(...)` to change
settings together. Negative `ki` becomes zero when `gamma >= 0.4` or
anti-windup is disabled. Direct gain assignments, including legacy
`pid_kp`, `pid_ki`, `pid_kd` and `variance_shaping_gamma`, use the same guard.
After a guard reset, explicitly set a new gain to resume integration with it.

Numeric feature arrays need an explicit missing coordinate. AURORA uses
−1 for missing rate or absolute deviation. The zoom grid uses −2.5 for
missing normalized deviation. The twin distance omits a branch coordinate
unless both twins have trials. The PID tuner requires real branch events.

## Reproduce the comparison

From the repository root run the following with the Python dependencies installed.

```sh
python3 chaosbf/tests/test_pid_controller.py -v
python3 chaosbf/tests/pid_trace.py > /tmp/chaosbf_pid.csv
diff -u chaosbf/docs/pid_trace.csv /tmp/chaosbf_pid.csv
```

The [paired traces](pid_trace.csv) record cumulative hits, window rate,
controller state and energy every 50 ticks. Program `{` starts with 30,000
energy and temperature 0.1. Each row below summarizes two 6,000-trial runs
with the same random seed and variance shaping disabled.

| Seed | Hits with PID | Hits without PID |
| ---: | ---: | ---: |
| 0 | 3610 | 1970 |
| 1 | 3590 | 2022 |
| 7 | 3606 | 2114 |
| 42 | 3589 | 2038 |
| 123 | 3618 | 2025 |

The full-run frequencies with PID are close to the target, while the
last 200 trials vary from 0.56 to 0.695. Hit frequency does not measure
a Lyapunov exponent or establish criticality.
