# ChaosBF v4.0.1 WASM API Documentation

## Overview

This document defines the frozen Application Binary Interface (ABI) for ChaosBF WASM module. All exports maintain backward compatibility and pointer stability guarantees.

## Memory Model

### Pointer Stability

All return pointers remain constant across calls:
- `get_mem_ptr()` → stable tape pointer
- `get_metrics_ptr()` → stable 20×f32 array
- `get_output_ptr()` → stable output buffer
- `aurora_compute_descriptors()` → stable 2×f32 array
- `edge_band_get_stats_ptr()` → stable 5×f32 array
- `ecology_get_stats_ptr()` → stable 4×f32 array
- `critic_compute_fitness()` → stable 2×f32 array

**Important**: Pointers are stable within a single WASM instance. Do not cache pointers across module reloads.

### Memory Layout

```
Tape Memory:     65536 bytes max (actual size returned by get_mem_len())
Code Buffer:     4096 bytes max
Output Buffer:   16384 bytes max
```

## Core Simulation API

### Initialization

```c
void init_sim(
    uint64_t seed,
    size_t width,
    size_t height,
    const uint8_t* code_ptr,
    size_t code_len,
    float e0,
    float t0
)
```

Initializes the simulation state. Call this before stepping or reading simulation state.

**Parameters:**
- `seed`: RNG seed for deterministic runs
- `width`, `height`: Tape dimensions (product saturates to 1–65536 cells)
- `code_ptr`: Initial Brainfuck program
- `code_len`: Program length (max 4096)
- `e0`: Initial energy
- `t0`: Initial temperature

### Optional window entropy accounting

Each `init_sim` starts a fresh ledger in mode 0, including when the seed is
zero. After initialization and before stepping, call `set_cost_policy(3)`
to opt into the Python policy 3 write rule. The function accepts an f64
and returns 1 on success. Unsupported IDs, fractions, nonfinite values,
calls before initialization and changes after execution starts return 0
and preserve the current mode. Pass 0 to select legacy WASM accounting.

The worker accepts `costPolicy` in every reset payload. Omitting it selects
0. Each frame includes a separate `writeLedger` object. Direct WASM clients
can call `get_write_ledger_v1_ptr()` to refresh a seven-element Float64Array.

| Index | Worker field | Value |
|---|---|---|
| 0 | policy | 0 for legacy WASM or 3 for window entropy |
| 1 | writes | Executed writes, including no-ops and successful branch XOR |
| 2, 3 | credit, debit | Cumulative positive and negative adjustment magnitudes |
| 4, 5 | beforeBits, afterBits | Last write's Shannon entropy in bits |
| 6 | adjustment | Signed energy change due to that write alone |

All fields after the policy start at zero. Legacy mode counts writes and
leaves entropy and energy fields at zero. Reads and missed branches preserve
the entire ledger. The metrics and telemetry layouts stay at 20 floats and
12 doubles respectively.

Policy 3 measures up to eight neighbors on each side of the current cell,
clipped at the logical tape boundaries. It adds
`min(0.5, T * (afterBits - beforeBits))` at the write, after base cost and
before the periodic controller update. The VM tracks energy as f32 and the
ledger as f64. The separate `:` sensor retains its original units of nats.

### Reproducing the controlled writes

From `chaosbf_wasm`, use the pinned Rust 1.90.0 toolchain and Node 24.

```sh
rustup target add wasm32-unknown-unknown
RUST_MIN_STACK=16777216 cargo test --release
cargo build --release --target wasm32-unknown-unknown
node tests/check-wasm.mjs
```

The Rust and WASM workflow publishes the revision, toolchain, module hashes,
per-case errors and omitted-write control in `phase1-rust-wasm`. Both native
and Node tests read the Python `window_entropy.csv` fixture. On two cells
with E=200 and T=1, `+,` gives the following energies.

| Runtime | After + | After comma |
|---|---:|---:|
| WASM legacy | 198 | 197 |
| Python policy 2 | 198 | 196.5 |
| Python and WASM policy 3 | 198.5 | 196.5 |

The tests compare controlled writes at absolute tolerance 1e-5. The base
changes for `+` and comma are −2 and −1 in both runtimes. Other base
changes differ, for example WASM charges +1 for `-` and Python policy 3
charges −2. WASM uses PCG32 for branch draws and Python uses its own stream.
The agreement covers the entropy rule on matched writes. Full evolutionary
trajectories can diverge.

### Execution

```c
void step_sim(uint32_t ticks)
```

Executes `ticks` simulation steps. Stops early if energy reaches 0 or code is empty.

### Memory Access

```c
const uint8_t* get_mem_ptr()
size_t get_mem_len()
```

Returns pointer to tape memory and its size in bytes.

```c
const uint8_t* get_output_ptr()
size_t get_output_len()
```

Returns pointer to output buffer and current output length.

### Metrics

```c
const float* get_metrics_ptr()
```

Returns pointer to 20-element float array:

| Index | Metric | Description |
|-------|--------|-------------|
| 0 | steps | Total simulation steps |
| 1 | e | Current energy |
| 2 | t | Current temperature |
| 3 | s | Current entropy |
| 4 | f | Free energy (F = E - TS) |
| 5 | lambda_hat | Hit frequency in the latest 200 `{` trials. The legacy layout uses 1 before the first sample. |
| 6 | mutations | Total mutations performed |
| 7 | replications | Total replications |
| 8 | crossovers | Total crossover operations |
| 9 | learns | Total learning operations |
| 10 | lambda_volatility | λ volatility (std dev) |
| 11 | ds_dt_ema | Entropy time derivative (EMA) |
| 12 | dk_dt_ema | Complexity time derivative (EMA) |
| 13 | complexity_estimate | Kolmogorov complexity proxy |
| 14 | info_per_energy | Information efficiency |
| 15 | bank_size | Genome bank size |
| 16 | output_len | Current output length |
| 17 | pid_kp | PID proportional gain |
| 18 | variance_gamma | Variance shaping parameter |
| 19 | acceptance_rate | Accepted / attempted, including gate-off decisions. The legacy layout uses 0 before the first decision. |

### Versioned runtime telemetry

```c
uint32_t telemetry_version()
const double* get_telemetry_v1_ptr()
uint8_t* get_code_input_ptr()
```

`telemetry_version()` returns 1 before or after initialization. The telemetry
pointer addresses 12 doubles, refreshed on each call after initialization.

| Index | Value |
|-------|-------|
| 0–2 | Attempted, accepted and rejected mutation proposals |
| 3 | Current mutation radius |
| 4 | Number of branch observations in the rolling window |
| 5 | Halt reason (0 active, 1 empty program, 2 energy exhausted) |
| 6 | Accepted / attempted, NaN until a decision exists |
| 7 | Branch hit rate, NaN until a trial exists |
| 8–9 | Completed radius updates and latest proposed edit count |
| 10 | Effective PID integral gain |
| 11 | Total executed ticks |

`get_code_input_ptr()` provides 4096 writable bytes for staging program input
before calling `init_sim`, which copies the bytes. Recreate JavaScript typed
views after WASM calls that can grow linear memory. The legacy metrics layout
and existing exports remain available.

## Configuration API

### PID Controller

```c
void set_pid_params(float kp, float ki, float kd, bool enable)
```

Configures the branch hit controller (target 0.60). Every 50 steps it consumes a fresh observation if available. The integral stays within ±10 and freezes increments that deepen saturation. The temperature clamps to [0.01, 2.0] when the controller runs.

### Variance Shaping

```c
void set_variance_shaping(float gamma, bool enable)
```

Adds a correction based on the EMA of squared branch-rate error while PID is enabled. Both setters ignore a call if any supplied gain is nonfinite. Either setter resets a negative integral gain to zero when gamma is at least 0.4.

### Metropolis MCMC

```c
void set_metropolis(bool enable)
```

Applies the gate to both direct proposals and replication bursts. The bank
receives the pre-burst genome. Proposals edit distinct known nonstructural
positions and draw a different opcode at each position. Static proposal costs
use Python v3 policy 2. At positive temperature, uphill proposals accept with
probability exp(−cost increase / temperature). Editing has no direct energy
charge. A rejected proposal leaves the program unchanged.

The enabled gate adapts the radius in disjoint 100-decision windows. Fewer
than 23 accepts shrinks it by 10%, more than 30 grows it by 10%, and the rest
hold it within [0.01, 0.5]. Toggling the gate discards any partial tuning
window while preserving lifetime counters.

The Rust runtime keeps its existing instruction execution costs and uses
PCG32 and partial Fisher–Yates sampling. Python uses its own random stream
and sampling, so identical seeds need not give matching trajectories. The
forced-decision CSV is shared by the Python and Rust tests. Rust keeps
anti-windup enabled and retains its bounded genome bank and a maximum burst
of six proposals, the upper bound at the supported browser temperature.

## AURORA API (Learned Behavioral Descriptors)

```c
void aurora_init(size_t trace_length, size_t state_features, size_t latent_dim, uint64_t seed)
const float* aurora_compute_descriptors()
```

**Returns**: 2-element float array [descriptor1, descriptor2]

AURORA learns behavioral descriptors via autoencoder with InfoNCE contrastive loss.

## Lyapunov & Edge-Band API

```c
void lyapunov_init(float perturbation, size_t window_size)
void edge_band_init(float marginal_weight, uint64_t seed)
const float* edge_band_get_stats_ptr()
```

**Returns**: 5-element float array [critical_stable, critical_chaotic, marginal, total, marginal_fraction]

Edge-band routing preferentially selects "marginal" elites near the edge of chaos.

## Island Ecology API

```c
void ecology_init(size_t n_islands, uint64_t seed)
void ecology_evolve(uint32_t steps, uint32_t migration_interval)
const float* ecology_get_stats_ptr()
```

**Returns**: 4-element float array [generation, population, immigrants, emigrants]

Multi-island speciation with novelty-deficit migration.

## Critic-in-the-Loop API

```c
void critic_init(size_t ngram_size, float surprise_weight, size_t population_size)
const float* critic_compute_fitness()
void critic_learn_from_output()
```

**Returns**: 2-element float array [total_fitness, surprise_bonus]

N-gram phenotype prediction with surprise-based fitness bonuses.

## Reproducibility Spine API

```c
void repro_init(uint32_t snapshot_interval, bool enable_crash_capsule)
void repro_start_run(const uint8_t* run_id_ptr, size_t run_id_len)
void repro_snapshot()
size_t repro_snapshot_count()
bool repro_rewind(uint32_t target_step)
```

Use snapshots for diagnostics. Calling `init_sim` clears earlier snapshots, the manifest and the crash capsule while preserving the recording configuration.

Rewind restores the instruction pointer, write ledger and at most the first 1,024 tape bytes. Snapshots omit RNG state and other execution state at every interval. For exact replay, start from the original inputs, seed and cost policy.

## Validation API

```c
int32_t self_check()
```

**Returns**:
- `1` if all invariants pass
- `0` if any check fails

**Checks:**
1. Committed mutation count agrees with accepted proposals and free energy is finite
2. Pointer stability (metrics pointer unchanged)
3. State consistency (bounds checking)

Call after `init_sim` to validate setup. If returns `0`, halt simulation and report error.

## Seeded runs

The additive export `uint32_t rng_stream_version()` returns 2 even before
initialization. Pass a 64-bit seed to `init_sim` as a JavaScript BigInt,
including `0n` for seed zero. Record the stream version and seed together.
Older modules with no version export used a biased stream and give different
trajectories for the same seed.

See the [native and WASM verification results](RNG_VERIFICATION.md) for
branch sampling. They cover the direct ABI with both controllers disabled.
The Python VM uses a separate generator.

## Error Handling

Functions expecting initialized state will panic with descriptive message if called before `init_sim`. Check `self_check()` return value to validate initialization.

## Performance Notes

- Hot loop: `step_sim` with 100-1000 tick batches
- Avoid calling getters every frame (cache pointers)
- Metrics update is cheap (no allocation)
- AURORA/Critic updates are O(n) in trace length

## ABI Changelog

### v4.0.1
- Replaced `static mut` with thread-local storage
- Added `get_mem_len()` for tape size queries
- Added `self_check()` validation function
- Fixed acceptance_rate metric (index 19)
- Froze all exports in `wasm_api.rs`

### v4.0.0
- Initial stable release
