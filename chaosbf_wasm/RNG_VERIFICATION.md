# Rust and WASM random sampling

Stream **2** uses PCG-XSH-RR 64/32 with a fixed sequence selector of 54.
The first argument to `pcg32_srandom` is the full 64-bit seed. Seed zero is
valid. The previous unversioned stream rotated in the wrong width and lost
bits. Replaying a v1 seed with v2 will change simulation outcomes. Check
`rng_stream_version()` or the `rng_stream_version` field of exported manifests.

## Reproduce the checks

From the repository root with rustup and Node installed, run the following.
Building inside the crate picks up its [linker flags](.cargo/config.toml).
Leave the shipped files in place during verification.

```sh
cd chaosbf_wasm
git rev-parse HEAD
rustc --version
cargo --version
node --version
RUST_MIN_STACK=16777216 cargo test --release
cargo build --release --target wasm32-unknown-unknown
node tests/check-wasm.mjs
```

## Independent reference

The [Rust tests](src/rng.rs) use the first six words for seeds 0, 42 and
2⁶⁴−1 from [pcg-c-basic at bc39cd76](https://github.com/imneme/pcg-c-basic/tree/bc39cd76ac3d541e618606bcc6e1e5ba5e5e6aa3).
Each 64-bit sample concatenates two words, high word first. The bounded
test checks `pcg32_boundedrand(2147483649U)` after seeding with `(0, 54)`,
which exercises rejection. Other tests cover active bits in both halves,
repeatability, half-open floats and bounds wider than 32 bits.

The [per-seed table](tests/branch_hits.csv) gives hits out of 100 draws
for each temperature. It was generated independently with that same C
reference. For every seed from 0 through 255 and each temperature, the
calculation used single-precision arithmetic.

```c
pcg32_srandom(seed, 54);
float p = 0.3f + 0.4f * t;
if (p > 0.9f) p = 0.9f;
int hits = 0;
for (int j = 0; j < 100; ++j)
    hits += (pcg32_random() >> 8) * 0x1p-24f < p;
```

## Branch fixture results

For every seed and temperature, the [native test](src/wasm_api.rs) creates
a new simulation and the [Node test](tests/check-wasm.mjs) creates a fresh
WASM instance per module. Both call `init_sim` with a 256 × 256 tape,
10,000 initial energy and 100 opening braces (`{`). Both disable PID and
variance shaping, step 100 times, and check the step count and temperature.
Each `metrics[5]` must exactly match the table's hit count divided by 100
as an f32. The aggregate rate must be within 0.02 of the operator probability.

| T | Expected | Hits / trials on each implementation | Rate |
|---|---:|---:|---:|
| 0.01 | 0.304 | 7,732 / 25,600 | 0.30203125 |
| 0.5 | 0.500 | 12,676 / 25,600 | 0.49515625 |
| 2 | 0.900 | 22,941 / 25,600 | 0.8961328125 |

All 768 cases agreed across native Rust, the release build, the shipped
module and its packaged copy. This checks branch sampling through the ABI.
It does not test browser controls or establish Python parity.

The recorded run used Linux x86-64, rustc 1.90.0 (1159e78c4),
Cargo 1.90.0 (840b83a10) and Node v24.22.3.

| Artifact | SHA-256 |
|---|---|
| `target/wasm32-unknown-unknown/release/chaosbf_wasm.wasm` | `d2bdc52c98abaaea6ad32be9491916dcbf0c2c0036d514e7037ea23cc68d58bd` |
| `www/chaosbf_wasm.wasm` | `d2bdc52c98abaaea6ad32be9491916dcbf0c2c0036d514e7037ea23cc68d58bd` |
| `www/pkg/chaosbf_wasm.wasm` | `d2bdc52c98abaaea6ad32be9491916dcbf0c2c0036d514e7037ea23cc68d58bd` |
