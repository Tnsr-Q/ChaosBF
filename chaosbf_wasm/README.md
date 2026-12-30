# ChaosBF Rust/WASM

**Experimental.** The browser demo runs a byte-tape interpreter in a Web
Worker and draws a copy of the tape on a canvas. The [release review](../README.md)
covers the separate Python interpreter, open roadmap and evidence requirements.

## Running the shipped demo

From `chaosbf_wasm/`, serve the web directory with Python 3.

```sh
python3 -m http.server 3000 --bind 127.0.0.1 --directory www
```

Open `http://127.0.0.1:3000/`. The [worker](www/worker.js) fetches
`www/chaosbf_wasm.wasm` directly. It ignores the copy under `www/pkg/`.
See the [quick start](QUICKSTART.md) for controls and known issues.

## Building from source

Use rustup and the [pinned Rust toolchain](../rust-toolchain.toml).
Run Cargo from `chaosbf_wasm/` so that it reads the
[linker settings](.cargo/config.toml) for the stack, memory and exports.

```sh
rustup target add wasm32-unknown-unknown --toolchain 1.90.0
cargo build --release --target wasm32-unknown-unknown
```

The result is `target/wasm32-unknown-unknown/release/chaosbf_wasm.wasm`.
Keep the shipped binary intact for comparisons. To try a rebuild locally,
copy `www/` to a separate directory, replace `chaosbf_wasm.wasm` there and
serve that directory. A successful build does not verify either binary's behavior.

## Runtime differences

[The opcode table](src/ops.rs) recognizes the same 22 symbols as
[Python v3](../README.md#python-v3-operators). Check the
[execution path](src/state.rs) before comparing traces.

- Comma resets a cell to zero. Square brackets handle loops. `{` runs one
  trial with hit probability `min(0.9, 0.3 + 0.4T)` and toggles the low bit
  on a hit. `}` has a simulated cost and no jump.
- λ indicates branch hit frequency. With no trials the VM reports 1.0.
  At the [audited revision](https://github.com/Tnsr-Q/ChaosBF/commit/d831a94e4ce2ed8ecb0e3eabf003e527a3e8b1ef)
  the Rust buffer stopped recording after the first 200 trials.
  A Lyapunov estimate requires separate divergence measurements.
- The VM applies simulated instruction costs. `;` charges energy based on
  cached local entropy and adds that entropy to the accumulator. These
  bookkeeping values cannot establish physical erasure costs.
- `*` saves code to a bounded genome bank when permitted and attempts
  edits to the running code. It never launches an independent VM.
- `#` updates the complexity estimate from nonempty output length. `%`
  divides that estimate by remaining energy when positive. These operators
  do not print or clear the output as they do in Python.
- See [src/rng.rs](src/rng.rs) for the random stream used by this revision.
  Record the revision, binary digest and seed when comparing runs. See
  [RNG verification](https://github.com/Tnsr-Q/ChaosBF/issues/14) for
  the native, rebuilt and shipped module fixtures.

The [API reference](WASM_API.md) describes the WebAssembly interface.
[Controller and proposal verification](https://github.com/Tnsr-Q/ChaosBF/issues/20)
and [browser verification](https://github.com/Tnsr-Q/ChaosBF/issues/21)
remain open.

[MIT license](../LICENSE)
