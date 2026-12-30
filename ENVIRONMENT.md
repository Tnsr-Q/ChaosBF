# ChaosBF development environment

Run these commands from the repository root. The Python interpreter can run
independently of the experimental Rust/WASM demo.

## Python

Use Python 3.12 for the setup tested here. The package requirements are in
[requirements.txt](requirements.txt).

```sh
python3 -m venv venv
. venv/bin/activate
python -m pip install -r requirements.txt
python chaosbf/src/chaosbf_v3.py '++++++++[>++++++++<-]>+.,' --seed 42 --energy 500 --steps 109
```

Look for `Steps: 109` and `Final Output: A`. The legacy
`chaosbf/quickstart.sh` assumes a machine-specific path and uses an older VM.

## Rust and browser WASM

Install [rustup](https://rustup.rs/) and [Node.js](https://nodejs.org/)
(tested with Node 24). Running Cargo under rustup in the checkout uses
[rust-toolchain.toml](rust-toolchain.toml), which pins Rust 1.90.0.
The browser module requires `wasm32-unknown-unknown`. The other configured
targets (`wasm32-wasip1-threads`, `wasm32-wasip2` and `wasm32v1-none`) are
optional for this build.

```sh
cd chaosbf_wasm
rustc --version
rustup target add wasm32-unknown-unknown
RUST_MIN_STACK=16777216 cargo test --release
cargo build --release --target wasm32-unknown-unknown
node tests/check-wasm.mjs
```

The build writes `target/wasm32-unknown-unknown/release/chaosbf_wasm.wasm`.
Keep that output separate from the checked-in modules in `www/` and
`www/pkg/` when checking for differences. See the
[sampling results and artifact digests](chaosbf_wasm/RNG_VERIFICATION.md)
for the fixtures exercised by Node. Browser rendering and controller
behavior need separate verification.

## Check the combined setup

From the root, with the Python environment active, run
`./verify-environment.sh` for a Python smoke test and checks of the Rust
version, browser target and Node availability. Run the commands above for
the native tests and WASM comparison.
