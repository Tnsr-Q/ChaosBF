import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const temperatures = [0.01, 0.5, 2];
const expected = [0.304, 0.5, 0.9];
const program = new TextEncoder().encode('{'.repeat(100));
const [header, ...rows] = readFileSync('tests/branch_hits.csv', 'utf8').trim().split(/\r?\n/);
assert.equal(header, 'seed,T=0.01,T=0.5,T=2');
assert.equal(rows.length, 256);

for (const path of [
  'target/wasm32-unknown-unknown/release/chaosbf_wasm.wasm',
  'www/chaosbf_wasm.wasm',
  'www/pkg/chaosbf_wasm.wasm',
]) {
  const bytes = readFileSync(path);
  console.log(path, 'SHA-256', createHash('sha256').update(bytes).digest('hex'));
  const module = new WebAssembly.Module(bytes);
  const totals = [0, 0, 0];
  for (const [seed, row] of rows.entries()) {
    const [id, ...hits] = row.split(',').map(Number);
    assert.equal(id, seed);
    assert.equal(hits.length, temperatures.length);
    for (const [i, t] of temperatures.entries()) {
      const wasm = new WebAssembly.Instance(module).exports;
      assert.equal(wasm.rng_stream_version?.(), 2, path);
      // Reserve a fresh page for the program before Rust initializes its allocator.
      const codePtr = wasm.memory.grow(1) * 65536;
      new Uint8Array(wasm.memory.buffer, codePtr, program.length).set(program);
      wasm.init_sim(BigInt(seed), 256, 256, codePtr, program.length, 10000, t);
      wasm.set_pid_params(0, 0, 0, false);
      wasm.set_variance_shaping(0, false);
      wasm.step_sim(100);

      const ptr = wasm.get_metrics_ptr();
      const metrics = new Float32Array(wasm.memory.buffer, ptr, 20);
      assert.equal(metrics[0], 100);
      assert.equal(metrics[2], Math.fround(t));
      assert.equal(metrics[5], Math.fround(hits[i] / 100), `${path} seed=${seed} T=${t}`);
      totals[i] += hits[i];
    }
  }
  const trials = rows.length * program.length;
  for (const [i, hits] of totals.entries()) {
    const rate = hits / trials;
    console.log(`  T=${temperatures[i]}: ${hits}/${trials} = ${rate}`);
    assert.ok(Math.abs(rate - expected[i]) <= 0.02);
  }
}
