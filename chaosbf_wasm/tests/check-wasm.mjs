import assert from 'node:assert/strict';
import { checkEntropy, checkWorker } from './window-entropy.mjs';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const temperatures = [0.01, 0.5, 2];
const expected = [0.304, 0.5, 0.9];
const program = new TextEncoder().encode('{'.repeat(100));
const [header, ...rows] = readFileSync('tests/branch_hits.csv', 'utf8').trim().split(/\r?\n/);
assert.equal(header, 'seed,T=0.01,T=0.5,T=2');
assert.equal(rows.length, 256);

const modules = [
  'target/wasm32-unknown-unknown/release/chaosbf_wasm.wasm',
  'www/chaosbf_wasm.wasm',
  'www/pkg/chaosbf_wasm.wasm',
];

const rebuilt = readFileSync(modules[0]);
for (const path of modules) {
  const bytes = readFileSync(path);
  console.log(path, 'SHA-256', createHash('sha256').update(bytes).digest('hex'));
  const module = new WebAssembly.Module(bytes);
  assert.ok(bytes.equals(rebuilt), path + ' differs from fresh build');
  checkEntropy(module);
  await checkWorker(bytes);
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

function run(module, code, { seed = 0n, energy = 2000, temperature = 0, gate = false } = {}) {
  const wasm = new WebAssembly.Instance(module).exports;
  assert.equal(wasm.telemetry_version(), 1);
  const bytes = new TextEncoder().encode(code);
  const ptr = wasm.get_code_input_ptr();
  new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
  wasm.init_sim(seed, 16, 16, ptr, bytes.length, energy, temperature);
  wasm.set_metropolis(gate);
  return wasm;
}

function snapshot(wasm) {
  const metricsPtr = wasm.get_metrics_ptr();
  const telemetryPtr = wasm.get_telemetry_v1_ptr();
  const tapePtr = wasm.get_mem_ptr();
  const length = wasm.get_mem_len();
  const buffer = wasm.memory.buffer;
  return {
    metrics: [...new Float32Array(buffer, metricsPtr, 20)],
    telemetry: [...new Float64Array(buffer, telemetryPtr, 12)],
    tape: [...new Uint8Array(buffer, tapePtr, length)],
  };
}

for (const path of modules) {
  const module = new WebAssembly.Module(readFileSync(path));
  const empty = run(module, '', { energy: 37, temperature: 0.5 });
  const initial = snapshot(empty);
  assert.equal(initial.metrics[4], 37);
  assert.deepEqual(initial.telemetry.slice(0, 8), [0, 0, 0, 0.1, 0, 1, NaN, NaN]);
  empty.step_sim(100);
  assert.deepEqual(snapshot(empty), initial);

  const halted = run(module, '+', { energy: 1 });
  halted.step_sim(100);
  const terminal = snapshot(halted);
  assert.equal(terminal.telemetry[5], 2);
  assert.equal(terminal.telemetry[11], 1);
  halted.step_sim(100);
  assert.deepEqual(snapshot(halted), terminal);

  const program = '?'.repeat(200);
  const gated = run(module, program, { gate: true });
  const ungated = run(module, program);
  const replay = run(module, program, { gate: true });
  for (const wasm of [gated, ungated, replay]) wasm.step_sim(180);
  const result = snapshot(gated);
  assert.deepEqual(result, snapshot(replay));
  const [attempted, accepted, rejected, , , , rate] = result.telemetry;
  assert.ok(rejected > 0);
  assert.equal(attempted, accepted + rejected);
  assert.equal(rate, accepted / attempted);
  const open = snapshot(ungated).telemetry;
  assert.ok(open[0] > 0);
  assert.equal(open[2], 0);
  assert.equal(open[6], 1);

  const controller = run(module, '{', { temperature: 0.1 });
  controller.set_pid_params(1, -0.1, 0, true);
  assert.ok(snapshot(controller).telemetry[10] < 0);
  controller.set_variance_shaping(0.4, true);
  assert.equal(snapshot(controller).telemetry[10], 0);
  controller.step_sim(250);
  assert.equal(snapshot(controller).telemetry[4], 200);
  console.log(path, 'runtime telemetry, seed zero, gates and halt passed');
}
