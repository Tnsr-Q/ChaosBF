import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const fixture = readFileSync('../chaosbf/tests/fixtures/window_entropy.csv', 'utf8')
  .trim().split(/\r?\n/).filter(line => line.startsWith('3,'))
  .map(line => line.replace('","', 'comma').split(',').map(Number));
assert.equal(fixture.length, 2);

function initialize(wasm, code, { width = 2, seed = 0n, temperature = 1 } = {}) {
  const bytes = new TextEncoder().encode(code);
  const ptr = wasm.get_code_input_ptr();
  new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
  wasm.init_sim(seed, width, 1, ptr, bytes.length, 200, temperature);
}

function ledger(wasm) {
  const ptr = wasm.get_write_ledger_v1_ptr();
  return [...new Float64Array(wasm.memory.buffer, ptr, 7)];
}

function energy(wasm) {
  const ptr = wasm.get_metrics_ptr();
  return new Float32Array(wasm.memory.buffer, ptr, 20)[1];
}

function close(actual, expected) {
  const delta = actual - expected;
  assert.ok(Math.abs(delta) <= 1e-5, `${actual} vs ${expected}`);
  return delta;
}

function verifyInverse(wasm, program) {
  initialize(wasm, program);
  assert.equal(wasm.set_cost_policy(3), 1);
  for (const invalid of [-1, 1, 2, 3.1, Infinity, NaN]) {
    assert.equal(wasm.set_cost_policy(invalid), 0);
  }
  for (const [, step, , base, deltaH, adjustment, , residual, expectedEnergy] of fixture) {
    const start = energy(wasm);
    wasm.step_sim(1);
    const [mode, count, , , h0, h1, applied] = ledger(wasm);
    assert.equal(count, step, 'missing write');
    assert.equal(mode, 3);
    assert.equal(wasm.set_cost_policy(0), 0);
    const actual = energy(wasm);
    console.log('window fixture', {
      step, energy: actual,
      deltaHError: close(h1 - h0, deltaH),
      adjustmentError: close(applied, adjustment),
      residualError: close(actual - start - base - applied, residual),
      energyError: close(actual, expectedEnergy),
    });
  }
  assert.deepEqual(ledger(wasm), [3, 2, 0.5, 1, 1, 0, -1]);
}

// Compute the reference directly from the observed tape, independently of Rust.
function bits(tape, pointer) {
  const window = tape.slice(Math.max(0, pointer - 8), pointer + 9);
  let h = 0;
  for (const value of new Set(window)) {
    const p = window.filter(x => x === value).length / window.length;
    h -= p * Math.log2(p);
  }
  return h;
}

function checkWrite(wasm, code, width, seed, expectedByte, pointer = 0, temperature = 1) {
  initialize(wasm, code, { width, seed, temperature });
  assert.equal(wasm.set_cost_policy(3), 1);
  wasm.step_sim(code.length - 1);
  const tape = () => new Uint8Array(wasm.memory.buffer, wasm.get_mem_ptr(), width).slice();
  const initial = tape();
  const previous = ledger(wasm);
  const currentTemp = new Float32Array(wasm.memory.buffer, wasm.get_metrics_ptr(), 20)[2];
  wasm.step_sim(1);
  const final = tape();
  const [mode, count, credit, debit, before, after, applied] = ledger(wasm);
  assert.equal(mode, 3);
  assert.equal(count, previous[1] + 1);
  assert.equal(final[pointer], expectedByte);
  const h0 = bits(initial, pointer);
  const h1 = bits(final, pointer);
  const adjustment = Math.min(0.5, currentTemp * (h1 - h0));
  close(credit - debit - previous[2] + previous[3], adjustment);
  console.log('controlled write', {
    code, width, pointer, temperature: currentTemp,
    beforeError: close(before, h0), afterError: close(after, h1),
    adjustmentError: close(applied, adjustment),
  });
}

// Reuse one direct WASM instance. The browser worker creates a new one on reset.
function checkRewindBoundaries(module) {
  const wasm = new WebAssembly.Instance(module).exports;
  initialize(wasm, '+,');
  assert.equal(wasm.set_cost_policy(3), 1);
  wasm.repro_init(1000, false);
  wasm.step_sim(1);
  wasm.repro_snapshot();
  assert.equal(wasm.repro_snapshot_count(), 1);
  const first = ledger(wasm);
  wasm.step_sim(1);
  const second = ledger(wasm);
  const secondEnergy = energy(wasm);
  assert.equal(wasm.repro_rewind(1), 1);
  assert.deepEqual(ledger(wasm), first);
  wasm.step_sim(1);
  assert.equal(energy(wasm), secondEnergy);
  assert.deepEqual(ledger(wasm), second, 'rewind must execute comma again');
  assert.equal(new Uint8Array(wasm.memory.buffer, wasm.get_mem_ptr(), 2)[0], 0);

  initialize(wasm, '..');
  wasm.step_sim(1);
  assert.equal(wasm.repro_snapshot_count(), 0, 'reset must discard old snapshots');
  assert.equal(wasm.repro_rewind(1), 0, 'a previous run cannot restore policy 3');
  assert.deepEqual(ledger(wasm), [0, 0, 0, 0, 0, 0, 0]);
  wasm.repro_snapshot();
  assert.equal(wasm.repro_snapshot_count(), 1, 'snapshot configuration survives reset');
}

export function checkEntropy(module) {
  checkRewindBoundaries(module);
  const wasm = new WebAssembly.Instance(module).exports;
  assert.equal(wasm.set_cost_policy(3), 0);
  verifyInverse(wasm, '+,');
  initialize(wasm, '+,');
  assert.deepEqual(ledger(wasm), [0, 0, 0, 0, 0, 0, 0]);
  for (const expected of [198, 197]) {
    wasm.step_sim(1);
    assert.equal(energy(wasm), expected);
  }
  // Dot costs the same as comma but omits the write entirely.
  assert.throws(() => verifyInverse(wasm, '+.'), /missing write/);
  console.log('negative control detected omitted comma write');
  checkWrite(wasm, '+', 1, 0n, 1);
  checkWrite(wasm, ',', 2, 0n, 0);
  checkWrite(wasm, '{', 2, 0n, 1);
  checkWrite(wasm, '+{', 2, 0n, 0);
  checkWrite(wasm, '-', 20, 0n, 255, 0, 0.25);
  checkWrite(wasm, '>>>>>>>>>+', 20, 0n, 1, 9);
  checkWrite(wasm, '<+', 20, 0n, 1, 19);
  checkWrite(wasm, '^+', 2, 0n, 1, 0, 0.25);
  checkWrite(wasm, '+,', 2, 0n, 0, 0, 2);
  checkWrite(wasm, '-+', 2, 0n, 0);
  initialize(wasm, '+.:;{', { seed: 3n });
  assert.equal(wasm.set_cost_policy(3), 1);
  wasm.step_sim(1);
  const initial = ledger(wasm);
  wasm.step_sim(4);
  const metrics = new Float32Array(wasm.memory.buffer, wasm.get_metrics_ptr(), 20);
  close(metrics[3], Math.LN2);
  assert.equal(metrics[5], 0);
  assert.deepEqual(ledger(wasm), initial);
  assert.equal(new Uint8Array(wasm.memory.buffer, wasm.get_mem_ptr(), 2)[0], 1);
}

// Exercise the real worker message handler with a deterministic, single-batch timer.
export async function checkWorker(bytes) {
  const frames = [];
  let batch;
  let onState;
  const self = {
    postMessage(message) {
      if (message.type === 'frame') frames.push(message);
      if (message.type === 'state' && message.state !== 'initializing') onState(message);
    },
  };
  runInNewContext(readFileSync('www/worker.js', 'utf8'), {
    self, WebAssembly, TextEncoder, performance,
    fetch: async () => ({ ok: true, arrayBuffer: async () => bytes }),
    setTimeout(callback) { batch = callback; },
    clearTimeout() { batch = undefined; },
  });
  let generation = 0;
  function reset(costPolicy) {
    const payload = { width: 2, height: 1, code: '+,', e0: 200, t0: 1, seed: 0,
      ticksPerFrame: 2, costPolicy };
    return new Promise(resolve => {
      onState = resolve;
      self.onmessage({ data: { type: 'reset', generation: ++generation, payload } });
    });
  }
  for (const policy of [3, undefined, 3]) {
    assert.equal((await reset(policy)).state, 'ready');
    const initial = frames.at(-1).writeLedger;
    assert.equal(initial.policy, policy ?? 0);
    assert.equal(initial.writes, 0);
    assert.equal(initial.credit, 0);
    assert.equal(initial.debit, 0);
    self.onmessage({ data: { type: 'start', generation } });
    batch();
    assert.equal(frames.at(-1).metrics.e, policy === 3 ? 196.5 : 197);
    assert.equal(frames.at(-1).writeLedger.writes, 2);
  }
  for (const invalid of [null, '3', 2, 3.1]) {
    assert.equal((await reset(invalid)).state, 'error');
  }
  console.log('worker seed zero, policy selection, invalid modes and reset passed');
}
