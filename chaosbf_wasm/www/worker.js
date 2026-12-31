let generation = 0;
let state = 'initializing';
let modulePromise;
let wasm;
let timer;
let ticksPerFrame = 100;
let lastBatchTime;

function cancelLoop() {
  clearTimeout(timer);
  timer = undefined;
}

function publishState(next, reason) {
  state = next;
  self.postMessage({ type: 'state', generation, state, reason });
}

function fail(error) {
  cancelLoop();
  publishState('error', error.message);
}

function loadModule() {
  modulePromise ??= fetch('./chaosbf_wasm.wasm').then(async response => {
    if (!response.ok) throw new Error('Could not load the simulation module');
    return WebAssembly.compile(await response.arrayBuffer());
  }).catch(error => {
    modulePromise = undefined;
    throw error;
  });
  return modulePromise;
}

async function reset(config, id) {
  cancelLoop();
  generation = id;
  wasm = undefined;
  ticksPerFrame = config.ticksPerFrame;
  publishState('initializing');
  try {
    const module = await loadModule();
    if (id !== generation) return;

    const { width, height, e0, t0, costPolicy = 0 } = config;
    if (!Number.isInteger(width) || !Number.isInteger(height) ||
        width < 1 || height < 1 || width * height > 65536) {
      throw new Error('Tape must contain between 1 and 65,536 cells');
    }
    if (!Number.isFinite(Math.fround(e0)) || e0 < 0 ||
        !Number.isFinite(t0) || t0 < 0 || t0 > 2) {
      throw new Error('Enter nonnegative energy and a temperature from 0 to 2');
    }
    const seed = BigInt(config.seed === '' ? Date.now() : config.seed);
    if (seed < 0n || seed > 0xffffffffffffffffn) throw new Error('Seed is outside the unsigned 64-bit range');

    wasm = new WebAssembly.Instance(module).exports;
    if (wasm.telemetry_version?.() !== 1) throw new Error('Simulation module requires telemetry version 1');
    const code = new TextEncoder().encode(config.code).subarray(0, 4096);
    const codePtr = wasm.get_code_input_ptr();
    new Uint8Array(wasm.memory.buffer, codePtr, code.length).set(code);
    wasm.init_sim(seed, width, height, codePtr, code.length, e0, t0);
    if (!Number.isInteger(costPolicy) || !wasm.set_cost_policy(costPolicy)) {
      throw new Error('Cost policy must be 0 (legacy) or 3 (window entropy)');
    }
    if (wasm.self_check() !== 1) throw new Error('Simulation self-check failed');
    publishFrame();
    if (state !== 'halted') publishState('ready');
  } catch (error) {
    if (id === generation) fail(error);
  }
}

function publishFrame(previousStep, elapsed) {
  const metricsPtr = wasm.get_metrics_ptr();
  const telemetryPtr = wasm.get_telemetry_v1_ptr();
  const ledgerPtr = wasm.get_write_ledger_v1_ptr();
  const tapePtr = wasm.get_mem_ptr();
  const tapeLength = wasm.get_mem_len();
  // Read views only after all WASM calls, which can invalidate the old buffer.
  const buffer = wasm.memory.buffer;
  const legacy = new Float32Array(buffer, metricsPtr, 20);
  const telemetry = new Float64Array(buffer, telemetryPtr, 12);
  const [policy, writes, credit, debit, beforeBits, afterBits, adjustment] =
    new Float64Array(buffer, ledgerPtr, 7);
  const writeLedger = { policy, writes, credit, debit, beforeBits, afterBits, adjustment };
  const frame = new Uint8Array(buffer, tapePtr, tapeLength).slice();
  const [attempted, accepted, rejected, radius, samples, halt, acceptance, branchRate,
    , , , step] = telemetry;
  const metrics = {
    step, e: legacy[1], t: legacy[2], s: legacy[3], f: legacy[4],
    mutations: legacy[6], replications: legacy[7], crossovers: legacy[8],
    learns: legacy[9], bank: legacy[15], attempted, accepted, rejected, radius,
    samples, acceptance, branchRate,
    ticksPerSecond: elapsed > 0 ? (step - previousStep) * 1000 / elapsed : null,
  };
  self.postMessage({ type: 'frame', generation, frame, metrics, writeLedger }, [frame.buffer]);
  if (halt) {
    cancelLoop();
    publishState('halted', halt === 1 ? 'Empty program' : 'Energy exhausted');
  }
  return step;
}

function schedule(id, previousStep) {
  timer = setTimeout(() => {
    timer = undefined;
    if (id !== generation || state !== 'running') return;
    try {
      const now = performance.now();
      wasm.step_sim(ticksPerFrame);
      const step = publishFrame(previousStep, now - lastBatchTime);
      lastBatchTime = now;
      if (state === 'running') schedule(id, step);
    } catch (error) {
      fail(error);
    }
  }, 16);
}

self.onmessage = ({ data }) => {
  const { type, payload, generation: id } = data;
  if (type === 'reset' && id > generation) {
    void reset(payload, id);
    return;
  }
  if (id !== generation) return;

  if (type === 'start' && (state === 'ready' || state === 'paused')) {
    try {
      const ptr = wasm.get_telemetry_v1_ptr();
      const step = new Float64Array(wasm.memory.buffer, ptr, 12)[11];
      lastBatchTime = performance.now();
      publishState('running');
      schedule(id, step);
    } catch (error) {
      fail(error);
    }
  } else if (type === 'pause' && state === 'running') {
    cancelLoop();
    publishState('paused');
  } else if (type === 'speed') {
    ticksPerFrame = payload;
  }
};
