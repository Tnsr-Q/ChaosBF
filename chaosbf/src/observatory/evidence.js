"use strict";

// Match counterfactual.summarize: NumPy default_rng(1781), choice with replacement.
// State and increment from np.random.PCG64(1781).state["state"]. NumPy uses the
// low 32 bits first, then the high half, with rejection for non-power-of-two sizes.
function pairedInterval(deltas, draws) {
  let state = 322423282643021404404389817982361779937n;
  const increment = 103802310453712041898917095853586466385n;
  let high = null;
  function next32() {
    if (high !== null) {
      const value = high;
      high = null;
      return value;
    }
    state = BigInt.asUintN(128, state * 47026247687942121848144207491837523525n + increment);
    const bits = BigInt.asUintN(64, state ^ (state >> 64n));
    const rotation = state >> 122n;
    const word = BigInt.asUintN(64, (bits >> rotation) | (bits << (64n - rotation)));
    high = Number(word >> 32n);
    return Number(word & 0xffffffffn);
  }
  const size = deltas.length;
  const range = 2 ** 32;
  const threshold = range % size;
  const means = new Float64Array(draws);
  for (let i = 0; i < draws; i++) {
    let sum = 0;
    for (let j = 0; j < size; j++) {
      let product;
      do { product = next32() * size; } while (product % range < threshold);
      sum += deltas[Math.floor(product / range)];
    }
    means[i] = sum / size;
  }
  means.sort();
  return [0.025, 0.975].map((fraction) => {
    const at = fraction * (draws - 1), left = Math.floor(at);
    return means[left] + (at - left) * (means[left + 1] - means[left]);
  });
}

function checkSummary({pairs, summary, protocol}) {
  const differences = pairs.map((pair) => pair.delta);
  const interval = pairedInterval(differences, protocol.draws);
  const sorted = differences.slice().sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  const stats = {
    wins: differences.filter((d) => d > 0).length,
    ties: differences.filter((d) => d === 0).length,
    losses: differences.filter((d) => d < 0).length,
    mean: differences.reduce((a, b) => a + b, 0) / differences.length,
    median: (sorted[middle] + sorted[(sorted.length - 1) - middle]) / 2,
    interval,
  };
  // NumPy can sum in a different order.
  const near = (a, b) => Number.isFinite(b) && Math.abs(a - b) < 1e-12 * Math.max(1, Math.abs(a));
  requireData(summary?.pairs === pairs.length && summary.wins === stats.wins && summary.ties === stats.ties
    && summary.losses === stats.losses && summary.vm_ticks === pairs.reduce((n, p) => n + p.vm_ticks, 0)
    && near(stats.mean, summary.mean_delta) && near(stats.median, summary.median_delta)
    && Array.isArray(summary.mean_delta_interval) && summary.mean_delta_interval.length === 2
    && interval.every((x, i) => near(x, summary.mean_delta_interval[i])), "Inconsistent paired summary.");
  return stats;
}

function checkMember(member, seed, event, protocol, runId, vm) {
  const {path, ticks, halt_reason: reason} = member;
  requireData(Array.isArray(path) && Number.isSafeInteger(ticks) && ticks >= 0 && ticks <= protocol.steps
    && path.length === Math.ceil(ticks / protocol.stride) + 1, "Invalid path length.");
  const first = path[0], last = path.at(-1);
  requireData(first.genome === event.genome && first.family === event.family && first.step_cap === protocol.steps
    && first.stats.energy === protocol.energy && first.stats.temperature === protocol.temperature
    && first.stats.info_per_energy === 0 && first.output === "", "Invalid initial VM state.");
  const size = first.initial_tape?.length;
  requireData(size === vm.tape_size && first.initial_tape.fill === 0 && first.pointer === 0
    && first.bytes_emitted === 0 && first.tape_changes === undefined, "Invalid initial tape or output.");
  const tape = new Map();
  for (const [i, row] of path.entries()) {
    const s = row.stats;
    requireData(row.version === 1 && row.run === runId && row.evaluation_id === event.evaluation_id
      && row.seed === seed && s.seed === seed && row.tick === Math.min(i * protocol.stride, ticks)
      && s.steps === row.tick && row.halt_reason === (row === last ? reason : null)
      && s.fitness_version === protocol.contract.fitness_version && s.cost_policy === protocol.contract.cost_policy
      && s.use_metropolis === protocol.contract.vm_options.use_metropolis
      && typeof row.genome === "string" && (row === last || row.genome.length > 0)
      && Number.isFinite(s.energy) && (row === last || s.energy > 0)
      && Number.isFinite(s.temperature) && Number.isFinite(s.entropy) && s.free_energy === s.energy - s.temperature * s.entropy
      && Number.isFinite(s.info_per_energy) && Number.isFinite(s.dK_dt_ema)
      && typeof row.output === "string" && s.output_length === row.output.length
      && Number.isSafeInteger(row.bytes_emitted) && row.bytes_emitted >= s.output_length,
    "Invalid seed, tick or measurement in VM path.");
    requireData(Number.isSafeInteger(row.pointer) && row.pointer >= 0 && row.pointer < size
      && !/[^\x00-\xff]/.test(row.output), "Invalid tape pointer or output byte.");
    if (i) {
      const prior = path[i - 1], elapsed = row.tick - prior.tick;
      const emitted = row.bytes_emitted - prior.bytes_emitted;
      // Only '.' emits a byte and '%' clears the entire buffer.
      const appended = row.output.length === prior.output.length + emitted && row.output.startsWith(prior.output);
      const cleared = emitted < elapsed && row.output.length <= emitted;
      requireData(emitted >= 0 && emitted <= elapsed && (appended || cleared), "Impossible output history.");
      const changes = row.tape_changes;
      requireData(Array.isArray(changes) && changes.length <= elapsed - emitted, "Invalid tape changes.");
      let previous = -1;
      for (const entry of changes) {
        requireData(Array.isArray(entry) && entry.length === 2, "Invalid tape changes.");
        const [address, value] = entry;
        requireData(Number.isSafeInteger(address) && address > previous && address < size
          && Number.isInteger(value) && value >= 0 && value <= 255
          && (tape.get(address) ?? 0) !== value, "Invalid tape changes.");
        previous = address;
        if (value) tape.set(address, value);
        else tape.delete(address);
      }
    }
    // The v1 denominator uses the energy at the previous 100-tick boundary.
    // A custom recording stride may skip that boundary entirely.
    const start = row.tick ? Math.floor((row.tick - 1) / 100) * 100 : 0;
    if (start % protocol.stride === 0) {
      const spent = Math.abs(path[start / protocol.stride].stats.energy - s.energy);
      requireData(s.info_per_energy === s.dK_dt_ema / Math.max(1, spent / 100), "Invalid path score.");
    }
  }
  const expected = last.stats.energy <= 0 ? "energy_exhausted" : last.genome === "" ? "empty_genome" : "step_cap";
  requireData(member.fitness === last.stats.info_per_energy && reason === expected
    && (reason !== "step_cap" || ticks === protocol.steps), "Inconsistent VM endpoint.");
  return tape;
}

function editsBetween(before, after) {
  const edits = [];
  const a = Array.from(before), b = Array.from(after);
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    if (a[i] !== b[i]) edits.push({position: i + 1, from: a[i], to: b[i]});
  }
  return edits;
}

// Both contracts have a fixed set of scalar fields and one flat options object.
// JSON object key order is immaterial.
function supportedContract(c, run) {
  return c?.fitness_version === 1 && c.feature_version === 1 && c.model === null
    && c.cost_policy === run.cost_policy && c.vm_options?.use_metropolis === run.use_metropolis
    && c.vm_options.use_pid === true && c.vm_options.use_variance_shaping === true
    && c.vm_options.grammar_aware === true && Object.keys(c).length === 5
    && Object.keys(c.vm_options).length === 4;
}

function checkExperiment(pack) {
  const {recording: source, protocol, edge, discovery, pairs} = pack;
  const {run, archive} = source;
  const contract = archive.contract;
  requireData(pack.kind === "chaosbf_counterfactual" && pack.schema_version === 1
    && /^[0-9a-f]{64}$/.test(pack.recording_sha256) && /^[0-9a-f]{64}$/.test(source.provenance?.source_sha256)
    && (source.provenance.revision === null || /^([0-9a-f]{40}|[0-9a-f]{64})$/.test(source.provenance.revision))
    && Array.isArray(pairs) && pairs.length > 0 && protocol.pair_count === pairs.length
    && Number.isSafeInteger(protocol.first_seed) && protocol.first_seed >= 0
    && Number.isSafeInteger(protocol.stride) && protocol.stride > 0
    && protocol.draws === 20000 && protocol.bootstrap_seed === 1781 && protocol.confidence === 0.95
    && protocol.interval_method === "paired_percentile_mean" && protocol.delta === "child_minus_parent"
    && protocol.steps === run.steps && protocol.energy === run.energy && protocol.temperature === run.temperature
    && [1, 2, 3].includes(run.cost_policy) && typeof run.use_metropolis === "boolean"
    && supportedContract(contract, run) && supportedContract(protocol.contract, run),
  "Unsupported paired replay protocol.");
  const parent = archive.evaluations[edge.parent_id], child = archive.evaluations[edge.child_id];
  requireData(parent && child && child.evaluation_id === edge.child_id && child.parent_id === edge.parent_id
    && parent.genome === edge.parent_genome && child.genome === edge.child_genome
    && edge.family === child.family && edge.position_base === 1, "Invalid lineage edge.");
  const edits = editsBetween(parent.genome, child.genome);
  requireData(edge.edit_kind === (["unchanged", "single"][edits.length] || "multiple")
    && Array.isArray(edge.edits) && edits.length === edge.edits.length
    && edits.every(({position, from, to}, i) => edge.edits[i].position === position
      && edge.edits[i].from === from && edge.edits[i].to === to), "Invalid opcode changes.");

  const runId = pack.recording_sha256 + "/" + edge.child_id;
  for (const [index, pair] of [discovery, ...pairs].entries()) {
    requireData(Number.isSafeInteger(pair.seed) && (index === 0 ? pair.seed === run.seed
      : pair.seed === protocol.first_seed + (index - 1) && pair.seed !== run.seed), "Invalid paired seed.");
    for (const event of [parent, child]) {
      const member = event === parent ? pair.parent : pair.child;
      const vm = source.observations[event.evaluation_id].vm;
      const tape = checkMember(member, pair.seed, event, protocol, runId, vm);
      if (index === 0) {
        const last = member.path.at(-1), s = last.stats;
        requireData(event.fitness === member.fitness && event.vm_ticks === member.ticks
          && vm.energy === s.energy && vm.code === last.genome && vm.pointer === last.pointer
          && vm.temperature === s.temperature && vm.entropy === s.entropy && vm.complexity_ema === s.dK_dt_ema
          && vm.branch_hits === s.branch_hits && vm.branch_trials === s.branch_trials
          && vm.copies_banked === s.replications && vm.tape.length === tape.size
          && vm.tape.every(([address, value]) => tape.get(address) === value),
        "Discovery differs from the archive.");
      }
    }
    requireData(pair.delta === pair.child.fitness - pair.parent.fitness
      && pair.vm_ticks === pair.parent.ticks + pair.child.ticks, "Inconsistent pair result.");
  }
  return checkSummary(pack);
}
