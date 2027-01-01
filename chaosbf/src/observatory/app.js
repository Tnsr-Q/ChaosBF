"use strict";

const byId = (name) => document.getElementById(name);
const plot = byId("plot");
const ctx = plot.getContext("2d");
const slider = byId("timeline");
const number = new Intl.NumberFormat("en-US");
const palette = ["#76e0ca", "#f4bc79", "#a5b1ff", "#f397ba", "#a9d984", "#84d4ff"];
const tapePageSize = 32;

let recording, recordingText, events, observations, finalIds, finalCells, families, positions, bestThrough;
let shown, selected, tapePage, visible, view = "lineage", playing = false;
let frame, playback, scale = 1, panX = 0, panY = 0, points = [], framePending = false;

function requireData(condition, message) {
  if (!condition) throw new Error(message);
}

function parseRecording(value) {
  requireData(value?.kind === "chaosbf_lineage" && value.schema_version === 1, "Unsupported recording format.");
  const archive = value.archive;
  const list = archive?.evaluations;
  const saved = value.observations;
  const run = value.run;
  requireData(archive?.schema_version === 3 && archive.runner === "zoom_grid"
    && Array.isArray(list) && list.length > 0 && Array.isArray(saved) && saved.length === list.length
    && Array.isArray(archive.leaves) && Array.isArray(run?.founders) && run.founders.length > 0
    && Number.isSafeInteger(run.seed) && run.seed >= 0 && Number.isSafeInteger(run.offspring)
    && run.offspring >= 0 && Number.isSafeInteger(run.steps) && run.steps >= 0
    && Number.isFinite(run.energy) && run.energy > 0 && Number.isFinite(run.temperature) && run.temperature > 0
    && archive.config?.seed === run.seed && archive.config.steps_per_eval === run.steps
    && list.length === run.founders.length + run.offspring, "Recording has an invalid archive or event count.");
  let ticks = 0;
  list.forEach((event, id) => {
    const parent = event.parent_id;
    requireData(event.evaluation_id === id && typeof event.genome === "string"
      && typeof event.emitter === "string" && event.vm_ticks <= run.steps
      && event.initial_energy === run.energy && event.initial_temperature === run.temperature
      && Number.isFinite(event.fitness) && Number.isSafeInteger(event.vm_ticks) && event.vm_ticks >= 0
      && (id < run.founders.length
        ? parent === null && event.family === id && event.genome === run.founders[id]
        : Number.isSafeInteger(parent) && parent >= 0 && parent < id && event.family === list[parent].family),
    "Invalid evaluation or ancestry.");
    const observation = saved[id];
    requireData(observation?.evaluation_id === id && typeof observation.champion_on_admission === "boolean",
      "Invalid admission observation.");
    const vm = observation.vm;
    requireData(vm && Number.isInteger(vm.tape_size) && vm.tape_size > 0 && typeof vm.code === "string"
      && Number.isInteger(vm.pointer) && vm.pointer >= 0 && vm.pointer < vm.tape_size && Array.isArray(vm.tape)
      && Number.isInteger(vm.copies_banked) && vm.copies_banked >= 0 && vm.copies_banked <= event.vm_ticks
      && Number.isInteger(vm.branch_trials) && Number.isInteger(vm.branch_hits) && vm.branch_hits >= 0
      && vm.branch_trials >= vm.branch_hits && vm.branch_trials <= event.vm_ticks, "Invalid final VM observation.");
    requireData(Number.isFinite(vm.energy) && Number.isFinite(vm.energy_window_used)
      && vm.energy_window_used >= 0 && Number.isSafeInteger(vm.energy_window_ticks) && vm.energy_window_ticks > 0
      && event.fitness === vm.complexity_ema / Math.max(1, vm.energy_window_used / vm.energy_window_ticks),
    "Invalid recorded score.");
    let previous = -1;
    for (const [address, byte] of vm.tape) {
      requireData(Number.isInteger(address) && address > previous && address < vm.tape_size
        && Number.isInteger(byte) && byte > 0 && byte <= 255, "Invalid sparse tape.");
      previous = address;
    }
    ticks += event.vm_ticks;
  });
  requireData(archive.stats?.vm_ticks === ticks && archive.stats.evaluations === list.length,
    "Recorded statistics disagree with the events.");
  const membership = new Set();
  for (const leaf of archive.leaves) {
    requireData(Array.isArray(leaf.evaluation_ids) && leaf.evaluation_ids.length,
      "Invalid final cell membership.");
    let best = null;
    for (const id of leaf.evaluation_ids) {
      requireData(Number.isInteger(id) && list[id] && !membership.has(id), "Invalid final cell evaluation.");
      membership.add(id);
      if (best === null || list[id].fitness > list[best].fitness
          || (list[id].fitness === list[best].fitness && id < best)) best = id;
    }
    requireData(leaf.champion_id === best, "Invalid final champion.");
  }
  requireData(membership.size === list.length, "Missing final cell evaluations.");
  return value;
}

function arrange(list, roots) {
  const children = list.map(() => []);
  for (const event of list) if (event.parent_id !== null) children[event.parent_id].push(event.evaluation_id);
  const counts = roots.map(() => 0);
  list.forEach((event) => counts[event.family]++);
  let angle = -Math.PI / 2;
  const layout = [];
  for (const root of roots) {
    const family = root.evaluation_id;
    const sweep = (0.5 / roots.length + 0.5 * counts[family] / list.length) * 2 * Math.PI;
    const stack = [family];
    const order = [];
    while (stack.length) {
      const id = stack.pop();
      order.push(id);
      for (let index = children[id].length - 1; index >= 0; index--) stack.push(children[id][index]);
    }
    order.forEach((id, index) => {
      const theta = angle + sweep * (0.08 + 0.84 * (index + 0.5) / order.length);
      const out = 0.12 + 0.86 * (id / Math.max(1, list.length - 1)) ** 0.74;
      layout[id] = [Math.cos(theta) * out, Math.sin(theta) * out];
    });
    angle += sweep;
  }
  return layout;
}

function familyColor(id) {
  return palette[id % palette.length];
}

function install(raw) {
  const next = readRecording(raw);
  pause();
  pausePair();
  recording = next.source;
  recordingText = next.raw;
  events = recording.archive.evaluations;
  observations = recording.observations;
  families = events.filter((event) => event.parent_id === null);
  finalCells = Array(events.length);
  for (const leaf of recording.archive.leaves) {
    for (const id of leaf.evaluation_ids) finalCells[id] = leaf;
  }
  finalIds = new Set(recording.archive.leaves.map((leaf) => leaf.champion_id));
  visible = new Set(families.map((event) => event.family));
  positions = arrange(events, families);
  let best = 0;
  bestThrough = events.map((event) => {
    if (event.fitness > events[best].fitness) best = event.evaluation_id;
    return best;
  });

  byId("total").textContent = number.format(events.length);
  byId("families").textContent = number.format(families.length);
  byId("ticks").textContent = number.format(events.reduce((sum, event) => sum + event.vm_ticks, 0));
  byId("champions").textContent = number.format(finalIds.size);
  byId("seed").textContent = number.format(recording.run.seed);
  const proof = recording.provenance || {};
  byId("provenance").textContent = [
    `Revision ${proof.revision || "unavailable"}`,
    `Source fingerprint ${proof.source_sha256 || "unavailable"}`,
    `VM mutation gate ${recording.run.use_metropolis === true ? "on" : "off"}`,
  ].join(" · ");

  const filters = byId("family-filter");
  filters.replaceChildren();
  for (const root of families) {
    const button = document.createElement("button");
    button.dataset.family = root.family;
    button.setAttribute("aria-pressed", "true");
    const dot = document.createElement("span");
    dot.className = "swatch";
    dot.style.setProperty("--family", familyColor(root.family));
    dot.setAttribute("aria-hidden", "true");
    button.append(dot, `Family ${root.family + 1}`);
    button.addEventListener("click", () => {
      if (!visible.delete(root.family)) visible.add(root.family);
      button.setAttribute("aria-pressed", String(visible.has(root.family)));
      redraw();
    });
    filters.append(button);
  }
  slider.max = events.length;
  resetPlot();
  installReplay(next.replay);
  seek(events.length - 1);
}

function seek(id) {
  shown = Math.max(0, Math.min(events.length - 1, id));
  slider.value = shown + 1;
  slider.setAttribute("aria-valuetext", `Event ${shown + 1} of ${events.length}`);
  byId("cursor").textContent = `${number.format(shown + 1)} / ${number.format(events.length)}`;
  byId("first").disabled = byId("previous").disabled = shown === 0;
  byId("last").disabled = byId("next").disabled = shown === events.length - 1;
  selectEvent(shown);
}

function appendDiff(target, text, other, tag) {
  target.replaceChildren();
  if (other === null) {
    target.textContent = text || "(empty)";
    return;
  }
  let pending = "", changed = false;
  const flush = () => {
    if (!pending) return;
    if (changed) {
      const mark = document.createElement(tag);
      mark.textContent = pending;
      target.append(mark);
    } else {
      target.append(document.createTextNode(pending));
    }
    pending = "";
  };
  const source = Array.from(text), reference = Array.from(other);
  for (let index = 0; index < source.length; index++) {
    const differs = source[index] !== reference[index];
    if (differs !== changed) flush();
    changed = differs;
    pending += source[index];
  }
  flush();
  if (!text) target.textContent = "(empty)";
}

function selectEvent(id) {
  selected = id;
  const event = events[id];
  const observation = observations[id];
  const vm = observation.vm;
  const parent = event.parent_id;
  byId("event-heading").textContent = `#${id} · Family ${event.family + 1}`;
  byId("event-state").textContent = [
    parent === null ? "Founder" : event.emitter.replaceAll("_", " "),
    observation.champion_on_admission ? "Champion on admission" : "Did not win on admission",
    finalIds.has(id) ? "Final occupant" : null,
  ].filter(Boolean).join(" · ");
  byId("fitness").textContent = event.fitness.toPrecision(5);
  byId("event-ticks").textContent = number.format(event.vm_ticks);
  byId("copies").textContent = number.format(vm.copies_banked);
  byId("branches").textContent = vm.branch_trials ? `${vm.branch_hits} / ${vm.branch_trials}` : "Unavailable";
  byId("compare").hidden = !replay || parent === null;
  byId("parent").disabled = parent === null;
  byId("parent-detail").textContent = parent === null ? "No archive parent" : `Selected parent #${parent}`;

  const previousSource = parent === null ? null : events[parent].genome;
  const diffDetail = previousSource === null ? "Founder input"
    : previousSource === event.genome ? "Same input as selected parent" : "Parent above · evaluated input below";
  byId("diff-detail").textContent = diffDetail;
  byId("parent-source").hidden = previousSource === null || previousSource === event.genome;
  if (!byId("parent-source").hidden) appendDiff(byId("parent-source"), previousSource, event.genome, "del");
  appendDiff(byId("source"), event.genome, previousSource, "mark");
  byId("final-source").textContent = vm.code || "(empty)";
  tapePage = Math.floor(vm.pointer / tapePageSize);
  showTape();
  redraw();
}

function showTape() {
  const vm = observations[selected].vm;
  const start = tapePage * tapePageSize;
  const end = Math.min(vm.tape_size, start + tapePageSize);
  const bytes = new Map(vm.tape);
  byId("tape-label").textContent = `Addresses ${number.format(start)}–${number.format(end - 1)} · pointer ${number.format(vm.pointer)}`;
  const tape = byId("tape");
  tape.replaceChildren();
  for (let address = start; address < end; address++) {
    const byte = bytes.get(address) ?? 0;
    const cell = document.createElement("span");
    cell.className = "byte" + (byte ? " nonzero" : "") + (address === vm.pointer ? " pointer" : "");
    cell.textContent = byte.toString(16).padStart(2, "0").toUpperCase();
    cell.title = `Address ${address}, byte ${cell.textContent}${address === vm.pointer ? ", pointer" : ""}`;
    cell.setAttribute("aria-label", cell.title);
    tape.append(cell);
  }
  byId("tape-prev").disabled = start === 0;
  byId("tape-next").disabled = end >= vm.tape_size;
}

function redraw() {
  if (!framePending) {
    framePending = true;
    requestAnimationFrame(draw);
  }
}

function draw() {
  framePending = false;
  if (!events || !plot.clientWidth) return;
  const width = plot.clientWidth, height = plot.clientHeight;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  if (plot.width !== Math.round(width * ratio) || plot.height !== Math.round(height * ratio)) {
    plot.width = Math.round(width * ratio);
    plot.height = Math.round(height * ratio);
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const line = (x1, y1, x2, y2) => {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  };
  const dot = (x, y, radius) => {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
  };
  const transform = (x, y) => [(x - width / 2) * scale + width / 2 + panX,
    (y - height / 2) * scale + height / 2 + panY];
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillStyle = "#9eb0c6";
  ctx.strokeStyle = "#26364a";
  ctx.lineWidth = 1;
  let location;
  if (view === "lineage") {
    const radius = Math.min(width, height) * 0.45;
    const [cx, cy] = transform(width / 2, height / 2);
    for (const ring of [0.25, 0.5, 0.75, 1]) {
      dot(cx, cy, radius * ring * scale);
      ctx.stroke();
    }
    line(cx - radius * scale, cy, cx + radius * scale, cy);
    line(cx, cy - radius * scale, cx, cy + radius * scale);
    ctx.fillText("EVALUATION ORDER", 12, height - 13);
    location = (id) => transform(width / 2 + positions[id][0] * radius, height / 2 + positions[id][1] * radius);
  } else {
    const left = 58, right = width - 23, top = 54, bottom = height - 36;
    let min = Infinity, max = -Infinity;
    for (const event of events) {
      min = Math.min(min, event.fitness);
      max = Math.max(max, event.fitness);
    }
    if (min === max) { min -= 0.5; max += 0.5; }
    for (let index = 0; index <= 4; index++) {
      const y = bottom - (bottom - top) * index / 4;
      const [x1, sy] = transform(left, y);
      const [x2] = transform(right, y);
      line(x1, sy, x2, sy);
      if (sy > 26 && sy < height - 18) ctx.fillText((min + (max - min) * index / 4).toPrecision(3), 8, sy + 4);
    }
    ctx.fillText("FITNESS", 12, 25);
    ctx.fillText("EVALUATION ORDER →", left, height - 12);
    location = (id) => transform(left + (right - left) * id / Math.max(1, events.length - 1),
      bottom - (bottom - top) * (events[id].fitness - min) / (max - min));
  }

  points = [];
  for (let id = 0; id <= shown; id++) if (visible.has(events[id].family)) points[id] = location(id);
  ctx.lineWidth = 0.85;
  if (view === "lineage") {
    for (let id = 0; id <= shown; id++) {
      const parent = events[id].parent_id;
      if (!points[id] || parent === null || !points[parent]) continue;
      ctx.strokeStyle = familyColor(events[id].family) + "40";
      line(...points[parent], ...points[id]);
    }
    for (let id = selected; points[id] && events[id].parent_id !== null; id = events[id].parent_id) {
      const parent = events[id].parent_id;
      ctx.strokeStyle = "#d3f6efbb";
      ctx.lineWidth = 1.5;
      line(...points[parent], ...points[id]);
    }
  }

  for (let id = 0; id <= shown; id++) {
    if (!points[id]) continue;
    const [x, y] = points[id];
    if (x < -10 || x > width + 10 || y < -10 || y > height + 10) continue;
    const color = familyColor(events[id].family);
    const admitted = observations[id].champion_on_admission;
    ctx.fillStyle = color + (admitted ? "ff" : "a6");
    dot(x, y, admitted ? 2.4 : 1.55);
    ctx.fill();
    if (admitted) {
      ctx.strokeStyle = color + "99";
      ctx.lineWidth = 0.8;
      dot(x, y, 4.1);
      ctx.stroke();
    }
    if (finalIds.has(id)) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      ctx.moveTo(x, y - 6.3);
      ctx.lineTo(x + 6.3, y);
      ctx.lineTo(x, y + 6.3);
      ctx.lineTo(x - 6.3, y);
      ctx.closePath();
      ctx.stroke();
    }
  }
  if (points[selected]) {
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    dot(...points[selected], 9);
    ctx.stroke();
  }
}

function resetPlot() {
  scale = 1;
  panX = panY = 0;
  redraw();
}

function zoom(factor, x = plot.clientWidth / 2, y = plot.clientHeight / 2) {
  const next = Math.max(0.5, Math.min(10, scale * factor));
  const effect = next / scale;
  const dx = x - plot.clientWidth / 2, dy = y - plot.clientHeight / 2;
  panX = dx - (dx - panX) * effect;
  panY = dy - (dy - panY) * effect;
  scale = next;
  redraw();
}

function pause() {
  playing = false;
  cancelAnimationFrame(frame);
  byId("play").textContent = "Play";
}

function play() {
  if (playing) { pause(); return; }
  if (events.length < 2) return;
  if (shown === events.length - 1) seek(0);
  playing = true;
  playback = performance.now();
  byId("play").textContent = "Pause";
  const advance = (now) => {
    const interval = 1000 / Number(byId("speed").value);
    const elapsed = Math.floor((now - playback) / interval);
    if (elapsed > 0) {
      playback += elapsed * interval;
      seek(shown + elapsed);
    }
    if (shown === events.length - 1) pause();
    if (playing) frame = requestAnimationFrame(advance);
  };
  frame = requestAnimationFrame(advance);
}

function userSeek(index) {
  pause();
  seek(index);
}

function setView(next) {
  view = next;
  byId("lineage-view").setAttribute("aria-pressed", String(view === "lineage"));
  byId("fitness-view").setAttribute("aria-pressed", String(view === "fitness"));
  byId("plot-title").textContent = view === "lineage" ? "Archive lineage" : "Fitness by evaluation";
  resetPlot();
}

const pointers = new Map();
let dragged = false;
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
function inPlot(event) {
  const rect = plot.getBoundingClientRect();
  return {x: event.clientX - rect.left, y: event.clientY - rect.top};
}
plot.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  plot.setPointerCapture(event.pointerId);
  if (!pointers.size) dragged = false;
  pointers.set(event.pointerId, inPlot(event));
  if (pointers.size > 1) dragged = true;
});
plot.addEventListener("pointermove", (event) => {
  const old = pointers.get(event.pointerId);
  if (!old) return;
  const point = inPlot(event);
  if (pointers.size === 1) {
    if (!dragged && distance(point, old) < 4) return;
    dragged = true;
    panX += point.x - old.x;
    panY += point.y - old.y;
    redraw();
  } else if (pointers.size === 2) {
    const other = Array.from(pointers.entries()).find(([id]) => id !== event.pointerId)[1];
    const before = distance(old, other);
    if (before > 1) zoom(distance(point, other) / before, (point.x + other.x) / 2, (point.y + other.y) / 2);
    panX += (point.x - old.x) / 2;
    panY += (point.y - old.y) / 2;
    redraw();
  }
  pointers.set(event.pointerId, point);
});
plot.addEventListener("pointerup", (event) => {
  if (!pointers.delete(event.pointerId) || dragged) return;
  const hit = inPlot(event);
  let radius = event.pointerType === "touch" ? 19 : 12, nearest = null;
  points.forEach(([x, y], id) => {
    const distance = Math.hypot(x - hit.x, y - hit.y);
    if (distance < radius) { radius = distance; nearest = id; }
  });
  if (nearest !== null) { pause(); selectEvent(nearest); }
});
for (const type of ["pointercancel", "lostpointercapture"]) {
  plot.addEventListener(type, (event) => pointers.delete(event.pointerId));
}
plot.addEventListener("wheel", (event) => {
  event.preventDefault();
  const point = inPlot(event);
  zoom(event.deltaY > 0 ? 0.9 : 1.11, point.x, point.y);
}, {passive: false});
plot.addEventListener("keydown", (event) => {
  if (event.key === "ArrowLeft") userSeek(shown - 1);
  else if (event.key === "ArrowRight") userSeek(shown + 1);
  else if (event.key === "+" || event.key === "=") zoom(1.24);
  else if (event.key === "-") zoom(1 / 1.24);
  else return;
  event.preventDefault();
});

function notice(message) {
  byId("notice").textContent = message;
  byId("notice").hidden = !message;
}

byId("first").onclick = () => userSeek(0);
byId("last").onclick = () => userSeek(events.length - 1);
byId("previous").onclick = () => userSeek(shown - 1);
byId("next").onclick = () => userSeek(shown + 1);
byId("play").onclick = play;
slider.oninput = () => userSeek(Number(slider.value) - 1);
byId("best").onclick = () => { pause(); selectEvent(bestThrough[shown]); };
byId("parent").onclick = () => { pause(); selectEvent(events[selected].parent_id); };
byId("lineage-view").onclick = () => setView("lineage");
byId("fitness-view").onclick = () => setView("fitness");
byId("zoom-in").onclick = () => zoom(1.24);
byId("zoom-out").onclick = () => zoom(1 / 1.24);
byId("reset").onclick = resetPlot;
byId("tape-prev").onclick = () => { tapePage--; showTape(); };
byId("tape-next").onclick = () => { tapePage++; showTape(); };
byId("tape-pointer").onclick = () => {
  tapePage = Math.floor(observations[selected].vm.pointer / tapePageSize);
  showTape();
};

// The reference experiment at stride 1 takes about 53 MiB with the selection wrapper.
const recordingLimit = 64 * 1024 * 1024;
let importId = 0;
byId("open").onchange = async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const id = ++importId;
  event.target.value = "";
  pause();
  pausePair();
  try {
    requireData(file.size <= recordingLimit, "Choose a recording of at most 64 MiB.");
    const raw = await file.text();
    if (id !== importId) return;
    install(raw);
    notice(`Opened ${file.name}`);
  } catch (error) {
    if (id === importId) notice(`Could not open recording. ${error.message}`);
  }
};
byId("download").onclick = () => {
  const blob = new Blob([exportRecording()], {type: "application/json"});
  if (blob.size > recordingLimit) {
    notice("Export exceeds the 64 MiB reload limit. Rebuild with fewer pairs or a larger stride.");
    return;
  }
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `chaosbf-${replay ? "replay" : "lineage"}-${recording.run.seed}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
};
document.addEventListener("visibilitychange", () => { if (document.hidden) { pause(); pausePair(); } });
new ResizeObserver(redraw).observe(plot);
bindReplay();

try {
  install(JSON.parse(byId("embedded").textContent));
} catch (error) {
  notice(`Could not load the embedded recording. ${error.message}`);
}
