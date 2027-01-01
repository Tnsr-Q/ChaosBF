"use strict";

const metrics = {info_per_energy: "Score", energy: "Energy", output_length: "Output buffer length (bytes)"};
const roles = ["parent", "child"];
const limit = (pair) => Math.max(pair.parent.ticks, pair.child.ticks);
const outcome = (delta) => delta > 0 ? "win" : delta < 0 ? "loss" : "tie";
const signed = (delta) => (delta > 0 ? "+" : "") + delta.toFixed(5);
let replay, pair, metric, tick, pairFrame;

function readRecording(raw) {
  let data = JSON.parse(raw), selection;
  if (data?.kind === "chaosbf_observatory") {
    requireData(data.schema_version === 1 && typeof data.recording_text === "string" && data.selection,
      "Invalid replay selection.");
    selection = data.selection;
    raw = data.recording_text;
    data = JSON.parse(raw);
  }
  if (!selection && data?.kind === "chaosbf_lineage") return {source: parseRecording(data), raw};
  const source = parseRecording(data?.recording);
  const stats = checkExperiment(data);
  const pairs = [data.discovery, ...data.pairs];
  if (selection) {
    const {child, seed, tick, metric, revealed} = selection;
    const selectedPair = pairs.find((p) => p.seed === seed);
    requireData(Number.isSafeInteger(child) && source.archive.evaluations[child]?.parent_id != null
      && selectedPair && Number.isSafeInteger(tick) && tick >= 0 && tick <= limit(selectedPair)
      && typeof metric === "string" && Object.hasOwn(metrics, metric) && typeof revealed === "boolean"
      && (revealed || seed === data.discovery.seed), "Invalid replay selection.");
  }
  return {source, raw, replay: {pack: data, stats, pairs, selection}};
}

function exportRecording() {
  if (!replay) return recordingText;
  return JSON.stringify({
    kind: "chaosbf_observatory", schema_version: 1, recording_text: recordingText,
    selection: {child: Number(byId("edge").value), seed: pair.seed, tick, metric, revealed: !byId("evidence").hidden},
  });
}

function switchPage(paired) {
  pause();
  pausePair();
  byId("archive").hidden = paired;
  byId("comparison").hidden = !paired;
  byId("archive-view").setAttribute("aria-pressed", String(!paired));
  byId("replay-view").setAttribute("aria-pressed", String(paired));
  const title = paired ? "Counterfactual Observatory" : "Lineage Observatory";
  byId("title").textContent = title;
  document.title = title + " · ChaosBF";
  if (paired) drawTrace();
  else redraw();
}

function installReplay(next) {
  replay = next;
  pair = null;
  byId("pages").hidden = !replay;
  byId("download-label").textContent = replay ? "Export replay" : "Download JSON";
  if (replay) {
    const {pack, selection, pairs} = replay;
    const {protocol, edge, discovery} = pack;
    const label = (event) => "#" + event.parent_id + " → #" + event.evaluation_id;
    const edgeSelect = byId("edge");
    edgeSelect.replaceChildren();
    for (const event of events) {
      if (event.parent_id !== null) edgeSelect.add(new Option(label(event), event.evaluation_id));
    }
    byId("recorded-edge").textContent = "Replay " + label(events[edge.child_id]);
    byId("pair-seed").replaceChildren(...pairs.map((p) =>
      new Option((p === discovery ? "Discovery · " : "Fresh · ") + p.seed, p.seed)));
    const version = recording.provenance.revision || "unavailable";
    byId("protocol").textContent = [
      "Recorded replay · No live VM", "Fitness v" + protocol.contract.fitness_version,
      "Cost policy " + protocol.contract.cost_policy, protocol.steps + " tick cap",
      "E " + protocol.energy, "T " + protocol.temperature,
      "Controller " + (protocol.contract.vm_options.use_pid ? "on" : "off"),
      "Metropolis " + (protocol.contract.vm_options.use_metropolis ? "on" : "off"), "Revision " + version,
    ].join("  ·  ");
    setupPrediction();
    chooseEdge(selection?.child ?? edge.child_id);
    setMetric(selection?.metric ?? "info_per_energy");
    chooseSeed(selection?.seed ?? discovery.seed, selection?.tick);
    if (selection?.revealed) reveal();
  }
  switchPage(Boolean(replay));
}

function chooseEdge(id) {
  pausePair();
  byId("edge").value = id;
  const child = events[id], parent = events[child.parent_id];
  for (const role of roles) {
    const before = role === "parent";
    const event = before ? parent : child;
    byId(role + "-name").textContent = (before ? "Parent #" : "Child #") + event.evaluation_id;
    byId(role + "-score").textContent = event.fitness.toFixed(3);
    byId(role + "-score").title = String(event.fitness);
    appendDiff(byId(role + "-code"), event.genome, before ? child.genome : parent.genome, before ? "del" : "mark");
  }
  const edits = editsBetween(parent.genome, child.genome);
  byId("edits").textContent = edits.length ? edits.map((edit) =>
    "Opcode " + edit.position + "  " + edit.from + " → " + edit.to).join(" · ") : "Unchanged input";
  const missing = id !== replay.pack.edge.child_id;
  byId("no-data").hidden = !missing;
  byId("player").hidden = byId("fresh").hidden = missing;
  if (!missing) drawTrace();
}

function setupPrediction() {
  const {discovery, pairs} = replay.pack;
  byId("sample-count").textContent = pairs.length + (pairs.length === 1 ? " pair" : " pairs");
  byId("question").textContent = discovery.delta > 0 ? "Will the edit hold up?" : "How will the child fare?";
  byId("prompt").textContent = "On seed " + discovery.seed + " the child " +
    ({win: "won", tie: "tied", loss: "lost"})[outcome(discovery.delta)] +
    ". Predict whether it wins or loses more often on fresh seeds.";
  byId("prediction").hidden = false;
  byId("evidence").hidden = true;
  for (const button of document.querySelectorAll("[data-choice]")) button.setAttribute("aria-pressed", "false");
  const grid = byId("outcomes");
  grid.replaceChildren();
  for (const p of pairs) {
    const button = document.createElement("button");
    button.className = outcome(p.delta);
    button.textContent = {win: "↗︎", tie: "=", loss: "↘︎"}[button.className];
    button.title = "Seed " + p.seed + " · Child " + button.className + " · Δ " + signed(p.delta);
    button.setAttribute("aria-label", button.title);
    button.dataset.seed = p.seed;
    button.onclick = () => {
      chooseSeed(p.seed);
      byId("pair-seed").focus();
    };
    grid.append(button);
  }
}

function reveal() {
  const {stats, pack} = replay;
  const answer = document.querySelector('[data-choice][aria-pressed="true"]');
  const result = stats.wins === stats.losses ? "equal" : stats.wins > stats.losses ? "wins" : "losses";
  const prefix = answer ? (answer.dataset.choice === result ? "You called it. " : "You predicted " +
    answer.lastChild.textContent.toLowerCase() + ". ") : "";
  byId("verdict").textContent = prefix + {
    wins: "The child won more often.", equal: "Wins and losses were even.", losses: "The child lost more often.",
  }[result];
  for (const name of ["wins", "ties", "losses"]) byId(name).textContent = stats[name];
  byId("grid-help").textContent = "Select a seed to replay · " + pack.pairs[0].seed + "–" + pack.pairs.at(-1).seed;
  byId("mean").textContent = signed(stats.mean);
  byId("median").textContent = signed(stats.median);
  byId("interval").textContent = "[" + stats.interval.map(signed).join(", ") + "]";
  byId("interpretation").textContent = "Δ is child minus parent. The interval " +
    (stats.interval[0] <= 0 && stats.interval[1] >= 0 ? "includes" : "excludes") +
    " zero (20,000 paired bootstrap draws, discovery excluded). This tests one selected edit across seeds. " +
    "Other edits and independent searches may differ.";
  byId("prediction").hidden = true;
  byId("evidence").hidden = false;
}

function chooseSeed(seed, position) {
  pausePair();
  pair = replay.pairs.find((p) => p.seed === seed);
  byId("pair-seed").value = seed;
  byId("tick").max = limit(pair);
  byId("pair-play").disabled = !limit(pair);
  for (const button of byId("outcomes").children) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.seed) === seed));
  }
  byId("outcome-detail").textContent = (pair === replay.pack.discovery ? "Discovery" : "Seed " + seed)
    + " · Child " + outcome(pair.delta) + " · Δ " + signed(pair.delta);
  const stride = replay.pack.protocol.stride;
  byId("sample-note").textContent = "Same starting seed · " + (stride === 1 ? "Every tick" : "Every " + stride + " ticks") +
    " · Squares mark halts. Readings hold the last sample.";
  seekTick(position ?? limit(pair));
}

function setMetric(name) {
  metric = name;
  for (const button of document.querySelectorAll("[data-metric]")) {
    button.setAttribute("aria-pressed", String(button.dataset.metric === metric));
  }
}

function seekTick(position) {
  tick = position;
  byId("tick").value = tick;
  byId("tick-label").textContent = "Tick " + tick + " / " + limit(pair);
  for (const role of roles) {
    const row = pair[role].path.findLast((entry) => entry.tick <= tick);
    const value = row?.stats[metric];
    const reading = byId(role + "-value");
    reading.textContent = value == null ? "Unavailable" : metric === "output_length" ? value + " B" : value.toFixed(3);
    reading.title = value == null ? "Unavailable" : String(value);
    const time = byId(role + "-time");
    time.textContent = row ? (row.halt_reason ? "Halted at " : "Tick ") + row.tick : "No sample";
    time.title = row?.halt_reason?.replaceAll("_", " ") || "";
  }
  drawTrace();
}

function pausePair() {
  cancelAnimationFrame(pairFrame);
  pairFrame = null;
  byId("pair-play").textContent = "Play";
  byId("pair-play").classList.remove("playing");
}

function playPair() {
  if (pairFrame) return pausePair();
  if (tick === limit(pair)) seekTick(0);
  const start = performance.now(), from = tick;
  byId("pair-play").textContent = "Pause";
  byId("pair-play").classList.add("playing");
  function advance(now) {
    const next = Math.min(limit(pair), from + Math.floor(Math.max(0, now - start) / 20));
    if (next !== tick) seekTick(next);
    if (tick === limit(pair)) pausePair();
    else pairFrame = requestAnimationFrame(advance);
  }
  pairFrame = requestAnimationFrame(advance);
}

function drawTrace() {
  const canvas = byId("trace");
  if (!pair || !canvas.clientWidth) return;
  const context = canvas.getContext("2d");
  const w = canvas.clientWidth, h = canvas.clientHeight, ratio = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, w, h);
  const left = 48, right = w - 24, top = 20, bottom = h - 29;
  let low = 0, high = 0;
  for (const role of roles) for (const row of pair[role].path) {
    low = Math.min(low, row.stats[metric]);
    high = Math.max(high, row.stats[metric]);
  }
  const step = 10 ** Math.floor(Math.log10((high - low || 1) / 4));
  const unit = [1, 2, 5, 10].find((n) => n * step >= (high - low || 1) / 5) * step;
  low = Math.floor(low / unit) * unit;
  high = Math.ceil(high / unit) * unit || (low ? 0 : unit);
  const x = (t) => left + (right - left) * t / (limit(pair) || 1);
  const y = (v) => bottom - (bottom - top) * (v - low) / (high - low);
  function line(x1, y1, x2, y2, color) {
    context.strokeStyle = color;
    context.beginPath();
    context.moveTo(x1, y1);
    context.lineTo(x2, y2);
    context.stroke();
  }
  context.font = "11px ui-monospace, monospace";
  context.fillStyle = "#a5b4c7";
  context.textAlign = "right";
  context.lineWidth = 1;
  for (let i = 0; i <= Math.round((high - low) / unit); i++) {
    const value = low + i * unit;
    line(left, y(value), right, y(value), value === 0 ? "#46607a" : "#243446");
    context.fillText(String(+value.toPrecision(4)), left - 9, y(value) + 4, left - 12);
  }
  context.textAlign = "center";
  const count = Math.min(w < 450 ? 3 : 6, limit(pair));
  for (let i = 0; i <= count; i++) {
    const t = Math.round(limit(pair) * i / (count || 1));
    line(x(t), top, x(t), bottom, "#223143");
    context.fillText(t, x(t), bottom + 19);
  }
  line(x(tick), top, x(tick), bottom, "#b8ccdb");
  for (const role of roles) {
    const child = role === "child", color = child ? "#66e6cc" : "#ffbd77";
    const path = pair[role].path;
    const end = path.at(-1);
    const py = (row) => y(row.stats[metric]);
    context.beginPath();
    for (const row of path) context.lineTo(x(row.tick), py(row));
    context.lineJoin = "round";
    context.lineWidth = 2.4;
    context.strokeStyle = color;
    context.setLineDash(child ? [] : [6, 4]);
    context.stroke();
    context.setLineDash([]);
    if (child) {
      context.lineTo(x(end.tick), y(0));
      context.lineTo(left, y(0));
      const fill = context.createLinearGradient(0, top, 0, bottom);
      fill.addColorStop(0, "#66e6cc35");
      fill.addColorStop(1, "#66e6cc03");
      context.fillStyle = fill;
      context.fill();
    }
    context.fillStyle = color;
    for (const row of path) {
      context.beginPath();
      context.arc(x(row.tick), py(row), 2.3, 0, Math.PI * 2);
      context.fill();
    }
    // A square marks the true endpoint even when the cursor moves past it.
    context.fillRect(x(end.tick) - 4, py(end) - 4, 8, 8);
    const current = path.findLast((row) => row.tick <= tick);
    context.beginPath();
    context.arc(x(current.tick), py(current), 7, 0, Math.PI * 2);
    context.stroke();
  }
  canvas.setAttribute("aria-label", metrics[metric] + " by tick. Squares mark halts. " +
    roles.map((role) => role + " " + pair[role].halt_reason.replaceAll("_", " ") + " at " + pair[role].ticks).join(". "));
}

// Decorative branching paths for the prediction prompt, independent of outcomes.
function illustrateBranches() {
  const svg = byId("branch-art");
  function shape(tag, attributes) {
    const element = document.createElementNS(svg.namespaceURI, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    svg.append(element);
  }
  for (let i = 0; i < 13; i++) {
    const y = 11 + 8 * i, color = i < 6 ? "#66e6cc" : i === 6 ? "#acbbd3" : "#ffbd77";
    const end = 310 - 13 * (i % 3);
    shape("path", {d: "M24 59 C130 59 125 " + y + " " + end + " " + y, stroke: color, opacity: 0.55, fill: "none"});
    shape("circle", {cx: end, cy: y, r: 2.4, fill: color});
  }
  shape("circle", {cx: 24, cy: 59, r: 10, stroke: "#c3d3df", fill: "#131c29"});
  shape("circle", {cx: 24, cy: 59, r: 4, fill: "#fff"});
}

function bindReplay() {
  illustrateBranches();
  byId("archive-view").onclick = () => switchPage(false);
  byId("replay-view").onclick = () => switchPage(true);
  byId("compare").onclick = () => {
    chooseEdge(selected);
    switchPage(true);
    byId("edge").focus();
  };
  byId("edge").onchange = (event) => chooseEdge(Number(event.target.value));
  byId("recorded-edge").onclick = () => {
    chooseEdge(replay.pack.edge.child_id);
    byId("pair-seed").focus();
  };
  byId("pair-seed").onchange = (event) => {
    chooseSeed(Number(event.target.value));
    if (pair !== replay.pack.discovery && byId("evidence").hidden) reveal();
  };
  byId("pair-play").onclick = playPair;
  byId("tick").onpointerdown = pausePair;
  byId("tick").oninput = (event) => { pausePair(); seekTick(Number(event.target.value)); };
  for (const button of document.querySelectorAll("[data-metric]")) {
    button.onclick = () => { setMetric(button.dataset.metric); seekTick(tick); };
  }
  const choices = document.querySelectorAll("[data-choice]");
  for (const choice of choices) choice.onclick = () => {
    for (const other of choices) other.setAttribute("aria-pressed", String(other === choice));
  };
  byId("reveal").onclick = () => { reveal(); byId("verdict").focus({preventScroll: true}); };
  new ResizeObserver(drawTrace).observe(byId("trace"));
}
