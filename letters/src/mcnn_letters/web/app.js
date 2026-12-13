"use strict";
const $ = (id) => document.getElementById(id),
  state = {
    models: [],
    id: null,
    h: 12,
    w: 12,
    pixels: [],
    undo: [],
    mode: 1,
    painting: false,
    last: null,
    value: 1,
    expected: null,
    sequence: 0,
    timer: null,
    samples: {},
    comparisons: {},
  };
const canvas = $("canvas");
function empty() {
  return Array.from({ length: state.h }, () => Array(state.w).fill(0));
}
function snapshot() {
  state.undo.push(state.pixels.map((r) => r.slice()));
  if (state.undo.length > 40) state.undo.shift();
  $("undo").disabled = !state.undo.length;
}
function paintGrid(target, pixels, rows, columns) {
  const ctx = target.getContext("2d");
  const cw = target.width / columns,
    ch = target.height / rows;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, target.width, target.height);
  ctx.fillStyle = "#172335";
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < columns; x++) {
      if (pixels[y]?.[x]) ctx.fillRect(x * cw, y * ch, cw, ch);
    }
  }
  ctx.strokeStyle = "#d7e0ec";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x <= columns; x++) {
    ctx.moveTo(x * cw, 0);
    ctx.lineTo(x * cw, target.height);
  }
  for (let y = 0; y <= rows; y++) {
    ctx.moveTo(0, y * ch);
    ctx.lineTo(target.width, y * ch);
  }
  ctx.stroke();
}
function gridCell(target, event, rows, columns) {
  const rect = target.getBoundingClientRect();
  const x = Math.floor(((event.clientX - rect.left) * columns) / rect.width);
  const y = Math.floor(((event.clientY - rect.top) * rows) / rect.height);
  return x >= 0 && x < columns && y >= 0 && y < rows ? [x, y] : null;
}
function strokeCells(from, to, stamp) {
  let [x, y] = from;
  const [tx, ty] = to,
    dx = Math.abs(tx - x),
    dy = -Math.abs(ty - y);
  const sx = x < tx ? 1 : -1,
    sy = y < ty ? 1 : -1;
  let error = dx + dy;
  while (true) {
    stamp(x, y);
    if (x === tx && y === ty) break;
    const twice = 2 * error;
    if (twice >= dy) {
      error += dy;
      x += sx;
    }
    if (twice <= dx) {
      error += dx;
      y += sy;
    }
  }
}
function render() {
  paintGrid(canvas, state.pixels, state.h, state.w);
}
function cell(event) {
  return gridCell(canvas, event, state.h, state.w);
}
function line(from, to, value) {
  strokeCells(from, to, (x, y) => {
    state.pixels[y][x] = value;
  });
}
function changed() {
  state.sequence++;
  state.comparisons = {};
  render();
  table();
  clearTimeout(state.timer);
  state.timer = setTimeout(predict, 140);
}
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  const p = cell(e);
  if (!p) return;
  snapshot();
  state.painting = true;
  state.value = e.button === 2 ? 0 : state.mode;
  state.expected = null;
  state.last = p;
  line(p, p, state.value);
  canvas.setPointerCapture(e.pointerId);
  changed();
});
canvas.addEventListener("pointermove", (e) => {
  if (!state.painting) return;
  const p = cell(e);
  if (!p) {
    state.last = null;
    return;
  }
  line(state.last || p, p, state.value);
  state.last = p;
  changed();
});
function end() {
  state.painting = false;
  state.last = null;
}
canvas.addEventListener("pointerup", end);
canvas.addEventListener("pointercancel", end);
canvas.addEventListener("lostpointercapture", end);
function mode(value) {
  state.mode = value;
  for (const [id, v] of [
    ["draw", 1],
    ["erase", 0],
  ]) {
    $(id).classList.toggle("active", v === value);
    $(id).setAttribute("aria-pressed", String(v === value));
  }
}
$("draw").onclick = () => mode(1);
$("erase").onclick = () => mode(0);
$("clear").onclick = () => {
  snapshot();
  state.pixels = empty();
  state.expected = null;
  changed();
};
$("undo").onclick = () => {
  if (!state.undo.length) return;
  state.pixels = state.undo.pop();
  state.expected = null;
  $("undo").disabled = !state.undo.length;
  changed();
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(
      state.pixels.map((r) => r.join("")).join("\n"),
    );
    $("copy").textContent = "Copied";
    setTimeout(() => ($("copy").textContent = "Copy pixels"), 1200);
  } catch {
    setStatus("Clipboard unavailable", true);
  }
};
document.addEventListener("keydown", (e) => {
  if (
    $("test-view").hidden ||
    ["SELECT", "INPUT", "TEXTAREA"].includes(e.target.tagName) ||
    e.ctrlKey ||
    e.metaKey
  )
    return;
  if (e.key.toLowerCase() === "e") mode(0);
  if (e.key.toLowerCase() === "d") mode(1);
  if (e.key.toLowerCase() === "c") $("clear").click();
});
function setStatus(text, error = false) {
  $("status").textContent = text;
  $("status").className = "badge " + (error ? "error" : "ready");
}
async function request(url, body) {
  const response = await fetch(
    url,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Request failed");
  return result;
}
function show(result) {
  $("runtime").textContent = duration(result.runtime_seconds);
  $("runtime").title = result.runtime_note;
  $("runtime-detail").textContent = result.runtime_note;
  const leaders = result.leaders || [];
  const tied = leaders.length > 1;
  $("letter").textContent = result.prediction ?? "—";
  $("result-title").textContent = result.blank
    ? "Draw a character"
    : result.rejected
      ? "Unrecognized"
      : tied
        ? "Tied outputs"
        : "Top match";
  const notes = [];
  if (result.blank) notes.push("Try a sample or draw on the grid.");
  else if (result.rejected) notes.push("All outputs are zero.");
  else if (tied)
    notes.push(
      leaders.join(" / ") + " share the top score. First in class order wins.",
    );
  else
    notes.push(
      "Runner-up " + (result.top[1]?.label ?? "—") + " · gap " + result.margin,
    );
  if (state.expected && !result.blank) {
    notes.push(
      "Expected " +
        state.expected +
        (result.prediction === state.expected ? " · matched" : " · missed"),
    );
  }
  $("result-note").className = "muted";
  $("result-note").textContent = notes.join("  ");
  $("mobile-result").textContent = result.blank
    ? ""
    : result.rejected
      ? "Unrecognized"
      : tied
        ? "Tie · " + leaders.join(" / ")
        : "Top match · " +
          result.prediction +
          " · " +
          result.top[0].score +
          "/" +
          result.score_max;
  $("matches").classList.toggle(
    "confidence",
    Boolean(result.confidence_outputs),
  );
  $("local-time").textContent = result.blank
    ? ""
    : `Local integer inference: ${result.inference_ms.toFixed(1)} ms`;
  $("matches").replaceChildren();
  const best = result.top[0]?.score || 1;
  for (const item of result.confidence_outputs ? result.scores : result.top) {
    const row = document.createElement("div");
    row.className = "match";
    row.classList.toggle("leader", leaders.includes(item.label));
    const label = document.createElement("strong");
    label.textContent = item.label;
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = result.confidence_outputs
      ? `${(100 * item.score) / result.score_max}%`
      : `${Math.exp((item.score - best) / (Math.max(1, 1 / (result.score_display_scale || 0.0625)) * (result.display_score_divisor || 1))) * 100}%`;
    track.append(fill);
    const score = document.createElement("span");
    score.className = "score";
    score.textContent = item.score;
    row.append(label, track, score);
    $("matches").append(row);
  }
  $("raw").textContent = result.scores.length
    ? result.scores
        .map(
          (x) =>
            `${x.label}:0x${x.score
              .toString(16)
              .toUpperCase()
              .padStart(
                Math.max(
                  1,
                  Math.ceil(Math.log2((result.score_max || 4095) + 1) / 4),
                ),
                "0",
              )}`,
        )
        .join("  ")
    : "Draw a character to see scores.";
}
async function predict() {
  if (!state.id) return;
  const sequence = ++state.sequence;
  setStatus("Recognizing…");
  try {
    const result = await request("/api/predict", {
      model: state.id,
      pixels: state.pixels,
      fusion: $("fusion").value,
    });
    if (sequence !== state.sequence) return;
    show(result);
    setStatus("Ready · local");
  } catch (e) {
    if (sequence === state.sequence) setStatus(e.message, true);
  }
}
function duration(seconds) {
  if (seconds < 60) return seconds.toFixed(1) + " s";
  const minutes = Math.floor(seconds / 60),
    remaining = seconds - minutes * 60;
  return `${minutes}m ${remaining.toFixed(1)}s`;
}
function validationText(score) {
  return score?.total
    ? `${((100 * score.correct) / score.total).toFixed(2)}%`
    : "—";
}
function active() {
  const m = state.models.find((x) => x.id === state.id);
  if (!m) return;
  clearTimeout(state.timer);
  $("fusion").closest(".tools").hidden = Boolean(m.confidence_outputs);
  $("fusion").disabled = Boolean(m.confidence_outputs);
  if (m.confidence_outputs) $("fusion").value = "original";
  $("inference-note").textContent = m.confidence_outputs
    ? "Each bar shows a redstone signal from 0 to 15. All zeros means unrecognized."
    : "Five views use the original plus one pixel left, right, up and down. Sum retains wider integer scores. The original view uses the canvas pixels as drawn.";
  $("open-schematic-folder").hidden = !m.has_schematic;
  if (m.schematic_stale)
    $("inference-note").textContent +=
      " Export this model again to update its schematic.";
  if (m.facing)
    $("inference-note").textContent +=
      " " +
      (m.variant === "slow" ? "Slow" : "Fast") +
      " · screen faces " +
      m.facing +
      ".";
  if (state.h !== m.image[0] || state.w !== m.image[1]) {
    state.h = m.image[0];
    state.w = m.image[1];
    state.pixels = empty();
    state.undo = [];
    state.expected = null;
  }
  state.sequence++;
  $("grid-badge").textContent = `${state.h} × ${state.w} pixels`;
  $("runtime").textContent = duration(m.runtime_seconds);
  for (const [key, id] of [
    ["scan", "scan-accuracy"],
    ["drawn", "drawn-accuracy"],
  ]) {
    const score = m.validation_scores?.[key];
    $(id).textContent = validationText(score);
    $(id).title = score?.total
      ? `${score.correct} of ${score.total} correct`
      : "";
  }
  $("weight-bits").textContent =
    m.weight_description || `${m.weight_bits}-bit weights`;
  $("layers").replaceChildren();
  m.architecture.forEach((layer, i) => {
    const row = document.createElement("div");
    row.className = "layer";
    const num = document.createElement("span");
    num.className = "layer-num";
    num.textContent = i + 1;
    const detail = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = layer.kind;
    const sub = document.createElement("span");
    sub.className = "muted";
    sub.textContent = layer.detail;
    detail.append(title, sub);
    const time = document.createElement("span");
    time.className = "layer-time";
    time.textContent =
      layer.seconds == null ? "" : `${layer.seconds.toFixed(1)}s`;
    row.append(num, detail, time);
    $("layers").append(row);
  });
  $("decision-time").textContent =
    `${m.decision_seconds ? `Includes ${m.decision_seconds.toFixed(1)}s for class selection. ` : ""}Hidden activations: ${m.activation_bits.map((b) => `${2 ** b} levels`).join(" → ")}. Final scores: 0–${m.score_max ?? 2 ** (m.score_bits || 12) - 1}.`;
  $("alphabet").replaceChildren();
  for (const label of m.classes) {
    const button = document.createElement("button");
    button.textContent = label;
    button.title = `Load a validation example of ${label}`;
    button.onclick = () => sample(label);
    $("alphabet").append(button);
  }
  render();
  table();
  predict();
}
async function sample(label) {
  clearTimeout(state.timer);
  const sequence = ++state.sequence;
  try {
    setStatus("Loading sample…");
    const key = $("sample-source").value + label;
    const index = state.samples[key] || 0;
    const result = await request(
      `/api/sample?model=${encodeURIComponent(state.id)}&label=${encodeURIComponent(label)}&index=${index}&source=${encodeURIComponent($("sample-source").value)}`,
    );
    if (sequence !== state.sequence) return;
    state.samples[key] = index + 1;
    $("sample-info").textContent = result.source;
    snapshot();
    state.pixels = result.pixels;
    state.expected = result.expected;
    state.comparisons = {};
    render();
    table();
    await predict();
  } catch (e) {
    if (sequence === state.sequence) setStatus(e.message, true);
  }
}
function table() {
  $("model-table").replaceChildren();
  for (const m of state.models) {
    const row = document.createElement("tr"),
      name = document.createElement("td");
    const button = document.createElement("button");
    button.className = "small" + (m.id === state.id ? " active" : "");
    button.textContent = m.name;
    button.onclick = () => {
      $("model").value = m.id;
      state.id = m.id;
      active();
    };
    name.append(button);
    if (m.recommended) {
      const badge = document.createElement("span");
      badge.className = "recommend";
      badge.textContent = "recommended";
      name.append(badge);
    }
    row.append(name);
    for (const text of [
      validationText(m.validation_scores?.scan),
      validationText(m.validation_scores?.drawn),
      m.logical_weights.toLocaleString(),
      `${m.runtime_seconds.toFixed(1)}s`,
      state.comparisons[m.id] || "—",
    ]) {
      const td = document.createElement("td");
      td.textContent = text;
      if (text === m.logical_weights.toLocaleString())
        td.title =
          m.nonzero_weights == null
            ? m.physical_weight_entries.toLocaleString() + " physical entries"
            : m.nonzero_weights.toLocaleString() + " nonzero weights";
      row.append(td);
    }
    $("model-table").append(row);
  }
}
$("fusion").onchange = () => {
  state.comparisons = {};
  table();
  predict();
};
$("model").onchange = () => {
  state.id = $("model").value;
  active();
};
$("compare").onclick = async () => {
  try {
    const sequence = state.sequence;
    $("compare").disabled = true;
    const result = await request("/api/compare", {
      pixels: state.pixels,
      fusion: $("fusion").value,
    });
    if (sequence !== state.sequence) return;
    state.comparisons = Object.fromEntries(
      result.results.map((r) => [
        r.model_id,
        r.prediction || (r.rejected ? "Unrecognized" : "Blank"),
      ]),
    );
    table();
  } catch (e) {
    setStatus(e.message, true);
  } finally {
    $("compare").disabled = false;
  }
};
$("open-schematic-folder").onclick = async () => {
  const button = $("open-schematic-folder");
  button.disabled = true;
  try {
    await request("/api/open-schematic-folder", { model: state.id });
    setStatus("Schematic folder opened");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    button.disabled = false;
  }
};
async function refresh() {
  try {
    const result = await request("/api/models");
    const previous = JSON.stringify(state.models);
    state.models = result.models;
    $("compare").closest("section").hidden = state.models.length < 2;
    $("model").disabled = state.models.length < 2;
    $("dataset-description").textContent = result.description;
    $("benchmark").textContent = result.benchmark;
    if (!state.id || !state.models.some((m) => m.id === state.id)) {
      const requested = new URLSearchParams(location.search).get("model");
      state.id = state.models.some((m) => m.id === requested)
        ? requested
        : result.default;
      $("sample-source").value = result.example_source || "validation";
      $("fusion").value = result.inference_defaults.fusion;
      if (!state.pixels.length) state.pixels = empty();
    }
    if (previous !== JSON.stringify(state.models)) {
      $("model").replaceChildren();
      for (const m of state.models) {
        const option = document.createElement("option");
        option.value = m.id;
        option.textContent = m.name;
        $("model").append(option);
      }
      $("model").value = state.id;
      active();
    } else table();
  } catch (e) {
    setStatus(e.message, true);
  }
}
state.pixels = empty();
render();
refresh();
setInterval(refresh, 12000);
const collection = {
  mode: "test",
  session: null,
  task: null,
  ready: false,
  busy: false,
  requestId: 0,
  grids: [],
  undo: [],
  selection: "both",
  erase: false,
  pointer: null,
  last: null,
};
const widths = ["1", "2"];
const storageKey = "mcnn-hex12-session";
const draftKey = "mcnn-hex12-draft";

function blankGrid() {
  return Array.from({ length: 12 }, () => Array(12).fill(0));
}

function selectedWidths() {
  return collection.selection === "both" ? widths : [collection.selection];
}

function collectionStatus(message = "", error = false) {
  $("collection-message").textContent = message;
  $("collection-message").classList.toggle("error", error);
}

function renderPair() {
  const selected = selectedWidths();
  for (const [i, width] of widths.entries()) {
    paintGrid($("ink-" + width), collection.grids[i], 12, 12);
    $("figure-" + width).classList.toggle("selected", selected.includes(width));
  }
  document
    .querySelectorAll("[data-width]")
    .forEach((button) =>
      button.setAttribute(
        "aria-pressed",
        String(button.dataset.width === collection.selection),
      ),
    );
  $("collect-undo").disabled = !collection.undo.length;
  $("save-draw").disabled =
    !collection.ready ||
    collection.busy ||
    !selected.every((width) =>
      collection.grids[Number(width) - 1].some((row) => row.some(Boolean)),
    );
}

function saveDraft() {
  if (!collection.drawTask) return;
  localStorage.setItem(
    draftKey,
    JSON.stringify({
      session: collection.session,
      task: collection.drawTask,
      grids: collection.grids,
    }),
  );
}

function drawPrompt(task) {
  if (task.id !== collection.drawTask) {
    collection.undo = [];
    let draft;
    try {
      draft = JSON.parse(localStorage.getItem(draftKey));
    } catch {}
    collection.grids =
      draft?.session === collection.session && draft.task === task.id
        ? draft.grids
        : [blankGrid(), blankGrid()];
    collection.drawTask = task.id;
  }
  $("draw-label").textContent = task.label;
  $("draw-role").textContent =
    task.role === "validation" ? "Saved for validation" : "Saved for training";
  renderPair();
}

function collectionState(data) {
  collection.task = data.task;
  collection.session = data.session;
  localStorage.setItem(storageKey, data.session);
  $("collection-summary").textContent =
    `${data.drawing_count} drawings · ${data.review_count} reviews saved`;
  collection.ready = !!data.task;
  if (data.mode === "draw" && data.task) {
    drawPrompt(data.task);
  } else if (data.mode === "review") {
    $("review-task").hidden = !data.task;
    $("review-empty").hidden = !!data.task;
    if (data.task) paintGrid($("review-grid"), data.task.pixels, 12, 12);
  }
}

async function loadCollection() {
  const id = ++collection.requestId;
  const mode = collection.mode;
  if (mode === "test") return;
  const source = $("review-source").value;
  collection.ready = false;
  $("save-draw").disabled = true;
  $("review-empty").hidden = true;
  collectionStatus(
    mode === "review" ? "Loading review…" : "Loading drawing prompt…",
  );
  const session = collection.session || localStorage.getItem(storageKey);
  try {
    const query = new URLSearchParams({ session: session || "", mode, source });
    const start = () => request("/api/collection/start", { mode, source });
    const data = session
      ? await request("/api/collection/state?" + query).catch((error) => {
          if (error.message !== "Unknown collection session") throw error;
          return start();
        })
      : await start();
    if (id !== collection.requestId) return;
    collectionState(data);
    collectionStatus();
  } catch (error) {
    if (id === collection.requestId) collectionStatus(error.message, true);
  }
}

function showWorkspace(mode, updateUrl = true) {
  if (collection.busy) return;
  collection.mode = mode;
  collection.pointer = null;
  $("test-view").hidden = mode !== "test";
  $("collection-view").hidden = mode === "test";
  $("draw-view").hidden = mode !== "draw";
  $("review-view").hidden = mode !== "review";
  $("status").hidden = mode !== "test";
  document
    .querySelectorAll("[data-workspace]")
    .forEach((button) =>
      button.setAttribute(
        "aria-pressed",
        String(button.dataset.workspace === mode),
      ),
    );
  if (updateUrl) {
    const url = new URL(location.href);
    url.pathname = mode === "test" ? "/" : "/collect";
    if (mode === "review") url.searchParams.set("view", "review");
    else url.searchParams.delete("view");
    if (url.href !== location.href) history.pushState(null, "", url);
  }
  loadCollection();
}

function workspaceFromUrl() {
  return location.pathname === "/collect"
    ? new URLSearchParams(location.search).get("view") === "review"
      ? "review"
      : "draw"
    : "test";
}

async function saveAnswer(action, label) {
  if (!collection.ready || collection.busy || collection.mode === "test")
    return;
  const mode = collection.mode;
  const source = $("review-source").value;
  const body = {
    session: collection.session,
    task: collection.task.id,
    mode,
    source,
    action,
    label,
  };
  if (mode === "draw" && action === "save") {
    body.drawings = Object.fromEntries(
      selectedWidths().map((width) => [
        width,
        collection.grids[Number(width) - 1],
      ]),
    );
  }
  collection.busy = true;
  collection.pointer = null;
  $("save-draw").disabled = true;
  $("review-source").disabled = true;
  collectionStatus("Saving…");
  try {
    const data = await request("/api/collection/answer", body);
    if (mode === "draw") localStorage.removeItem(draftKey);
    collectionState(data);
    collectionStatus(action === "skip" ? "Skipped." : "Saved.");
  } catch (error) {
    collectionStatus(error.message, true);
  } finally {
    collection.busy = false;
    $("review-source").disabled = false;
    if (mode === "draw") renderPair();
  }
}

function saveUndo() {
  collection.undo.push(
    collection.grids.map((grid) => grid.map((row) => row.slice())),
  );
  if (collection.undo.length > 40) collection.undo.shift();
}

function drawStroke(from, to, value) {
  strokeCells(from, to, (x, y) => {
    for (const [i, grid] of collection.grids.entries()) {
      const size = i + 1;
      const left = Math.min(x, 12 - size),
        top = Math.min(y, 12 - size);
      for (let dy = 0; dy < size; dy++) {
        for (let dx = 0; dx < size; dx++) grid[top + dy][left + dx] = value;
      }
    }
  });
  renderPair();
}

for (const width of widths) {
  const grid = $("ink-" + width);
  grid.oncontextmenu = (event) => event.preventDefault();
  grid.onpointerdown = (event) => {
    if (!collection.ready || collection.busy || collection.pointer !== null)
      return;
    const point = gridCell(grid, event, 12, 12);
    if (!point) return;
    event.preventDefault();
    saveUndo();
    collection.pointer = event.pointerId;
    collection.value = event.button === 2 || collection.erase ? 0 : 1;
    collection.last = point;
    grid.setPointerCapture(event.pointerId);
    drawStroke(point, point, collection.value);
  };
  grid.onpointermove = (event) => {
    if (collection.pointer !== event.pointerId) return;
    const point = gridCell(grid, event, 12, 12);
    if (point) drawStroke(collection.last || point, point, collection.value);
    collection.last = point;
  };
  grid.onpointerup =
    grid.onpointercancel =
    grid.onlostpointercapture =
      (event) => {
        if (collection.pointer !== event.pointerId) return;
        collection.pointer = null;
        saveDraft();
      };
}
for (const button of document.querySelectorAll("[data-workspace]")) {
  button.onclick = () => showWorkspace(button.dataset.workspace);
}
for (const button of document.querySelectorAll("[data-width]")) {
  button.onclick = () => {
    collection.selection = button.dataset.width;
    if (collection.ready) renderPair();
  };
}
for (const [id, erase] of [
  ["collect-draw", false],
  ["collect-erase", true],
]) {
  $(id).onclick = () => {
    collection.erase = erase;
    $("collect-draw").setAttribute("aria-pressed", String(!erase));
    $("collect-erase").setAttribute("aria-pressed", String(erase));
  };
}
$("collect-clear").onclick = () => {
  if (!collection.ready || collection.busy) return;
  saveUndo();
  collection.grids = [blankGrid(), blankGrid()];
  renderPair();
  saveDraft();
};
$("collect-undo").onclick = () => {
  if (!collection.ready || collection.busy || !collection.undo.length) return;
  collection.grids = collection.undo.pop();
  renderPair();
  saveDraft();
};
$("save-draw").onclick = () => saveAnswer("save");
$("skip-draw").onclick = () => saveAnswer("skip");
$("review-source").onchange = loadCollection;
for (const label of "0123456789ABCDEF") {
  const button = document.createElement("button");
  button.textContent = label;
  button.onclick = () => saveAnswer("label", label);
  $("review-choices").append(button);
}
for (const button of document.querySelectorAll("[data-review]")) {
  button.onclick = () => saveAnswer(button.dataset.review);
}
document.addEventListener("keydown", (event) => {
  if (
    collection.mode !== "review" ||
    event.ctrlKey ||
    event.metaKey ||
    event.repeat ||
    ["SELECT", "INPUT", "TEXTAREA"].includes(event.target.tagName)
  )
    return;
  if (/^[0-9a-f]$/i.test(event.key))
    saveAnswer("label", event.key.toUpperCase());
});
window.addEventListener("popstate", () =>
  showWorkspace(workspaceFromUrl(), false),
);

$("rebuild-model").onclick = async () => {
  const button = $("rebuild-model");
  button.disabled = true;
  try {
    await request("/api/collection/train", {});
    collectionStatus("Training candidate…");
    const poll = setInterval(async () => {
      try {
        const status = await request("/api/collection/job");
        if (status.running) return;
        clearInterval(poll);
        button.disabled = false;
        const failed = status.exit_code !== 0;
        const flagged =
          status.validation_gate_passed === false ||
          status.reported_case_unique_correct === false;
        collectionStatus(
          failed
            ? "Training failed. See the local retrain log."
            : flagged
              ? "Candidate saved. It failed a validation check. The active model is unchanged."
              : "Candidate saved. The active model is unchanged.",
          failed || flagged,
        );
      } catch (error) {
        clearInterval(poll);
        button.disabled = false;
        collectionStatus(error.message, true);
      }
    }, 1500);
  } catch (error) {
    button.disabled = false;
    collectionStatus(error.message, true);
  }
};
showWorkspace(workspaceFromUrl(), false);
