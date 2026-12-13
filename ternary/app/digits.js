import { infer, loadModel } from "./inference.js";

const size = 12;
const grid = document.querySelector("#digit-grid");
const status = document.querySelector("#digit-status");
const bars = document.querySelector("#digit-bars");
const result = document.querySelector("#digit-prediction");
const note = document.querySelector("#digit-note");
const undo = document.querySelector("#digit-undo");
const classify = document.querySelector("#digit-classify");
const clear = document.querySelector("#digit-clear");
const history = [];
let model;
let pixels = new Array(size * size).fill(0);
let pointer = null;
let cursor = 0;
let last;
let ink;

const cells = pixels.map(() => {
  const cell = document.createElement("div");
  cell.className = "pixel";
  grid.append(cell);
  return cell;
});
function snapshot() {
  if (history.length === 40) history.shift();
  history.push([...pixels]);
}
function render() {
  cells.forEach((cell, i) => cell.classList.toggle("on", Boolean(pixels[i])));
  undo.disabled = !history.length;
  clear.disabled = !pixels.includes(1);
  classify.disabled = !model || clear.disabled;
  bars.replaceChildren();
  result.textContent = "—";
  note.textContent =
    "Draw or erase by dragging. Use arrow keys and Space to toggle a pixel.";
}
function predict() {
  render();
  if (classify.disabled) return;
  const scores = infer(model, pixels).slice(0, 10);
  const best = Math.max(...scores);
  const winners = [];
  scores.forEach((score, i) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    if (score === best) {
      row.classList.add("best");
      winners.push(i);
    }
    const label = document.createElement("strong");
    label.textContent = String(i);
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = (100 * score) / 15 + "%";
    track.append(fill);
    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = String(score);
    row.append(label, track, value);
    bars.append(row);
  });
  result.textContent = String(winners[0]);
  note.textContent =
    winners.length > 1
      ? "Tied digits · " + winners.join(" / ")
      : "Signal strength · " + best + " / 15";
}
function point(event) {
  const rect = grid.getBoundingClientRect();
  const x = Math.floor(((event.clientX - rect.left) * size) / rect.width);
  const y = Math.floor(((event.clientY - rect.top) * size) / rect.height);
  return x < 0 || y < 0 || x >= size || y >= size ? null : [x, y];
}
function paint(event) {
  const to = point(event);
  if (!to) {
    last = null;
    return;
  }
  const [x, y] = last ?? to;
  const dx = to[0] - x,
    dy = to[1] - y;
  const n = Math.max(1, Math.abs(dx), Math.abs(dy));
  for (let i = 0; i <= n; i++) {
    const index =
      Math.round(y + (dy * i) / n) * size + Math.round(x + (dx * i) / n);
    pixels[index] = ink;
  }
  last = to;
  render();
}
grid.oncontextmenu = (e) => e.preventDefault();
grid.onpointerdown = (event) => {
  const at = point(event);
  if (pointer !== null || !at || ![0, 2].includes(event.button)) return;
  pointer = event.pointerId;
  grid.setPointerCapture(pointer);
  snapshot();
  ink = event.button === 2 ? 0 : 1 - pixels[at[1] * size + at[0]];
  paint(event);
};
grid.onpointermove = (e) => {
  if (e.pointerId === pointer) paint(e);
};
grid.onlostpointercapture = (e) => {
  if (e.pointerId !== pointer) return;
  last = null;
  pointer = null;
  predict();
};
function focusCell(index) {
  cells[cursor].classList.remove("cursor");
  cursor = index;
  cells[cursor].classList.add("cursor");
  grid.setAttribute(
    "aria-label",
    "Row " +
      (Math.floor(cursor / size) + 1) +
      ", column " +
      ((cursor % size) + 1) +
      (pixels[cursor] ? ", on" : ", off"),
  );
}
grid.onfocus = () => focusCell(cursor);
grid.onkeydown = (e) => {
  const dx = Number(e.key === "ArrowRight") - Number(e.key === "ArrowLeft");
  const dy = Number(e.key === "ArrowDown") - Number(e.key === "ArrowUp");
  if (!dx && !dy && e.key !== " ") return;
  e.preventDefault();
  if (e.key === " ") {
    snapshot();
    pixels[cursor] = 1 - pixels[cursor];
    predict();
  }
  const clamp = (i) => Math.min(size - 1, Math.max(0, i));
  focusCell(
    clamp(Math.floor(cursor / size) + dy) * size + clamp((cursor % size) + dx),
  );
};
clear.onclick = () => {
  snapshot();
  pixels.fill(0);
  render();
};
undo.onclick = () => {
  pixels = history.pop() ?? pixels;
  predict();
};
classify.onclick = predict;
render();
loadModel("models/digits.json")
  .then((value) => {
    model = value;
    status.textContent =
      model.metadata.timing_seconds.toFixed(1) +
      " s in Minecraft · local preview on release";
    predict();
  })
  .catch((error) => {
    status.textContent = error.message;
  });
