import { infer, loadModel } from "./inference.js";

const tabs = document.querySelectorAll(".tab");
for (const tab of tabs) {
  tab.addEventListener("click", () => {
    tabs.forEach((item) => item.classList.toggle("active", item === tab));
    document.querySelectorAll(".view").forEach((view) => {
      view.classList.toggle("active", view.id === tab.dataset.view);
    });
  });
}

let digitModel;
const digitValues = new Array(144).fill(0);
const digitGrid = document.querySelector("#digit-grid");
let drawing = false;
let drawValue = 1;
for (let index = 0; index < 144; index += 1) {
  const pixel = document.createElement("div");
  pixel.className = "pixel";
  pixel.dataset.index = index;
  digitGrid.append(pixel);
}
function setPixel(target) {
  const index = Number(target.dataset.index);
  digitValues[index] = drawValue;
  target.classList.toggle("on", Boolean(drawValue));
}
digitGrid.addEventListener("pointerdown", (event) => {
  if (!event.target.classList.contains("pixel")) return;
  drawing = true;
  drawValue = digitValues[Number(event.target.dataset.index)] ? 0 : 1;
  setPixel(event.target);
  digitGrid.setPointerCapture(event.pointerId);
});
digitGrid.addEventListener("pointermove", (event) => {
  if (!drawing) return;
  const target = document.elementFromPoint(event.clientX, event.clientY);
  if (target?.classList.contains("pixel")) setPixel(target);
});
digitGrid.addEventListener("pointerup", () => { drawing = false; });
document.querySelector("#digit-clear").addEventListener("click", () => {
  digitValues.fill(0);
  document.querySelectorAll(".pixel").forEach((pixel) => pixel.classList.remove("on"));
  document.querySelector("#digit-prediction").textContent = "-";
  document.querySelector("#digit-bars").replaceChildren();
});
document.querySelector("#digit-classify").addEventListener("click", classifyDigit);
function classifyDigit() {
  if (!digitModel) return;
  const scores = infer(digitModel, digitValues).slice(0, 10);
  const best = scores.indexOf(Math.max(...scores));
  document.querySelector("#digit-prediction").textContent = String(best);
  const bars = document.querySelector("#digit-bars");
  bars.replaceChildren();
  scores.forEach((score, digit) => {
    const row = document.createElement("div");
    row.className = `bar-row${digit === best ? " best" : ""}`;
    row.innerHTML = `<strong>${digit}</strong><div class="bar-track"><div class="bar-fill" style="width:${score / 15 * 100}%"></div></div><span class="bar-value">${score}</span>`;
    bars.append(row);
  });
}

const SIZE = 7;
const AREA = 49;
const PASS = 49;
const KOMI = 7.5;
const neighbors = Array.from({ length: AREA }, (_, index) => {
  const row = Math.floor(index / SIZE);
  const column = index % SIZE;
  return [
    row > 0 ? index - SIZE : -1,
    row + 1 < SIZE ? index + SIZE : -1,
    column > 0 ? index - 1 : -1,
    column + 1 < SIZE ? index + 1 : -1,
  ].filter((value) => value >= 0);
});
let goModel;
let board;
let history;
const canvas = document.querySelector("#go-board");
const context = canvas.getContext("2d");

function freshBoard() {
  return { cells: new Array(AREA).fill(0), turn: 1, passes: 0, blackPrisoners: 0, whitePrisoners: 0, seen: ["0".repeat(AREA)] };
}
function group(cells, position) {
  const color = cells[position];
  const stones = new Set([position]);
  const liberties = new Set();
  const stack = [position];
  while (stack.length) {
    for (const neighbor of neighbors[stack.pop()]) {
      if (!cells[neighbor]) liberties.add(neighbor);
      else if (cells[neighbor] === color && !stones.has(neighbor)) {
        stones.add(neighbor);
        stack.push(neighbor);
      }
    }
  }
  return { stones, liberties };
}
function candidate(move) {
  if (move === PASS) return { cells: [...board.cells], captured: 0 };
  if (move < 0 || move >= AREA || board.cells[move]) return null;
  const cells = [...board.cells];
  cells[move] = board.turn;
  let captured = 0;
  for (const neighbor of neighbors[move]) {
    if (cells[neighbor] !== -board.turn) continue;
    const opponent = group(cells, neighbor);
    if (!opponent.liberties.size) {
      captured += opponent.stones.size;
      opponent.stones.forEach((stone) => { cells[stone] = 0; });
    }
  }
  if (!group(cells, move).liberties.size || board.seen.includes(cells.join(""))) return null;
  return { cells, captured };
}
function play(move, record = true) {
  const result = candidate(move);
  if (!result || board.passes >= 2) return false;
  if (record) history.push(structuredClone(board));
  if (board.turn === 1) board.blackPrisoners += result.captured;
  else board.whitePrisoners += result.captured;
  board.cells = result.cells;
  board.seen.push(board.cells.join(""));
  board.passes = move === PASS ? board.passes + 1 : 0;
  board.turn *= -1;
  drawBoard();
  return true;
}
function features() {
  const own = board.cells.map((cell) => Number(cell === board.turn));
  const opponent = board.cells.map((cell) => Number(cell === -board.turn));
  const mine = board.turn === 1 ? board.blackPrisoners : board.whitePrisoners;
  const theirs = board.turn === 1 ? board.whitePrisoners : board.blackPrisoners;
  const lead = mine - theirs;
  return [...own, ...opponent, Number(board.passes === 1), Number(board.turn === 1), Number(lead >= 1), Number(lead >= 3), Number(lead <= -1), Number(lead <= -3)];
}
function score() {
  let black = board.blackPrisoners;
  let white = board.whitePrisoners + KOMI;
  const visited = new Set();
  for (let start = 0; start < AREA; start += 1) {
    if (board.cells[start] || visited.has(start)) continue;
    const region = new Set([start]);
    const borders = new Set();
    const stack = [start];
    visited.add(start);
    while (stack.length) {
      for (const neighbor of neighbors[stack.pop()]) {
        if (board.cells[neighbor]) borders.add(board.cells[neighbor]);
        else if (!visited.has(neighbor)) { visited.add(neighbor); region.add(neighbor); stack.push(neighbor); }
      }
    }
    if (borders.size === 1 && borders.has(1)) black += region.size;
    if (borders.size === 1 && borders.has(-1)) white += region.size;
  }
  return black - white;
}
function modelMove() {
  if (!goModel || board.turn !== -1 || board.passes >= 2) return;
  const output = infer(goModel, features());
  const scores = output.slice(0, 50).map((high, index) => high * 16 + output[50 + index]);
  const legal = scores.map((value, move) => candidate(move) ? value : -1);
  const best = Math.max(...legal);
  const moves = legal.map((value, move) => value === best ? move : -1).filter((move) => move >= 0);
  play(moves[Math.floor(Math.random() * moves.length)]);
}
function drawBoard() {
  const scale = canvas.width / 560;
  context.setTransform(scale, 0, 0, scale, 0, 0);
  context.clearRect(0, 0, 560, 560);
  context.fillStyle = "#d9a75f";
  context.fillRect(0, 0, 560, 560);
  const margin = 55;
  const step = 75;
  context.strokeStyle = "#49351f";
  context.lineWidth = 2;
  const edge = margin + (SIZE - 1) * step;
  for (let index = 0; index < SIZE; index += 1) {
    const offset = margin + index * step;
    context.beginPath(); context.moveTo(margin, offset); context.lineTo(edge, offset); context.stroke();
    context.beginPath(); context.moveTo(offset, margin); context.lineTo(offset, edge); context.stroke();
  }
  board.cells.forEach((cell, index) => {
    if (!cell) return;
    const row = Math.floor(index / SIZE);
    const column = index % SIZE;
    context.beginPath();
    context.arc(margin + column * step, margin + row * step, 31, 0, Math.PI * 2);
    context.fillStyle = cell === 1 ? "#181a19" : "#f5f5f2";
    context.fill();
    context.strokeStyle = cell === 1 ? "#050505" : "#a6aaa7";
    context.stroke();
  });
  document.querySelector("#go-turn").textContent = board.passes >= 2 ? "Game over" : board.turn === 1 ? "Black" : "White";
  document.querySelector("#go-prisoners").textContent = `${board.blackPrisoners} / ${board.whitePrisoners}`;
  const currentScore = score();
  document.querySelector("#go-score").textContent = currentScore > 0 ? `Black +${currentScore}` : `White +${-currentScore}`;
  document.querySelector("#go-status").textContent = board.passes >= 2 ? `Final estimate: ${currentScore > 0 ? "Black" : "White"} by ${Math.abs(currentScore)}` : "You are Black";
}
canvas.addEventListener("click", (event) => {
  if (board.turn !== 1 || board.passes >= 2) return;
  const bounds = canvas.getBoundingClientRect();
  const x = (event.clientX - bounds.left) * 560 / bounds.width;
  const y = (event.clientY - bounds.top) * 560 / bounds.height;
  const column = Math.round((x - 55) / 75);
  const row = Math.round((y - 55) / 75);
  if (column < 0 || column >= SIZE || row < 0 || row >= SIZE) return;
  const centerX = 55 + column * 75;
  const centerY = 55 + row * 75;
  if (Math.hypot(x - centerX, y - centerY) > 34) return;
  if (play(row * SIZE + column)) setTimeout(modelMove, 120);
});
document.querySelector("#go-pass").addEventListener("click", () => {
  if (board.turn === 1 && play(PASS)) setTimeout(modelMove, 120);
});
document.querySelector("#go-new").addEventListener("click", () => { board = freshBoard(); history = []; drawBoard(); });
document.querySelector("#go-undo").addEventListener("click", () => {
  if (history.length) board = history.pop();
  if (history.length && board.turn === -1) board = history.pop();
  drawBoard();
});

async function start() {
  board = freshBoard(); history = []; drawBoard();
  try {
    [digitModel, goModel] = await Promise.all([loadModel("models/digits.json"), loadModel("models/go.json")]);
    document.querySelector("#digit-status").textContent = `${digitModel.metadata.timing_seconds.toFixed(1)} s in Minecraft`;
    document.querySelector("#go-status").textContent = `You are Black · ${goModel.metadata.timing_seconds.toFixed(1)} s per move`;
  } catch (error) {
    document.querySelector("#digit-status").textContent = error.message;
    document.querySelector("#go-status").textContent = error.message;
  }
}
start();
