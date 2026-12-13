import { infer, loadModel } from "./inference.js";
import {
  SIZE,
  PASS,
  afterMove,
  freshBoard,
  features,
  score,
  chooseMove,
} from "./rules.js";

const canvas = document.querySelector("#go-board");
const context = canvas.getContext("2d");
const status = document.querySelector("#go-status");
const pass = document.querySelector("#go-pass");
const undo = document.querySelector("#go-undo");
let goModel;
let board = freshBoard();
const history = [];
let reply;
let loadError;

function humanMove(move) {
  if (!goModel || board.turn !== 1) return;
  const next = afterMove(board, move);
  if (!next) {
    status.textContent = "Illegal move. Try another intersection.";
    return;
  }
  history.push(board);
  board = next;
  drawBoard();
  if (board.passes < 2)
    reply = setTimeout(() => {
      const move = chooseMove(board, infer(goModel, features(board)));
      board = afterMove(board, move);
      drawBoard();
    }, 120);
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
    context.beginPath();
    context.moveTo(margin, offset);
    context.lineTo(edge, offset);
    context.stroke();
    context.beginPath();
    context.moveTo(offset, margin);
    context.lineTo(offset, edge);
    context.stroke();
  }
  board.cells.forEach((cell, index) => {
    if (!cell) return;
    const row = Math.floor(index / SIZE);
    const column = index % SIZE;
    context.beginPath();
    context.arc(
      margin + column * step,
      margin + row * step,
      31,
      0,
      Math.PI * 2,
    );
    context.fillStyle = cell === 1 ? "#181a19" : "#f5f5f2";
    context.fill();
    context.strokeStyle = cell === 1 ? "#050505" : "#a6aaa7";
    context.stroke();
    if (index === board.last) {
      context.beginPath();
      context.arc(
        margin + column * step,
        margin + row * step,
        7,
        0,
        Math.PI * 2,
      );
      context.fillStyle = cell === 1 ? "#ffffff" : "#085c49";
      context.fill();
    }
  });
  document.querySelector("#go-turn").textContent =
    board.passes >= 2 ? "Game over" : board.turn === 1 ? "Black" : "White";
  document.querySelector("#go-prisoners").textContent =
    `${board.blackPrisoners} / ${board.whitePrisoners}`;
  const currentScore = score(board);
  document.querySelector("#go-score").textContent =
    currentScore > 0 ? `Black +${currentScore}` : `White +${-currentScore}`;

  undo.disabled = !history.length;
  pass.disabled = !goModel || board.turn !== 1 || board.passes >= 2;
  status.textContent =
    loadError ??
    (!goModel
      ? "Loading model…"
      : board.passes >= 2
        ? "Game over · " + document.querySelector("#go-score").textContent
        : board.turn === -1
          ? "White is thinking…"
          : board.last === PASS
            ? "White passed · your turn"
            : "You play Black · " +
              goModel.metadata.timing_seconds.toFixed(1) +
              " s per move in Minecraft");
}
canvas.addEventListener("click", (event) => {
  if (!goModel || board.turn !== 1 || board.passes >= 2) return;
  const bounds = canvas.getBoundingClientRect();
  const x = ((event.clientX - bounds.left) * 560) / bounds.width;
  const y = ((event.clientY - bounds.top) * 560) / bounds.height;
  const column = Math.round((x - 55) / 75);
  const row = Math.round((y - 55) / 75);
  if (column < 0 || column >= SIZE || row < 0 || row >= SIZE) return;
  const centerX = 55 + column * 75;
  const centerY = 55 + row * 75;
  if (Math.hypot(x - centerX, y - centerY) > 34) return;

  humanMove(row * SIZE + column);
});
pass.onclick = () => humanMove(PASS);
undo.onclick = () => {
  clearTimeout(reply);
  board = history.pop() ?? board;
  drawBoard();
};
document.querySelector("#go-new").onclick = () => {
  clearTimeout(reply);
  board = freshBoard();
  history.length = 0;
  drawBoard();
};
drawBoard();
loadModel("models/go.json")
  .then((model) => {
    goModel = model;
  })
  .catch((error) => {
    loadError = error.message;
  })
  .finally(drawBoard);
