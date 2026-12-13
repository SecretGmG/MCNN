import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { infer } from "../app/inference.js";
import {
  PASS,
  afterMove,
  features,
  freshBoard,
  chooseMove,
  score,
} from "../app/rules.js";

test("strict integer thresholds and checked input width", () => {
  const m = {
    input_size: 2,
    layers: [{ weights: [[3, -2]], thresholds: [[0, 1, 2, 3]] }],
  };
  assert.deepEqual(infer(m, [1, 1]), [1]);
  assert.deepEqual(infer(m, [1, 0]), [3]);
  assert.throws(() => infer(m, [1]), /size/);
});

test("capture, suicide and repeated positions leave history intact", () => {
  const start = freshBoard();
  const turn = afterMove(afterMove(start, 1), 0);
  const capture = afterMove(turn, 7);
  assert.equal(capture.cells[0], 0);
  assert.equal(turn.cells[0], -1);
  assert.equal(capture.blackPrisoners, 1);
  assert.equal(afterMove(capture, 0), null);
  assert.equal(afterMove(turn, 1), null);
  assert.equal(afterMove({ ...turn, seen: capture.seen }, 7), null);
  assert.equal(features(capture).length, 104);
});

test("pass policy reads both nibbles and the second pass ends the game", () => {
  const board = afterMove(freshBoard(), 0);
  const policy = new Array(100).fill(0);
  policy[0] = 15; // occupied
  policy[1] = 1;
  policy[PASS] = 1;
  policy[50 + PASS] = 1;
  assert.equal(chooseMove(board, policy), PASS);
  const done = afterMove(afterMove(freshBoard(), PASS), PASS);
  assert.equal(score(done), -7.5);
  assert.equal(afterMove(done, 0), null);
});

test("both shipped models accept their UI features", () => {
  const read = (name) =>
    JSON.parse(
      readFileSync(
        new URL("../app/models/" + name + ".json", import.meta.url),
        "utf8",
      ),
    );
  const digits = infer(read("digits"), new Array(144).fill(0));
  assert.ok(
    digits.length >= 10 &&
      digits.every((v) => Number.isInteger(v) && v >= 0 && v <= 15),
  );
  const board = afterMove(freshBoard(), 24);
  const policy = infer(read("go"), features(board));
  assert.ok(
    afterMove(
      board,
      chooseMove(board, policy, () => 0),
    ),
  );
});
