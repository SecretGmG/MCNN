export const SIZE = 7;
const AREA = 49;
export const PASS = 49;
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
export function freshBoard() {
  return {
    cells: new Array(AREA).fill(0),
    turn: 1,
    passes: 0,
    blackPrisoners: 0,
    whitePrisoners: 0,
    seen: ["0".repeat(AREA)],
  };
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
export function candidate(board, move) {
  if (!Number.isInteger(move) || board.passes >= 2) return null;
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
      opponent.stones.forEach((stone) => {
        cells[stone] = 0;
      });
    }
  }
  if (!group(cells, move).liberties.size || board.seen.includes(cells.join("")))
    return null;
  return { cells, captured };
}
export function features(board) {
  const own = board.cells.map((cell) => Number(cell === board.turn));
  const opponent = board.cells.map((cell) => Number(cell === -board.turn));
  const mine = board.turn === 1 ? board.blackPrisoners : board.whitePrisoners;
  const theirs = board.turn === 1 ? board.whitePrisoners : board.blackPrisoners;
  const lead = mine - theirs;
  return [
    ...own,
    ...opponent,
    Number(board.passes === 1),
    Number(board.turn === 1),
    Number(lead >= 1),
    Number(lead >= 3),
    Number(lead <= -1),
    Number(lead <= -3),
  ];
}
export function score(board) {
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
        else if (!visited.has(neighbor)) {
          visited.add(neighbor);
          region.add(neighbor);
          stack.push(neighbor);
        }
      }
    }
    if (borders.size === 1 && borders.has(1)) black += region.size;
    if (borders.size === 1 && borders.has(-1)) white += region.size;
  }
  return black - white;
}

export function afterMove(board, move) {
  const result = candidate(board, move);
  if (!result) return null;
  return {
    cells: result.cells,
    seen: [...board.seen, result.cells.join("")],
    turn: -board.turn,
    passes: move === PASS ? board.passes + 1 : 0,
    blackPrisoners:
      board.blackPrisoners + (board.turn === 1 ? result.captured : 0),
    whitePrisoners:
      board.whitePrisoners + (board.turn === -1 ? result.captured : 0),
    last: move,
  };
}
export function chooseMove(board, output, random = Math.random) {
  const count = AREA + 1;
  if (output.length < 2 * count) throw new Error("Incomplete Go policy");
  let best = -1;
  const moves = [];
  for (let move = 0; move < count; move++) {
    const value = output[move] * 16 + output[count + move];
    if (value < best || !candidate(board, move)) continue;
    if (value > best) {
      moves.length = 0;
      best = value;
    }
    moves.push(move);
  }
  return moves[Math.floor(random() * moves.length)];
}
