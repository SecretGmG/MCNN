//! Dependency-free exact rules and iterative-deepening alpha-beta service.
use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::sync::OnceLock;

const ORDER: [usize; 7] = [3, 2, 4, 1, 5, 0, 6];
const MATE: i32 = 100_000;
const INF: i32 = 1_000_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Board {
    stones: [u64; 2],
    turn: usize,
}

impl Board {
    fn parse(text: &str, turn: &str) -> Result<Self, String> {
        let side = match turn {
            "1" => 0,
            "-1" => 1,
            _ => return Err("invalid turn".into()),
        };
        let cols: Vec<_> = text.split('|').collect();
        if cols.len() != 7 {
            return Err("expected seven columns".into());
        }
        let mut board = Board {
            stones: [0; 2],
            turn: side,
        };
        for (c, col) in cols.iter().enumerate() {
            if *col == "-" {
                continue;
            }
            if col.len() > 6 || col.is_empty() {
                return Err("invalid column height".into());
            }
            for (r, value) in col.chars().enumerate() {
                let owner = match value {
                    'x' => 0,
                    'o' => 1,
                    _ => return Err("invalid chip".into()),
                };
                board.stones[owner] |= 1 << (7 * c + r);
            }
        }
        Ok(board)
    }
    fn encode(self) -> String {
        (0..7)
            .map(|c| {
                let h = ((self.stones[0] | self.stones[1]) >> (7 * c) & 63).count_ones();
                if h == 0 {
                    return "-".to_string();
                }
                (0..h)
                    .map(|r| {
                        if self.stones[0] & (1 << (7 * c + r)) != 0 {
                            'x'
                        } else {
                            'o'
                        }
                    })
                    .collect()
            })
            .collect::<Vec<String>>()
            .join("|")
    }
    fn legal(self, col: usize) -> bool {
        col < 7 && (self.stones[0] | self.stones[1]) & (1 << (7 * col + 5)) == 0
    }
    fn occupied(self) -> u32 {
        (self.stones[0] | self.stones[1]).count_ones()
    }
    fn winning_cells(bits: u64) -> u64 {
        let mut result = 0;
        for d in [1, 7, 6, 8] {
            let starts = bits & (bits >> d) & (bits >> (2 * d)) & (bits >> (3 * d));
            result |= starts | (starts << d) | (starts << (2 * d)) | (starts << (3 * d));
        }
        result
    }
    fn terminal_present(self) -> bool {
        self.occupied() == 42 || self.stones.iter().any(|&b| Self::winning_cells(b) != 0)
    }
    // Return winner index, 2 for draw, or None. Resolve terminal children BEFORE
    // TT lookup: two different last columns can resolve the same double-win board differently.
    fn play(self, col: usize) -> Result<(Self, Option<usize>), String> {
        if !self.legal(col) {
            return Err("illegal column".into());
        }
        let mask = 63u64 << (7 * col);
        let mut next = self;
        for p in 0..2 {
            next.stones[p] = (self.stones[p] & !mask) | ((self.stones[p] << 1) & mask);
        }
        next.stones[self.turn] |= 1 << (7 * col);
        next.turn ^= 1;
        let wins = [
            Self::winning_cells(next.stones[0]),
            Self::winning_cells(next.stones[1]),
        ];
        let winner = match (wins[0] != 0, wins[1] != 0) {
            (true, false) => Some(0),
            (false, true) => Some(1),
            (true, true) => {
                let participants = (wins[0] | wins[1]) & mask;
                if participants == 0 {
                    return Err("invalid terminal ancestry".into());
                }
                let highest = 63 - participants.leading_zeros();
                Some(if next.stones[0] & (1 << highest) != 0 {
                    0
                } else {
                    1
                })
            }
            _ => {
                if next.occupied() == 42 {
                    Some(2)
                } else {
                    None
                }
            }
        };
        Ok((next, winner))
    }
}

fn lines() -> &'static Vec<u64> {
    static LINES: OnceLock<Vec<u64>> = OnceLock::new();
    LINES.get_or_init(|| {
        let mut out = Vec::new();
        for c in 0..7i32 {
            for r in 0..6i32 {
                for (dc, dr) in [(1, 0), (0, 1), (1, 1), (1, -1)] {
                    if (0..7).contains(&(c + 3 * dc)) && (0..6).contains(&(r + 3 * dr)) {
                        out.push(
                            (0..4)
                                .map(|i| 1u64 << (7 * (c + i * dc) + r + i * dr))
                                .sum(),
                        );
                    }
                }
            }
        }
        out
    })
}
fn evaluate(board: Board) -> i32 {
    let mut score = 0;
    let weights = [0, 1, 8, 48, 0];
    for &line in lines() {
        let ours = (board.stones[board.turn] & line).count_ones() as usize;
        let theirs = (board.stones[board.turn ^ 1] & line).count_ones() as usize;
        if theirs == 0 {
            score += weights[ours];
        }
        if ours == 0 {
            score -= weights[theirs];
        }
    }
    for c in 0..7i32 {
        let mask = 63 << (7 * c);
        let importance = 3 - (c - 3).abs();
        score += importance
            * ((board.stones[board.turn] & mask).count_ones() as i32
                - (board.stones[board.turn ^ 1] & mask).count_ones() as i32);
    }
    score
}

#[derive(Clone, Copy)]
struct Entry {
    depth: u8,
    score: i32,
    bound: i8,
    best: usize,
}
struct Search {
    budget: u64,
    nodes: u64,
    table: HashMap<Board, Entry>,
}
impl Search {
    fn negamax(
        &mut self,
        board: Board,
        terminal: Option<usize>,
        depth: u8,
        ply: i32,
        mut alpha: i32,
        mut beta: i32,
    ) -> Result<(i32, usize), ()> {
        if self.nodes >= self.budget {
            return Err(());
        }
        self.nodes += 1;
        if let Some(winner) = terminal {
            return Ok((
                if winner == 2 {
                    0
                } else if winner == board.turn {
                    MATE - ply
                } else {
                    -MATE + ply
                },
                7,
            ));
        }
        if depth == 0 {
            return Ok((evaluate(board), 7));
        }
        let original_alpha = alpha;
        let original_beta = beta;
        let cached = self.table.get(&board).copied();
        if let Some(entry) = cached
            && entry.depth >= depth
        {
            if entry.bound == 0 {
                return Ok((entry.score, entry.best));
            }
            if entry.bound > 0 {
                alpha = alpha.max(entry.score);
            } else {
                beta = beta.min(entry.score);
            }
            if alpha >= beta {
                return Ok((entry.score, entry.best));
            }
        }
        let mut moves = ORDER.to_vec();
        if let Some(entry) = cached
            && let Some(i) = moves.iter().position(|&c| c == entry.best)
        {
            moves.swap(0, i);
        }
        let mut best_score = -INF;
        let mut best_move = 7;
        for col in moves {
            if !board.legal(col) {
                continue;
            }
            let (next, outcome) = board.play(col).expect("legal nonterminal child");
            let score = -self
                .negamax(next, outcome, depth - 1, ply + 1, -beta, -alpha)?
                .0;
            if score > best_score {
                best_score = score;
                best_move = col;
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }
        let bound = if best_score <= original_alpha {
            -1
        } else if best_score >= original_beta {
            1
        } else {
            0
        };
        self.table.insert(
            board,
            Entry {
                depth,
                score: best_score,
                bound,
                best: best_move,
            },
        );
        Ok((best_score, best_move))
    }
    fn run(board: Board, budget: u64) -> (usize, u64, u8, i32, bool) {
        let mut search = Search {
            budget,
            nodes: 0,
            table: HashMap::new(),
        };
        let mut best = ORDER.into_iter().find(|&c| board.legal(c)).unwrap();
        let mut score = 0;
        let mut completed = 0;
        let remaining = (42 - board.occupied()) as u8;
        for depth in 1..=remaining {
            match search.negamax(board, None, depth, 0, -INF, INF) {
                Ok((value, col)) => {
                    score = value;
                    best = col;
                    completed = depth;
                }
                Err(_) => break,
            }
            if score.abs() >= MATE - 42 {
                break;
            }
        }
        (
            best,
            search.nodes,
            completed,
            score,
            completed == remaining || score.abs() >= MATE - 42,
        )
    }
}
fn handle(line: &str) -> Result<String, String> {
    let p: Vec<_> = line.split_whitespace().collect();
    match p.as_slice() {
        ["search", budget, turn, position] => {
            let board = Board::parse(position, turn)?;
            if board.terminal_present() {
                return Err("terminal position".into());
            }
            let budget: u64 = budget.parse().map_err(|_| "invalid budget")?;
            if budget == 0 {
                return Err("budget must be positive".into());
            }
            let (m, n, d, s, solved) = Search::run(board, budget);
            Ok(format!("move {m} {n} {d} {s} {}", u8::from(solved)))
        }
        ["step", turn, position, col] => {
            let board = Board::parse(position, turn)?;
            if board.terminal_present() {
                return Err("terminal position".into());
            }
            let col: usize = col.parse().map_err(|_| "invalid column")?;
            let (next, outcome) = board.play(col)?;
            let result = match outcome {
                None => 2,
                Some(0) => 1,
                Some(1) => -1,
                _ => 0,
            };
            Ok(format!(
                "state {} {} {result}",
                next.encode(),
                if next.turn == 0 { 1 } else { -1 }
            ))
        }
        _ => Err("expected search BUDGET TURN COLUMNS or step TURN COLUMNS COLUMN".into()),
    }
}
fn main() {
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    for line in stdin.lock().lines() {
        let result = match line {
            Ok(line) => handle(&line).unwrap_or_else(|e| format!("error {e}")),
            Err(_) => break,
        };
        writeln!(stdout, "{result}").unwrap();
        stdout.flush().unwrap();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn line_count() {
        assert_eq!(lines().len(), 69);
    }
    #[test]
    fn simultaneous_and_self_loss() {
        let b = Board::parse("xoxxoo|oxoxo|oxxo|xox|xxoox|-|-", "-1").unwrap();
        assert_eq!(b.play(3).unwrap().1, Some(0));
    }
    #[test]
    fn budget_and_initial_move() {
        let b = Board::parse("-|-|-|-|-|-|-", "1").unwrap();
        let (col, n, _, _, _) = Search::run(b, 10000);
        assert!(col < 7);
        assert!(n <= 10000);
    }
}
