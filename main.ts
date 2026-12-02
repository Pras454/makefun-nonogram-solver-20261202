// Nonogram solver for nonogram-solver-01: exact line solving by dynamic programming,
// full probing (each unknown cell tried both ways), then depth-first search with
// probing at every node. Work is budgeted in line solves, never by the clock, so
// two executions write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0;
const F = 1;
const E = 2;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// Scratch buffers for solveLine, sized once for the longest line seen.
let scratch = null;
function getScratch(L, k) {
  if (!scratch || scratch.L < L || scratch.k < k) {
    scratch = {
      L: Math.max(L, 128),
      k: Math.max(k, 64),
      emptyBefore: new Int32Array(129),
      filledBefore: new Int32Array(129),
      fwd: new Uint8Array(65 * 129),
      bwd: new Uint8Array(65 * 130),
      canEmpty: new Uint8Array(128),
      fillMark: new Int32Array(129),
    };
  }
  return scratch;
}

// Exact line solver: writes into `out` the cells every consistent arrangement
// agrees on; returns false when no arrangement fits the clue.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const s = getScratch(L, k);
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = s;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === E ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === F ? 1 : 0);
  }
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
      const st = i - len;
      if (!ok && st >= 0 && emptyBefore[i] - emptyBefore[st] === 0) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== F && fwd[prev + st - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== F && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    fillMark[c] = 0;
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  fillMark[L] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (emptyBefore[st + len] - emptyBefore[st] !== 0) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== F && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === F) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClueOf(col), cols[x])) return false;
  }
  return true;
}

// Line solving to a fixed point with a dirty-line queue. Returns {status, work};
// work counts line solves. `bufs` holds reusable buffers sized for the puzzle.
function makeBufs(puzzle) {
  const { width: W, height: H } = puzzle;
  return {
    rowBuf: new Int8Array(W),
    rowOut: new Int8Array(W),
    colBuf: new Int8Array(H),
    colOut: new Int8Array(H),
    rowDirty: new Uint8Array(H),
    colDirty: new Uint8Array(W),
    changedRow: new Uint8Array(H),
    changedCol: new Uint8Array(W),
    queue: new Int32Array(W + H + 5),
  };
}

function lineSolve(puzzle, grid, budget, bufs, seedRow = -1, seedCol = -1) {
  const { width: W, height: H, rows, cols } = puzzle;
  const { rowBuf, rowOut, colBuf, colOut, rowDirty, colDirty, changedRow, changedCol, queue } = bufs;
  rowDirty.fill(0);
  colDirty.fill(0);
  changedRow.fill(0);
  changedCol.fill(0);
  let qh = 0;
  let qt = 0;
  const pushRow = (y) => {
    if (!rowDirty[y]) {
      rowDirty[y] = 1;
      queue[qt++] = y;
    }
  };
  const pushCol = (x) => {
    if (!colDirty[x]) {
      colDirty[x] = 1;
      queue[qt++] = H + x;
    }
  };
  if (seedRow < 0 && seedCol < 0) {
    for (let y = 0; y < H; y++) pushRow(y);
    for (let x = 0; x < W; x++) pushCol(x);
  } else {
    if (seedRow >= 0) pushRow(seedRow);
    if (seedCol >= 0) pushCol(seedCol);
  }
  let work = 0;
  while (qh < qt) {
    const item = queue[qh++];
    if (item < H) {
      const y = item;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === U) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          changedRow[y] = 1;
          changedCol[x] = 1;
          pushCol(x);
        }
      }
    } else {
      const x = item - H;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === U) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          changedRow[y] = 1;
          changedCol[x] = 1;
          pushRow(y);
        }
      }
    }
    if (qt > queue.length - (W + H)) {
      // compact the queue
      queue.copyWithin(0, qh, qt);
      qt -= qh;
      qh = 0;
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

function trial(puzzle, grid, cell, value, budget, bufs) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W } = puzzle;
  const r = lineSolve(puzzle, g, budget, bufs, (cell / W) | 0, cell % W);
  return { grid: g, status: r.status, work: r.work };
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) n++;
  return n;
}

// Probing: line solving, then unknown cells in lines that changed are tried
// both ways. A value that contradicts is ruled out; cells both trials agree
// on are set. Passes repeat over the lines the last pass changed.
function probe(puzzle, grid, budget, bufs, seedCell = -1) {
  const { width: W, height: H } = puzzle;
  let work = 0;
  let r = seedCell >= 0 ? lineSolve(puzzle, grid, budget, bufs, (seedCell / W) | 0, seedCell % W) : lineSolve(puzzle, grid, budget, bufs);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  const candRow = new Uint8Array(H);
  const candCol = new Uint8Array(W);
  if (seedCell < 0) {
    candRow.fill(1);
    candCol.fill(1);
  } else {
    candRow.set(bufs.changedRow);
    candCol.set(bufs.changedCol);
    candRow[(seedCell / W) | 0] = 1;
    candCol[seedCell % W] = 1;
  }
  const nextRow = new Uint8Array(H);
  const nextCol = new Uint8Array(W);
  const markChanged = (before) => {
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== before[i]) {
        nextRow[(i / W) | 0] = 1;
        nextCol[i % W] = 1;
      }
    }
  };
  for (let pass = 0; ; pass++) {
    nextRow.fill(0);
    nextCol.fill(0);
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== U) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      if (!candRow[y] && !candCol[x]) continue;
      const a = trial(puzzle, grid, cell, F, budget - work, bufs);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, cell, E, budget - work, bufs);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        const before = grid.slice();
        grid.set(b.grid);
        markChanged(before);
        changed = true;
      } else if (b.status === 'contradiction') {
        const before = grid.slice();
        grid.set(a.grid);
        markChanged(before);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            nextRow[(i / W) | 0] = 1;
            nextCol[i % W] = 1;
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(puzzle, grid, budget - work, bufs);
          work += r.work;
          for (let yy = 0; yy < H; yy++) if (bufs.changedRow[yy]) nextRow[yy] = 1;
          for (let xx = 0; xx < W; xx++) if (bufs.changedCol[xx]) nextCol[xx] = 1;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
    if (!moved) return { status: 'stuck', work };
    candRow.set(nextRow);
    candCol.set(nextCol);
  }
}

// Branch cell: the unknown cell whose row and column together hold the fewest
// unknown cells (the most constrained crossing).
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === U) {
        rowU[y]++;
        colU[x]++;
      }
    }
  }
  let best = -1;
  let bestScore = Infinity;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== U) continue;
      const score = rowU[y] + colU[x];
      if (score < bestScore) {
        bestScore = score;
        best = y * W + x;
      }
    }
  }
  return best;
}

// Depth-first search with probing at every node, inside a work budget.
function search(puzzle, budget, bufs) {
  let work = 0;
  let out = false;
  let solution = null;
  const visit = (grid, seedCell) => {
    if (out || solution) return;
    const r = probe(puzzle, grid, budget - work, bufs, seedCell);
    work += r.work;
    if (work > budget) {
      out = true;
      return;
    }
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') {
      solution = grid;
      return;
    }
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return;
    // Order values by a cheap line-solving trial: fewer unknowns left first.
    const tf = trial(puzzle, grid, cell, F, budget - work, bufs);
    work += tf.work;
    const te = trial(puzzle, grid, cell, E, budget - work, bufs);
    work += te.work;
    if (work > budget) {
      out = true;
      return;
    }
    const order = countUnknown(tf.grid) <= countUnknown(te.grid) ? [F, E] : [E, F];
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      visit(g, cell);
      if (out || solution) return;
    }
  };
  visit(new Int8Array(puzzle.width * puzzle.height), -1);
  return { solution, work };
}

function solvePuzzle(puzzle, budget) {
  const bufs = makeBufs(puzzle);
  const { solution, work } = search(puzzle, budget, bufs);
  if (solution) return { grid: solution, work };
  // Budget spent without a solution: answer with the propagated partial grid.
  const grid = new Int8Array(puzzle.width * puzzle.height);
  lineSolve(puzzle, grid, budget, bufs);
  return { grid, work };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// One deterministic work budget for the whole set. Smaller puzzles are solved
// first so the large ones cannot starve them; a second pass gives whatever
// budget remains to the puzzles still unsolved, smallest first.
const TOTAL_BUDGET = 1700000;
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
const order = puzzles.map((p, i) => i).sort((a, b) => puzzles[a].width * puzzles[a].height - puzzles[b].width * puzzles[b].height || a - b);
const grids = new Array(ids.length);
const solved = new Array(ids.length).fill(false);
let remaining = TOTAL_BUDGET;
for (const i of order) {
  const puzzle = puzzles[i];
  const cells = puzzle.width * puzzle.height;
  const cap = cells <= 900 ? 250000 : cells <= 2500 ? 900000 : 20000;
  const { grid, work } = solvePuzzle(puzzle, Math.min(cap, remaining));
  remaining -= work;
  grids[i] = grid;
  solved[i] = verify(puzzle, grid);
}
for (const roundCap of [1500000]) {
  for (const i of order) {
    if (solved[i] || remaining <= 0) continue;
    const puzzle = puzzles[i];
    if (puzzle.width * puzzle.height > 2500) continue;
    const { grid, work } = solvePuzzle(puzzle, Math.min(roundCap, remaining));
    remaining -= work;
    if (verify(puzzle, grid)) {
      grids[i] = grid;
      solved[i] = true;
    }
  }
}
for (const roundCap of [250000, 750000]) {
  for (const i of order) {
    if (solved[i] || remaining <= 0) continue;
    const puzzle = puzzles[i];
    const { grid, work } = solvePuzzle(puzzle, Math.min(roundCap, remaining));
    remaining -= work;
    if (verify(puzzle, grid)) {
      grids[i] = grid;
      solved[i] = true;
    }
  }
}
for (let i = 0; i < ids.length; i++) {
  const puzzle = puzzles[i];
  const grid = grids[i];
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === F ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(O, ids[i]), { recursive: true });
  writeFileSync(join(O, ids[i], 'solution.txt'), lines.join('\n') + '\n');
}
