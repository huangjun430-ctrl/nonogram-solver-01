// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Pure Node builtins, no network, no clock, no randomness: fully deterministic.
// Strategy:
//  1. Exact line solving by prefix/suffix DP (forced cells over all placements
//     consistent with the known cells), iterated to a fixpoint.
//  2. Deterministic backtracking search. Branch line: fewest unknowns. If it
//     has few placements, branch over the whole placements; else branch on a
//     single cell chosen by placement marginals (fail-first: the most skewed
//     cell, rare value first).
//  3. If plain search stalls, restart from scratch with single-cell probing
//     (try both values of a cell; a contradiction forces the other value)
//     run to a fixpoint, then search again.
// All budgets are counted in nodes / probes (work), never in wall time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Parse one clue line: '' or '0' means no blocks.
function parseClue(line) {
  const t = line.trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}

// Fill ctx.canFill/canEmpty/badFill/badEmpty for one line. Returns [n, B].
function lineSetup(clues, known, ctx) {
  const n = known.length;
  const B = clues.length;
  const { canFill, canEmpty, badFill, badEmpty } = ctx;
  for (let i = 0; i < n; i++) {
    canFill[i] = known[i] === 2 ? 0 : 1;
    canEmpty[i] = known[i] === 1 ? 0 : 1;
  }
  badFill[0] = 0;
  badEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    badFill[i + 1] = badFill[i] + (canFill[i] ? 0 : 1);
    badEmpty[i + 1] = badEmpty[i] + (canEmpty[i] ? 0 : 1);
  }
  return [n, B];
}

// Solve one line exactly.
// clues: array of block lengths. known: Int8Array length n (0 unknown, 1 filled, 2 empty).
// Returns ctx.forced (Int8Array length n: 0 unknown, 1 filled, 2 empty) or null on contradiction.
// All working buffers live in ctx and are reused across calls (no allocation here).
function lineSolve(clues, known, ctx) {
  const [n, B] = lineSetup(clues, known, ctx);
  const W = B + 1; // stride
  const { pref, suff, prefU, canFill, canEmpty, badFill, forced, diff } = ctx;
  const rangeFill = (a, b) => badFill[b + 1] - badFill[a] === 0; // [a..b] all fillable

  // pref[i*(B+1)+b]: first b blocks fit in [0..i) with cell i-1 empty (or i==0).
  pref.fill(0, 0, (n + 1) * W);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    const row = i * W;
    const prev = (i - 1) * W;
    pref[row] = pref[prev] && canEmpty[i - 1] ? 1 : 0;
    for (let b = 1; b <= B; b++) {
      let v = 0;
      if (canEmpty[i - 1] && pref[prev + b]) v = 1;
      const L = clues[b - 1];
      const s = i - L - 1; // block b-1 occupies [s..i-2]
      if (s >= 0 && pref[s * W + (b - 1)] && canEmpty[i - 1] && rangeFill(s, s + L - 1)) v = 1;
      pref[row + b] = v;
    }
  }
  // suff[i*(B+1)+b]: blocks b.. fit in [i..n), entering with cell i-1 empty (or i==0).
  suff.fill(0, 0, (n + 1) * W);
  suff[n * W + B] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * W;
    const next = (i + 1) * W;
    suff[row + B] = canEmpty[i] && suff[next + B] ? 1 : 0;
    for (let b = B - 1; b >= 0; b--) {
      let v = 0;
      if (canEmpty[i] && suff[next + b]) v = 1;
      const L = clues[b];
      const e = i + L; // cell after the block
      if (e <= n && rangeFill(i, i + L - 1)) {
        if (e === n) {
          if (b + 1 === B) v = 1;
        } else if (canEmpty[e] && suff[(e + 1) * W + (b + 1)]) {
          v = 1;
        }
      }
      suff[row + b] = v;
    }
  }
  if (!suff[0]) return null; // no placement consistent with the known cells

  // prefU[i*(B+1)+b]: first b blocks fit in [0..i) (no trailing-empty requirement).
  // Needed to test "cell j can be empty": a block may end exactly at j-1.
  prefU.fill(0, 0, (n + 1) * W);
  prefU[0] = 1;
  for (let i = 1; i <= n; i++) {
    const row = i * W;
    const prev = (i - 1) * W;
    prefU[row] = prefU[prev] && canEmpty[i - 1] ? 1 : 0;
    for (let b = 1; b <= B; b++) {
      let v = 0;
      if (canEmpty[i - 1] && prefU[prev + b]) v = 1;
      const L = clues[b - 1];
      const s = i - L; // block b-1 occupies [s..i-1]
      if (s >= 0 && rangeFill(s, i - 1)) {
        let pre = 0;
        if (s === 0) pre = prefU[b - 1];
        else if (canEmpty[s - 1] && prefU[(s - 1) * W + (b - 1)]) pre = 1;
        if (pre) v = 1;
      }
      prefU[row + b] = v;
    }
  }

  diff.fill(0, 0, n + 1);
  for (let b = 0; b < B; b++) {
    const L = clues[b];
    for (let s = 0; s + L <= n; s++) {
      if (!pref[s * W + b]) continue;
      if (!rangeFill(s, s + L - 1)) continue;
      const e = s + L;
      let ok = false;
      if (e === n) ok = b + 1 === B;
      else if (canEmpty[e] && suff[(e + 1) * W + (b + 1)]) ok = true;
      if (ok) {
        diff[s]++;
        diff[e]--;
      }
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += diff[j];
    const fillable = run > 0;
    let emptyable = false;
    for (let b = 0; b <= B; b++) {
      if (prefU[j * W + b] && suff[(j + 1) * W + b]) {
        emptyable = true;
        break;
      }
    }
    if (fillable && !emptyable) forced[j] = 1;
    else if (emptyable && !fillable) forced[j] = 2;
    else if (!fillable && !emptyable) return null;
    else forced[j] = 0;
  }
  return forced;
}

const COUNT_CAP = 1000;

// Count the valid placements of one line (capped at COUNT_CAP).
function lineCount(clues, known, ctx) {
  const [n, B] = lineSetup(clues, known, ctx);
  const W = B + 1;
  const { cnt, canEmpty, badFill } = ctx;
  const rangeFill = (a, b) => badFill[b + 1] - badFill[a] === 0;
  cnt.fill(0, 0, (n + 1) * W);
  cnt[n * W + B] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * W;
    const next = (i + 1) * W;
    cnt[row + B] = canEmpty[i] ? cnt[next + B] : 0;
    if (cnt[row + B] > COUNT_CAP) cnt[row + B] = COUNT_CAP;
    for (let b = B - 1; b >= 0; b--) {
      let c = canEmpty[i] ? cnt[next + b] : 0;
      const L = clues[b];
      const e = i + L;
      if (e <= n && rangeFill(i, i + L - 1)) {
        if (e === n) {
          if (b + 1 === B) c += 1;
        } else if (canEmpty[e]) {
          c += cnt[(e + 1) * W + (b + 1)];
        }
      }
      cnt[row + b] = c > COUNT_CAP ? COUNT_CAP : c;
    }
  }
  return cnt[0];
}

// Enumerate all valid placements of one line into out (array of Int8Array).
// Requires ctx.suff / canFill / canEmpty / badFill from a lineSolve call on
// the SAME line and known cells immediately before (lineSolve fills them).
function enumeratePlacements(clues, known, ctx, out) {
  const n = known.length;
  const B = clues.length;
  const W = B + 1;
  const { suff, canEmpty, badFill } = ctx;
  const rangeFill = (a, b) => badFill[b + 1] - badFill[a] === 0;
  const cur = new Int8Array(n);
  for (let i = 0; i < n; i++) cur[i] = known[i];
  function rec(i, b) {
    if (out.length >= 64) return;
    if (b === B) {
      for (let j = i; j < n; j++) cur[j] = 2;
      out.push(cur.slice());
      for (let j = i; j < n; j++) cur[j] = known[j];
      return;
    }
    const L = clues[b];
    if (canEmpty[i] && suff[(i + 1) * W + b]) {
      cur[i] = 2;
      rec(i + 1, b);
      cur[i] = known[i];
    }
    const e = i + L;
    if (e <= n && rangeFill(i, i + L - 1)) {
      let ok = false;
      if (e === n) ok = b + 1 === B;
      else if (canEmpty[e] && suff[(e + 1) * W + (b + 1)]) ok = true;
      if (ok) {
        for (let j = i; j < e; j++) cur[j] = 1;
        if (e < n) cur[e] = 2;
        rec(e + 1, b + 1);
        for (let j = i; j < n && j <= e; j++) cur[j] = known[j];
      }
    }
  }
  rec(0, 0);
}

// Placement marginals for one line: ctx.marg[j] = # placements where cell j
// is filled (capped), and the total placement count. Uses fwd/bwd count DPs.
function lineMarginals(clues, known, ctx) {
  const [n, B] = lineSetup(clues, known, ctx);
  const W = B + 1;
  const { fwd, bwd, canEmpty, badFill, marg } = ctx;
  const rangeFill = (a, b) => badFill[b + 1] - badFill[a] === 0;
  const CAP = 1e12;
  fwd.fill(0, 0, (n + 1) * W);
  fwd[0] = 1;
  for (let i = 1; i <= n; i++) {
    const row = i * W;
    const prev = (i - 1) * W;
    fwd[row] = canEmpty[i - 1] ? fwd[prev] : 0;
    for (let b = 1; b <= B; b++) {
      let v = canEmpty[i - 1] ? fwd[prev + b] : 0;
      const L = clues[b - 1];
      const s = i - L - 1;
      if (s >= 0 && fwd[s * W + (b - 1)] && canEmpty[i - 1] && rangeFill(s, s + L - 1)) {
        v += fwd[s * W + (b - 1)];
      }
      fwd[row + b] = v > CAP ? CAP : v;
    }
  }
  bwd.fill(0, 0, (n + 1) * W);
  bwd[n * W + B] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * W;
    const next = (i + 1) * W;
    bwd[row + B] = canEmpty[i] ? bwd[next + B] : 0;
    for (let b = B - 1; b >= 0; b--) {
      let v = canEmpty[i] ? bwd[next + b] : 0;
      const L = clues[b];
      const e = i + L;
      if (e <= n && rangeFill(i, i + L - 1)) {
        if (e === n) {
          if (b + 1 === B) v += 1;
        } else if (canEmpty[e]) {
          v += bwd[(e + 1) * W + (b + 1)];
        }
      }
      bwd[row + b] = v > CAP ? CAP : v;
    }
  }
  const total = bwd[0];
  for (let j = 0; j < n; j++) {
    let f = 0;
    for (let b = 0; b < B; b++) {
      const L = clues[b];
      for (let s = Math.max(0, j - L + 1); s <= j; s++) {
        if (s + L > n) break;
        if (!fwd[s * W + b]) continue;
        if (!rangeFill(s, s + L - 1)) continue;
        const e = s + L;
        let suf = 0;
        if (e === n) suf = b + 1 === B ? 1 : 0;
        else if (canEmpty[e]) suf = bwd[(e + 1) * W + (b + 1)];
        f += fwd[s * W + b] * suf;
        if (f > CAP) f = CAP;
      }
    }
    marg[j] = f;
  }
  return { marg, total, n };
}

// Propagate constraints to a fixpoint using a worklist of dirty lines.
// grid: Int8Array W*H (0 unknown, 1 filled, 2 empty). Returns false on contradiction.
// seedRows/seedCols: arrays of initially dirty line indices, or null for all lines.
function propagate(grid, W, H, rowClues, colClues, ctx, seedRows, seedCols) {
  const rowQ = ctx.rowQ;
  const colQ = ctx.colQ;
  const rowInQ = ctx.rowInQ;
  const colInQ = ctx.colInQ;
  rowQ.length = 0;
  colQ.length = 0;
  rowInQ.fill(0);
  colInQ.fill(0);
  if (seedRows === null) {
    for (let r = 0; r < H; r++) {
      rowQ.push(r);
      rowInQ[r] = 1;
    }
  } else {
    for (const r of seedRows) {
      rowQ.push(r);
      rowInQ[r] = 1;
    }
  }
  if (seedCols === null) {
    for (let c = 0; c < W; c++) {
      colQ.push(c);
      colInQ[c] = 1;
    }
  } else {
    for (const c of seedCols) {
      colQ.push(c);
      colInQ[c] = 1;
    }
  }
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const r = rowQ.pop();
      rowInQ[r] = 0;
      const base = r * W;
      for (let c = 0; c < W; c++) ctx.line[c] = grid[base + c];
      const forced = lineSolve(rowClues[r], ctx.line.subarray(0, W), ctx);
      if (forced === null) return false;
      for (let c = 0; c < W; c++) {
        if (forced[c] !== 0 && grid[base + c] === 0) {
          grid[base + c] = forced[c];
          if (!colInQ[c]) {
            colQ.push(c);
            colInQ[c] = 1;
          }
        }
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop();
      colInQ[c] = 0;
      for (let r = 0; r < H; r++) ctx.line[r] = grid[r * W + c];
      const forced = lineSolve(colClues[c], ctx.line.subarray(0, H), ctx);
      if (forced === null) return false;
      for (let r = 0; r < H; r++) {
        if (forced[r] !== 0 && grid[r * W + c] === 0) {
          grid[r * W + c] = forced[r];
          if (!rowInQ[r]) {
            rowQ.push(r);
            rowInQ[r] = 1;
          }
        }
      }
    }
  }
  return true;
}

function countUnknowns(grid) {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) u++;
  return u;
}
function countUnknownRow(grid, W, r) {
  let n = 0;
  const base = r * W;
  for (let c = 0; c < W; c++) if (grid[base + c] === 0) n++;
  return n;
}
function countUnknownCol(grid, W, H, c) {
  let n = 0;
  for (let r = 0; r < H; r++) if (grid[r * W + c] === 0) n++;
  return n;
}

// Single-cell probing to a fixpoint: for each unknown cell, try both values;
// a contradiction forces the other value. Returns 1 solved, 0 contradiction,
// -1 probe budget exhausted (grid keeps whatever was forced so far).
// probeBudget counts individual value-probes (deterministic work budget).
function probeToFixpoint(grid, W, H, rowClues, colClues, ctx, probeBudget) {
  let probes = 0;
  while (true) {
    let forcedThisRound = 0;
    for (let idx = 0; idx < W * H; idx++) {
      if (grid[idx] !== 0) continue;
      const r = (idx / W) | 0;
      const c = idx % W;
      let done = false;
      for (const value of [1, 2]) {
        if (probes >= probeBudget) return -1;
        probes++;
        const next = grid.slice();
        next[idx] = value;
        const ok = propagate(next, W, H, rowClues, colClues, ctx, [r], [c]);
        if (!ok) {
          grid[idx] = value === 1 ? 2 : 1;
          forcedThisRound++;
          if (!propagate(grid, W, H, rowClues, colClues, ctx, [r], [c])) return 0;
          done = true;
          break;
        }
        if (countUnknowns(next) === 0) {
          grid.set(next);
          return 1;
        }
      }
      if (done && countUnknowns(grid) === 0) return 1;
    }
    if (forcedThisRound === 0) return countUnknowns(grid) === 0 ? 1 : -1;
    if (countUnknowns(grid) === 0) return 1;
  }
}

// Deterministic backtracking search. budget is a node budget (work, not time).
// seedRows/seedCols seed propagation (null: full pass). Returns 1 solved,
// 0 contradiction, -1 budget exhausted.
function search(grid, W, H, rowClues, colClues, ctx, budget, seedRows, seedCols) {
  if (!propagate(grid, W, H, rowClues, colClues, ctx, seedRows, seedCols)) return 0;
  // Branch line: fewest unknowns.
  let bestUnknown = Infinity;
  let bestIsRow = true;
  let bestIdx = -1;
  for (let r = 0; r < H; r++) {
    const u = countUnknownRow(grid, W, r);
    if (u > 0 && u < bestUnknown) {
      bestUnknown = u;
      bestIsRow = true;
      bestIdx = r;
    }
  }
  for (let c = 0; c < W; c++) {
    const u = countUnknownCol(grid, W, H, c);
    if (u > 0 && u < bestUnknown) {
      bestUnknown = u;
      bestIsRow = false;
      bestIdx = c;
    }
  }
  if (bestIdx < 0) return 1; // solved: no unknowns left
  if (ctx.nodes >= budget) return -1;
  ctx.nodes++;
  // Extract the branch line's known cells.
  let clues;
  if (bestIsRow) {
    clues = rowClues[bestIdx];
    const base = bestIdx * W;
    for (let c = 0; c < W; c++) ctx.line[c] = grid[base + c];
  } else {
    clues = colClues[bestIdx];
    for (let r = 0; r < H; r++) ctx.line[r] = grid[r * W + bestIdx];
  }
  const n = bestIsRow ? W : H;
  const known = ctx.line.subarray(0, n);
  const placements = lineCount(clues, known, ctx);
  if (placements >= 2 && placements <= 64) {
    // Branch over the whole placements of the most constrained line.
    if (lineSolve(clues, known, ctx) === null) return 0;
    const outs = [];
    enumeratePlacements(clues, known, ctx, outs);
    for (const p of outs) {
      const next = grid.slice();
      if (bestIsRow) {
        const base = bestIdx * W;
        for (let c = 0; c < W; c++) next[base + c] = p[c];
      } else {
        for (let r = 0; r < H; r++) next[r * W + bestIdx] = p[r];
      }
      const res = search(
        next,
        W,
        H,
        rowClues,
        colClues,
        ctx,
        budget,
        bestIsRow ? [bestIdx] : [],
        bestIsRow ? [] : [bestIdx],
      );
      if (res === 1) {
        grid.set(next);
        return 1;
      }
      if (res === -1) return -1;
    }
    return 0;
  }
  // Branch on one cell of the line, chosen by placement marginals
  // (fail-first: the most skewed unknown cell, rare value first).
  const { marg, total } = lineMarginals(clues, known, ctx);
  let cellJ = -1;
  let cellSkew = Infinity; // min(p, 1-p): smaller = more skewed
  let cellP = 0.5;
  for (let j = 0; j < n; j++) {
    if (known[j] !== 0) continue;
    const p = total > 0 ? marg[j] / total : 0.5;
    const skew = Math.min(p, 1 - p);
    if (skew < cellSkew) {
      cellSkew = skew;
      cellJ = j;
      cellP = p;
    }
  }
  if (cellJ < 0) return 0; // no unknown cell on the line: should not happen
  const cellR = bestIsRow ? bestIdx : cellJ;
  const cellC = bestIsRow ? cellJ : bestIdx;
  const cell = cellR * W + cellC;
  const order = cellP >= 0.5 ? [1, 2] : [2, 1]; // rare value first
  for (const value of order) {
    const next = grid.slice();
    next[cell] = value;
    const res = search(next, W, H, rowClues, colClues, ctx, budget, [cellR], [cellC]);
    if (res === 1) {
      grid.set(next);
      return 1;
    }
    if (res === -1) return -1;
  }
  return 0;
}

function makeCtx(W, H, rowClues, colClues) {
  const maxN = Math.max(W, H);
  let maxB = 0;
  for (const cl of rowClues) maxB = Math.max(maxB, cl.length);
  for (const cl of colClues) maxB = Math.max(maxB, cl.length);
  return {
    line: new Int8Array(maxN),
    pref: new Uint8Array((maxN + 1) * (maxB + 1)),
    suff: new Uint8Array((maxN + 1) * (maxB + 1)),
    prefU: new Uint8Array((maxN + 1) * (maxB + 1)),
    cnt: new Int32Array((maxN + 1) * (maxB + 1)),
    fwd: new Float64Array((maxN + 1) * (maxB + 1)),
    bwd: new Float64Array((maxN + 1) * (maxB + 1)),
    marg: new Float64Array(maxN),
    canFill: new Uint8Array(maxN),
    canEmpty: new Uint8Array(maxN),
    badFill: new Int32Array(maxN + 1),
    badEmpty: new Int32Array(maxN + 1),
    forced: new Int8Array(maxN),
    diff: new Int32Array(maxN + 1),
    rowQ: [],
    colQ: [],
    rowInQ: new Uint8Array(H),
    colInQ: new Uint8Array(W),
    nodes: 0,
  };
}

function solvePuzzle(W, H, rowClues, colClues) {
  const ctx = makeCtx(W, H, rowClues, colClues);
  const cells = W * H;
  // Work budgets (nodes / probes, never wall time). Sized so the whole
  // 10-puzzle set finishes far inside the 60 s wall budget even if several
  // puzzles are hard: hard puzzles cannot be solved by this search at any
  // affordable node count, so cap the wasted work.
  const budget = 1000;
  // Phase 1: plain search with a small node budget (easy puzzles end here).
  let grid = new Int8Array(W * H);
  let res = search(grid, W, H, rowClues, colClues, ctx, 500, null, null);
  if (res === 1) return { grid, solved: true, nodes: ctx.nodes, phase: 1 };
  // Phase 2: fresh grid, propagate, probe to a fixpoint, then search.
  grid = new Int8Array(W * H);
  if (!propagate(grid, W, H, rowClues, colClues, ctx, null, null)) {
    return { grid, solved: false, nodes: ctx.nodes, phase: 2 };
  }
  const pr = probeToFixpoint(grid, W, H, rowClues, colClues, ctx, 15000);
  if (pr === 1) return { grid, solved: true, nodes: ctx.nodes, phase: 2 };
  if (pr === 0) return { grid, solved: false, nodes: ctx.nodes, phase: 2 };
  ctx.nodes = 0;
  res = search(grid, W, H, rowClues, colClues, ctx, budget, null, null);
  return { grid, solved: res === 1, nodes: ctx.nodes, phase: 2 };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const lines = text.split('\n');
    const [width, height] = lines[0].trim().split(/\s+/).map(Number);
    const W = width;
    const H = height;
    const rowClues = [];
    const colClues = [];
    for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r] ?? ''));
    for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c] ?? ''));
    const { grid } = solvePuzzle(W, H, rowClues, colClues);
    const rows = [];
    for (let r = 0; r < H; r++) {
      let s = '';
      for (let c = 0; c < W; c++) s += grid[r * W + c] === 1 ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
