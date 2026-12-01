// Rubik's Cube solver — two-phase (Kociemba-style) search over six decompositions of
// each cube (three orientation frames, each solved directly and through its inverse),
// with all move and pruning tables generated in memory at startup (no files read but
// the instances). Deterministic: the search is bounded by node and candidate counts,
// never by the clock, so two runs on the same set answer byte for byte the same.
//
// Contract (rubiks-cube-solver-01): for every instance id in the input directory, read
// <id>/cube.txt (54 facelets, Kociemba order U R F D L B) and write <id>/solution.txt
// with the solving moves in the half-turn metric, space separated.
//
// The cube model is derived from 3D sticker geometry at startup: every sticker has a
// cubie position and an outward normal, a face turn is a -90 degree rotation of one
// layer, and the cubie tables, coordinates and move tables are all computed from that
// one model. solveCube() verifies each answer on the facelet model before writing it.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Facelet geometry
// ---------------------------------------------------------------------------
const FACES = ['U', 'R', 'F', 'D', 'L', 'B'];
const FACE_BASE = { U: 0, R: 9, F: 18, D: 27, L: 36, B: 45 };
const FACE_NORMAL = {
  U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1],
  D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1],
};
// Position of local sticker (row r, col c), both 0..2, for each face, in the
// standard Kociemba facelet orientation.
function faceletPos(face, r, c) {
  switch (face) {
    case 'U': return [c - 1, 1, r - 1];
    case 'D': return [c - 1, -1, 1 - r];
    case 'R': return [1, 1 - r, 1 - c];
    case 'L': return [-1, 1 - r, c - 1];
    case 'F': return [c - 1, 1 - r, 1];
    case 'B': return [1 - c, 1 - r, -1];
  }
  throw new Error('bad face ' + face);
}

const STICKER_POS = new Array(54);
const STICKER_NORMAL = new Array(54);
const STICKER_INDEX = new Map(); // "x,y,z|nx,ny,nz" -> index
for (const f of FACES) {
  const n = FACE_NORMAL[f];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
    const i = FACE_BASE[f] + r * 3 + c;
    const p = faceletPos(f, r, c);
    STICKER_POS[i] = p;
    STICKER_NORMAL[i] = n;
    STICKER_INDEX.set(p.join(',') + '|' + n.join(','), i);
  }
}
function stickerIndex(pos, normal) {
  const i = STICKER_INDEX.get(pos.join(',') + '|' + normal.join(','));
  if (i === undefined) throw new Error('no sticker for ' + pos + ' ' + normal);
  return i;
}

// Rotate vector v by -90 degrees around unit axis a (clockwise seen from the
// tip of a). R(v) = -(a x v) + a * (a . v) for angle -90 deg.
function rotMinus90(v, a) {
  const cx = a[1] * v[2] - a[2] * v[1];
  const cy = a[2] * v[0] - a[0] * v[2];
  const cz = a[0] * v[1] - a[1] * v[0];
  const d = a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
  return [-cx + a[0] * d, -cy + a[1] * d, -cz + a[2] * d];
}

// MOVE_PERM[face] = array dest where the sticker at i moves to dest[i] for
// one clockwise quarter turn of that face.
const MOVE_PERM = {};
for (const f of FACES) {
  const a = FACE_NORMAL[f];
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    const p = STICKER_POS[i];
    const inLayer = p[0] * a[0] + p[1] * a[1] + p[2] * a[2] === 1;
    if (!inLayer) { perm[i] = i; continue; }
    perm[i] = stickerIndex(rotMinus90(p, a), rotMinus90(STICKER_NORMAL[i], a));
  }
  MOVE_PERM[f] = perm;
}

function applyPermToArray(arr, perm) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = arr[i];
  return out;
}

// Moves are encoded 0..17: move = faceIndex*3 + type,
// type 0 = clockwise quarter, 1 = half, 2 = counter-clockwise quarter.
const MOVE_FACE = (m) => FACES[(m / 3) | 0];
function applyMoveToFacelets(faceletArr, m) {
  const perm = MOVE_PERM[MOVE_FACE(m)];
  const times = (m % 3) + 1; // CW once, twice, or thrice (= CCW)
  let cur = faceletArr;
  for (let t = 0; t < times; t++) cur = applyPermToArray(cur, perm);
  return cur;
}
function moveToString(m) {
  return MOVE_FACE(m) + ['', '2', "'"][(m % 3)];
}
function movesToString(moves) { return moves.map(moveToString).join(' '); }

const SOLVED_STRING = FACES.map((f) => f.repeat(9)).join('');
function applyMoves(faceletStr, moves) {
  let arr = faceletStr.split('');
  for (const m of moves) arr = applyMoveToFacelets(arr, m);
  return arr.join('');
}

// ---------------------------------------------------------------------------
// Orientation frames. A frame rotates the whole cube (positions and normals)
// and renames the colours so the centres are home again: a conjugation of the
// cube group, under which the two-phase subgroup sits on a different axis.
// Solving in a frame and mapping the moves back gives another decomposition
// of the same cube, often shorter. Frames: identity, rotate about F, about R.
// ---------------------------------------------------------------------------
function rotationPerm(axisFace) {
  const a = FACE_NORMAL[axisFace];
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    perm[i] = stickerIndex(rotMinus90(STICKER_POS[i], a), rotMinus90(STICKER_NORMAL[i], a));
  }
  return perm;
}
function makeFrame(rotPerm) {
  const rotSolved = applyPermToArray(SOLVED_STRING.split(''), rotPerm).join('');
  const rename = {};
  for (const f of FACES) rename[rotSolved[FACE_BASE[f] + 4]] = f;
  const T = (str) => applyPermToArray(str.split(''), rotPerm).map((ch) => rename[ch]).join('');
  // phi[m]: the move in the new frame that T maps move m to; phiInv undoes it.
  const phi = new Array(18);
  const phiInv = new Array(18);
  for (let m = 0; m < 18; m++) {
    const t = T(applyMoves(SOLVED_STRING, [m]));
    let found = -1;
    for (let m2 = 0; m2 < 18; m2++) {
      if (applyMoves(SOLVED_STRING, [m2]) === t) { found = m2; break; }
    }
    if (found < 0) throw new Error('frame move map failed');
    phi[m] = found;
    phiInv[found] = m;
  }
  if (T(SOLVED_STRING) !== SOLVED_STRING) throw new Error('frame does not fix the solved cube');
  return { T, phiInv };
}
const FRAMES = [
  makeFrame(Array.from({ length: 54 }, (_, i) => i)),
  makeFrame(rotationPerm('F')),
  makeFrame(rotationPerm('R')),
];

// ---------------------------------------------------------------------------
// Cubie model (derived from the facelet geometry)
// Corner order: URF UFL ULB UBR DFR DLF DBL DRB
// Edge order:   UR UF UL UB DR DF DL DB FR FL BL BR
// For each cubie position, the normals of its stickers in reference order:
// first the "primary" face (U/D for U/D cubies, F/B for middle-slice
// edges), then the remaining stickers in cyclic order.
// ---------------------------------------------------------------------------
const CORNER_POS = [
  [1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1],
];
const CORNER_NORMALS = [
  [[0, 1, 0], [1, 0, 0], [0, 0, 1]],    // URF: U R F
  [[0, 1, 0], [0, 0, 1], [-1, 0, 0]],   // UFL: U F L
  [[0, 1, 0], [-1, 0, 0], [0, 0, -1]],  // ULB: U L B
  [[0, 1, 0], [0, 0, -1], [1, 0, 0]],   // UBR: U B R
  [[0, -1, 0], [0, 0, 1], [1, 0, 0]],   // DFR: D F R
  [[0, -1, 0], [-1, 0, 0], [0, 0, 1]],  // DLF: D L F
  [[0, -1, 0], [0, 0, -1], [-1, 0, 0]], // DBL: D B L
  [[0, -1, 0], [1, 0, 0], [0, 0, -1]],  // DRB: D R B
];
const EDGE_POS = [
  [1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1],
];
const EDGE_NORMALS = [
  [[0, 1, 0], [1, 0, 0]], [[0, 1, 0], [0, 0, 1]],
  [[0, 1, 0], [-1, 0, 0]], [[0, 1, 0], [0, 0, -1]],
  [[0, -1, 0], [1, 0, 0]], [[0, -1, 0], [0, 0, 1]],
  [[0, -1, 0], [-1, 0, 0]], [[0, -1, 0], [0, 0, -1]],
  [[0, 0, 1], [1, 0, 0]], [[0, 0, 1], [-1, 0, 0]],
  [[0, 0, -1], [-1, 0, 0]], [[0, 0, -1], [1, 0, 0]],
];
const NORMAL_FACE = new Map(FACES.map((f) => [FACE_NORMAL[f].join(','), f]));
const CORNER_FACELETS = CORNER_POS.map((p, k) =>
  CORNER_NORMALS[k].map((n) => stickerIndex(p, n)));
const EDGE_FACELETS = EDGE_POS.map((p, k) =>
  EDGE_NORMALS[k].map((n) => stickerIndex(p, n)));
const CORNER_COLORS = CORNER_NORMALS.map((ns) => ns.map((n) => NORMAL_FACE.get(n.join(','))));
const EDGE_COLORS = EDGE_NORMALS.map((ns) => ns.map((n) => NORMAL_FACE.get(n.join(','))));
const CORNER_BY_COLORSET = new Map(CORNER_COLORS.map((cs, i) => [[...cs].sort().join(''), i]));
const EDGE_BY_COLORSET = new Map(EDGE_COLORS.map((cs, i) => [[...cs].sort().join(''), i]));

function faceletToCubie(str) {
  const cp = new Array(8), co = new Array(8);
  const ep = new Array(12), eo = new Array(12);
  for (let k = 0; k < 8; k++) {
    const fl = CORNER_FACELETS[k];
    const stickers = [str[fl[0]], str[fl[1]], str[fl[2]]];
    const cubie = CORNER_BY_COLORSET.get([...stickers].sort().join(''));
    if (cubie === undefined) throw new Error('invalid corner at position ' + k);
    cp[k] = cubie;
    const primary = cubie < 4 ? 'U' : 'D';
    co[k] = stickers.indexOf(primary);
  }
  for (let k = 0; k < 12; k++) {
    const fl = EDGE_FACELETS[k];
    const stickers = [str[fl[0]], str[fl[1]]];
    const cubie = EDGE_BY_COLORSET.get([...stickers].sort().join(''));
    if (cubie === undefined) throw new Error('invalid edge at position ' + k);
    ep[k] = cubie;
    const primary = cubie < 4 ? 'U' : cubie < 8 ? 'D' : (cubie === 8 || cubie === 9) ? 'F' : 'B';
    eo[k] = stickers[0] === primary ? 0 : 1;
  }
  return { cp, co, ep, eo };
}

const IDENTITY_CUBIE = () => ({
  cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
});

// Cubie multiplication: result = a followed by b (apply a, then b),
// the standard Kociemba convention.
function cubieMultiply(a, b) {
  const cp = new Array(8), co = new Array(8);
  const ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = a.cp[b.cp[i]];
    co[i] = (a.co[b.cp[i]] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = a.ep[b.ep[i]];
    eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2;
  }
  return { cp, co, ep, eo };
}

// Cubie representation of each of the 18 moves, derived from facelets.
const MOVE_CUBIE = [];
for (let m = 0; m < 18; m++) {
  MOVE_CUBIE.push(faceletToCubie(applyMoves(SOLVED_STRING, [m])));
}

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------
const NCR = [];
for (let n = 0; n <= 12; n++) {
  NCR.push([]);
  for (let k = 0; k <= 12; k++) {
    if (k < 0 || k > n) NCR[n].push(0);
    else if (k === 0 || k === n) NCR[n].push(1);
    else NCR[n].push(NCR[n - 1][k - 1] + NCR[n - 1][k]);
  }
}
function twistCoord(cub) {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + cub.co[i];
  return t; // 0..2186
}
function setTwist(cub, t) {
  let sum = 0;
  for (let i = 6; i >= 0; i--) { cub.co[i] = t % 3; sum += cub.co[i]; t = (t / 3) | 0; }
  cub.co[7] = (3 - (sum % 3)) % 3;
}
function flipCoord(cub) {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + cub.eo[i];
  return f; // 0..2047
}
function setFlip(cub, f) {
  let sum = 0;
  for (let i = 10; i >= 0; i--) { cub.eo[i] = f % 2; sum += cub.eo[i]; f = (f / 2) | 0; }
  cub.eo[11] = (2 - (sum % 2)) % 2;
}
// Slice coordinate: which 4 of the 12 edge positions hold the slice
// edges (FR FL BL BR = edges 8..11), as a combination rank 0..494.
function sliceCoord(cub) {
  const pos = [];
  for (let i = 0; i < 12; i++) if (cub.ep[i] >= 8) pos.push(i);
  let rank = 0;
  for (let k = 0; k < 4; k++) rank += NCR[pos[k]][k + 1];
  return rank;
}
function setSlicePositions(cub, rank) {
  const pos = [];
  let r = rank;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (NCR[p + 1][k] <= r) p++;
    pos.push(p);
    r -= NCR[p][k];
  }
  pos.reverse();
  const isSlicePos = new Array(12).fill(false);
  for (const p of pos) isSlicePos[p] = true;
  let s = 8, u = 0;
  for (let i = 0; i < 12; i++) cub.ep[i] = isSlicePos[i] ? s++ : u++;
}
const SOLVED_SLICE = sliceCoord(IDENTITY_CUBIE()); // 494

function permRank(perm) {
  const n = perm.length;
  let rank = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (perm[j] < perm[i]) smaller++;
    rank = rank * (n - i) + smaller;
  }
  return rank;
}
function permUnrank(rank, n) {
  const digits = [];
  let r = rank;
  for (let i = 1; i <= n; i++) { digits.push(r % i); r = (r / i) | 0; }
  const avail = Array.from({ length: n }, (_, i) => i);
  const perm = new Array(n);
  for (let i = 0; i < n; i++) {
    const d = digits[n - 1 - i];
    perm[i] = avail.splice(d, 1)[0];
  }
  return perm;
}
const cornPermCoord = (cub) => permRank(cub.cp);
const udEdgePermCoord = (cub) => permRank(cub.ep.slice(0, 8));
const slicePermCoord = (cub) => permRank(cub.ep.slice(8, 12).map((x) => x - 8));

// Phase-2 moves: U and D in any power, R/L/F/B only half turns.
const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const IN_PHASE2 = new Uint8Array(18);
for (const m of PHASE2_MOVES) IN_PHASE2[m] = 1;

// ---------------------------------------------------------------------------
// Move tables and pruning tables (built once, in memory)
// ---------------------------------------------------------------------------
let TABLES = null;

function buildTables() {
  const twistMove = new Uint16Array(2187 * 18);
  const flipMove = new Uint16Array(2048 * 18);
  const sliceMove = new Uint16Array(495 * 18);
  for (let t = 0; t < 2187; t++) {
    const base = IDENTITY_CUBIE(); setTwist(base, t);
    for (let m = 0; m < 18; m++) twistMove[t * 18 + m] = twistCoord(cubieMultiply(base, MOVE_CUBIE[m]));
  }
  for (let f = 0; f < 2048; f++) {
    const base = IDENTITY_CUBIE(); setFlip(base, f);
    for (let m = 0; m < 18; m++) flipMove[f * 18 + m] = flipCoord(cubieMultiply(base, MOVE_CUBIE[m]));
  }
  for (let s = 0; s < 495; s++) {
    const base = IDENTITY_CUBIE(); setSlicePositions(base, s);
    for (let m = 0; m < 18; m++) sliceMove[s * 18 + m] = sliceCoord(cubieMultiply(base, MOVE_CUBIE[m]));
  }
  const cornPermMove = new Uint16Array(40320 * 10);
  const udEdgePermMove = new Uint16Array(40320 * 10);
  const slicePermMove = new Uint8Array(24 * 10);
  for (let p = 0; p < 40320; p++) {
    const base = IDENTITY_CUBIE(); base.cp = permUnrank(p, 8);
    PHASE2_MOVES.forEach((m, mi) => {
      cornPermMove[p * 10 + mi] = cornPermCoord(cubieMultiply(base, MOVE_CUBIE[m]));
    });
  }
  for (let p = 0; p < 40320; p++) {
    const base = IDENTITY_CUBIE();
    const perm = permUnrank(p, 8);
    for (let i = 0; i < 8; i++) base.ep[i] = perm[i];
    PHASE2_MOVES.forEach((m, mi) => {
      udEdgePermMove[p * 10 + mi] = udEdgePermCoord(cubieMultiply(base, MOVE_CUBIE[m]));
    });
  }
  for (let p = 0; p < 24; p++) {
    const base = IDENTITY_CUBIE();
    const perm = permUnrank(p, 4);
    for (let i = 0; i < 4; i++) base.ep[8 + i] = perm[i] + 8;
    PHASE2_MOVES.forEach((m, mi) => {
      slicePermMove[p * 10 + mi] = slicePermCoord(cubieMultiply(base, MOVE_CUBIE[m]));
    });
  }

  // BFS pruning tables. Distance stored as uint8, 0xFF = unvisited.
  function bfsPairs(sizeA, sizeB, startA, startB, moveFnA, moveFnB, moves) {
    const size = sizeA * sizeB;
    const dist = new Uint8Array(size).fill(0xFF);
    const queue = new Int32Array(size);
    let head = 0, tail = 0;
    const start = startA * sizeB + startB;
    dist[start] = 0;
    queue[tail++] = start;
    while (head < tail) {
      const cur = queue[head++];
      const a = (cur / sizeB) | 0, b = cur % sizeB;
      const d = dist[cur] + 1;
      for (const m of moves) {
        const na = moveFnA(a, m), nb = moveFnB(b, m);
        const ni = na * sizeB + nb;
        if (dist[ni] === 0xFF) { dist[ni] = d; queue[tail++] = ni; }
      }
    }
    return dist;
  }
  const ALL = Array.from({ length: 18 }, (_, i) => i);
  const twistSlicePrun = bfsPairs(2187, 495, 0, SOLVED_SLICE,
    (t, m) => twistMove[t * 18 + m], (s, m) => sliceMove[s * 18 + m], ALL);
  const flipSlicePrun = bfsPairs(2048, 495, 0, SOLVED_SLICE,
    (f, m) => flipMove[f * 18 + m], (s, m) => sliceMove[s * 18 + m], ALL);
  const cornSlicePrun = bfsPairs(40320, 24, 0, 0,
    (p, mi) => cornPermMove[p * 10 + mi], (s, mi) => slicePermMove[s * 10 + mi],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  const edgeSlicePrun = bfsPairs(40320, 24, 0, 0,
    (p, mi) => udEdgePermMove[p * 10 + mi], (s, mi) => slicePermMove[s * 10 + mi],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

  return {
    twistMove, flipMove, sliceMove, cornPermMove, udEdgePermMove, slicePermMove,
    twistSlicePrun, flipSlicePrun, cornSlicePrun, edgeSlicePrun,
  };
}
function initTables() {
  if (!TABLES) TABLES = buildTables();
  return TABLES;
}

// ---------------------------------------------------------------------------
// Two-phase IDA* search. All limits are work counts, never the clock.
// ---------------------------------------------------------------------------
const FACE_AXIS = [0, 1, 2, 0, 1, 2]; // U/D=0, R/L=1, F/B=2
function movePruned(m, prevFace, prevAxis) {
  const face = (m / 3) | 0;
  if (face === prevFace) return true;
  const axis = FACE_AXIS[face];
  if (axis === prevAxis && face < prevFace) return true; // commuting pair, canonical order
  return false;
}

// Phase 1: reach twist=0, flip=0, slice=SOLVED_SLICE.
function dfsPhase1(ctx, twist, flip, slice, depth, prevFace, prevAxis) {
  const T = TABLES;
  const h = Math.max(T.twistSlicePrun[twist * 495 + slice], T.flipSlicePrun[flip * 495 + slice]);
  if (h > depth) {
    const f = (ctx.pathLen - depth) + h;
    if (f < ctx.minNext) ctx.minNext = f;
    return false;
  }
  if (depth === 0) return twist === 0 && flip === 0 && slice === SOLVED_SLICE;
  if (twist === 0 && flip === 0 && slice === SOLVED_SLICE) { ctx.foundAtDepth = ctx.pathLen - depth; return true; }
  for (let m = 0; m < 18; m++) {
    if (movePruned(m, prevFace, prevAxis)) continue;
    ctx.path[ctx.pathLen - depth] = m;
    const nt = T.twistMove[twist * 18 + m];
    const nf = T.flipMove[flip * 18 + m];
    const ns = T.sliceMove[slice * 18 + m];
    if (dfsPhase1(ctx, nt, nf, ns, depth - 1, (m / 3) | 0, FACE_AXIS[(m / 3) | 0])) return true;
  }
  return false;
}

// Enumerate phase-1 solutions of exactly `depth` moves, calling cb(moves)
// for each; cb returns false to stop. ctx.budget.nodes counts visits; when
// it runs out the enumeration unwinds (ctx.budget.spent set).
function enumPhase1(ctx, twist, flip, slice, depth, prevFace, prevAxis, cb) {
  const T = TABLES;
  const B = ctx.budget;
  if (B.nodes <= 0) { B.spent = true; return false; }
  B.nodes--;
  const h = Math.max(T.twistSlicePrun[twist * 495 + slice], T.flipSlicePrun[flip * 495 + slice]);
  if (h > depth) return true;
  if (depth === 0) {
    if (twist === 0 && flip === 0 && slice === SOLVED_SLICE) {
      return cb(ctx.path.slice(0, ctx.pathLen)) !== false;
    }
    return true;
  }
  for (let m = 0; m < 18; m++) {
    if (movePruned(m, prevFace, prevAxis)) continue;
    ctx.path[ctx.pathLen - depth] = m;
    const nt = T.twistMove[twist * 18 + m];
    const nf = T.flipMove[flip * 18 + m];
    const ns = T.sliceMove[slice * 18 + m];
    if (!enumPhase1(ctx, nt, nf, ns, depth - 1, (m / 3) | 0, FACE_AXIS[(m / 3) | 0], cb)) return false;
    if (B.spent) return false;
  }
  return true;
}

function dfsPhase2(ctx, corn, edge, sliceP, depth, prevFace, prevAxis) {
  const T = TABLES;
  const B = ctx.budget;
  if (B.nodes <= 0) { B.spent = true; return false; }
  B.nodes--;
  const h = Math.max(T.cornSlicePrun[corn * 24 + sliceP], T.edgeSlicePrun[edge * 24 + sliceP]);
  if (h > depth) {
    const f = (ctx.pathLen - depth) + h;
    if (f < ctx.minNext) ctx.minNext = f;
    return false;
  }
  if (depth === 0) return corn === 0 && edge === 0 && sliceP === 0;
  if (corn === 0 && edge === 0 && sliceP === 0) { ctx.foundAtDepth = ctx.pathLen - depth; return true; }
  for (let mi = 0; mi < 10; mi++) {
    const m = PHASE2_MOVES[mi];
    if (movePruned(m, prevFace, prevAxis)) continue;
    ctx.path[ctx.pathLen - depth] = m;
    const nc = T.cornPermMove[corn * 10 + mi];
    const ne = T.udEdgePermMove[edge * 10 + mi];
    const ns = T.slicePermMove[sliceP * 10 + mi];
    if (dfsPhase2(ctx, nc, ne, ns, depth - 1, (m / 3) | 0, FACE_AXIS[(m / 3) | 0])) return true;
    if (B.spent) return false;
  }
  return false;
}

// Solve phase 2 from a cubie in the phase-2 subgroup, in at most maxDepth
// moves, spending at most budget.nodes search nodes. Null when none found.
function solvePhase2(cub, maxDepth, budget) {
  const T = TABLES;
  const corn = cornPermCoord(cub), edge = udEdgePermCoord(cub), sliceP = slicePermCoord(cub);
  let bound = Math.max(T.cornSlicePrun[corn * 24 + sliceP], T.edgeSlicePrun[edge * 24 + sliceP]);
  while (bound <= maxDepth) {
    const ctx = { path: new Array(32), pathLen: bound, minNext: Infinity, foundAtDepth: bound, budget };
    if (dfsPhase2(ctx, corn, edge, sliceP, bound, -1, -1)) {
      return ctx.path.slice(0, ctx.foundAtDepth);
    }
    if (budget.spent || ctx.minNext === Infinity) return null;
    bound = ctx.minNext;
  }
  return null;
}

// Merge adjacent turns of the same face (e.g. R + R2 -> R').
function simplifyMoves(moves) {
  const out = [];
  for (const m of moves) {
    const face = (m / 3) | 0, type = m % 3;
    const turns = type === 0 ? 1 : type === 1 ? 2 : 3; // CW quarter turns
    if (out.length && ((out[out.length - 1] / 3) | 0) === face) {
      const prev = out.pop();
      const pt = prev % 3;
      const pTurns = pt === 0 ? 1 : pt === 1 ? 2 : 3;
      const total = (pTurns + turns) % 4;
      if (total === 0) continue;
      out.push(face * 3 + (total === 1 ? 0 : total === 2 ? 1 : 2));
    } else {
      out.push(m);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// The solver driver for one cube (in one frame): budgeted enumeration.
// budget: { p1Nodes, p2Nodes, attempts } — hard work caps for the cube.
// ---------------------------------------------------------------------------
const MAX_DEPTH_EXTRA = 3;        // phase-1 depths tried past the minimal one
const P2_ATTEMPT_NODE_CAP = 150000; // per phase-2 attempt
const P1_DEPTH_NODE_CAP = 1000000;  // per phase-1 enumeration depth

function solveInFrame(cub, budget) {
  const T = TABLES;
  const twist = twistCoord(cub), flip = flipCoord(cub), slice = sliceCoord(cub);
  // Minimal phase-1 depth by IDA*.
  let d1 = Math.max(T.twistSlicePrun[twist * 495 + slice], T.flipSlicePrun[flip * 495 + slice]);
  let firstPath = null;
  while (firstPath === null) {
    const ctx = { path: new Array(32), pathLen: d1, minNext: Infinity, foundAtDepth: d1 };
    if (dfsPhase1(ctx, twist, flip, slice, d1, -1, -1)) {
      firstPath = ctx.path.slice(0, ctx.foundAtDepth);
    } else {
      if (ctx.minNext === Infinity) throw new Error('phase 1 search failed');
      d1 = ctx.minNext;
    }
  }

  let best = null;
  const consider = (p1) => {
    if (budget.attempts <= 0) return false;
    if (best && p1.length >= best.length) return true; // cannot improve
    // A phase-1 sequence ending in a phase-2 move is dominated by its own
    // prefix (also a phase-1 solution, enumerated at the shorter depth).
    if (p1.length > 0 && IN_PHASE2[p1[p1.length - 1]]) return true;
    let after = cub;
    for (const m of p1) after = cubieMultiply(after, MOVE_CUBIE[m]);
    // Cheap lower bound on phase 2 from the after-state; skip hopeless ones.
    const corn = cornPermCoord(after), edge = udEdgePermCoord(after), sliceP = slicePermCoord(after);
    const h2 = Math.max(T.cornSlicePrun[corn * 24 + sliceP], T.edgeSlicePrun[edge * 24 + sliceP]);
    if (best && p1.length + h2 >= best.length) return true;
    budget.attempts--;
    const cap = Math.min(P2_ATTEMPT_NODE_CAP, budget.p2Nodes);
    if (cap <= 0) return false;
    const p2budget = { nodes: cap, spent: false };
    const maxDepth = best ? best.length - p1.length - 1 : 24;
    const p2 = solvePhase2(after, Math.min(maxDepth, 24), p2budget);
    budget.p2Nodes -= (cap - p2budget.nodes);
    if (p2budget.spent && !p2) return budget.p2Nodes > 0;
    if (p2) {
      const total = simplifyMoves(p1.concat(p2));
      if (!best || total.length < best.length) best = total;
    }
    return budget.attempts > 0 && budget.p2Nodes > 0;
  };

  consider(firstPath);
  for (let depth = d1; depth <= d1 + MAX_DEPTH_EXTRA; depth++) {
    if (budget.attempts <= 0 || budget.p2Nodes <= 0 || budget.p1Nodes <= 0) break;
    if (best && depth >= best.length) break;
    const allowance = Math.min(budget.p1Nodes, P1_DEPTH_NODE_CAP);
    const ctx = { path: new Array(32), pathLen: depth, budget: { nodes: allowance, spent: false } };
    enumPhase1(ctx, twist, flip, slice, depth, -1, -1, (p1) => {
      const keepGoing = consider(p1);
      return keepGoing && budget.p1Nodes > 0;
    });
    budget.p1Nodes -= (allowance - ctx.budget.nodes);
    if (ctx.budget.spent) break;
  }
  return best;
}

// The inverse of a cubie state, and of a move sequence: solving the inverse
// cube and un-inverting its solution solves the cube, through a different
// two-phase decomposition of it.
function invertCubie(cub) {
  const cp = new Array(8), co = new Array(8);
  const ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[cub.cp[i]] = i; co[cub.cp[i]] = (3 - cub.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[cub.ep[i]] = i; eo[cub.ep[i]] = cub.eo[i]; }
  return { cp, co, ep, eo };
}
function invertMoveSeq(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    out.push((m - (m % 3)) + (m % 3 === 1 ? 1 : m % 3 === 0 ? 2 : 0));
  }
  return out;
}

// Solve one facelet string; returns an array of move codes, verified on the
// facelet model. Each of the six decompositions (three frames, direct and
// inverse) searches under its own fixed work budget.
function solveCube(raw) {
  const s = String(raw).replace(/\s+/g, '').toUpperCase();
  if (s.length !== 54 || !/^[URFDLB]{54}$/.test(s)) throw new Error('bad facelet string');
  if (s === SOLVED_STRING) return [];
  initTables();
  let best = null;
  for (const frame of FRAMES) {
    for (const inv of [false, true]) {
      const budget = { p1Nodes: 2500000, p2Nodes: 6000000, attempts: 1000 };
      let cub = faceletToCubie(frame.T(s));
      if (inv) cub = invertCubie(cub);
      const found = solveInFrame(cub, budget);
      if (found) {
        const seq = inv ? invertMoveSeq(found) : found;
        const total = simplifyMoves(seq.map((m) => frame.phiInv[m]));
        if (!best || total.length < best.length) best = total;
      }
    }
  }
  if (!best) throw new Error('no solution found');
  if (applyMoves(s, best) !== SOLVED_STRING) {
    throw new Error('internal error: solution does not solve the cube');
  }
  return best;
}

// ---------------------------------------------------------------------------
// Entry point: answer every instance of the set in one run.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
initTables();
for (const id of readdirSync(I).sort()) {
  let moves = [];
  try {
    const text = readFileSync(join(I, id, 'cube.txt'), 'utf8');
    moves = solveCube(text);
  } catch (e) {
    // Never let one instance take the whole set down: an empty answer is
    // format-valid and scores 0 for that instance alone.
    moves = [];
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), movesToString(moves) + '\n');
}
