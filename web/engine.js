// Browser counterpart of native/rules.hpp, network.hpp and search.hpp.
// The state is plain structured-cloneable data. Player 0 and player 1 keep
// their own seat throughout a game, including when the AI goes second.
const STEPS = [-1, 1, 2, 3, 4, 5];
const WEIGHTS = [24, 72, 216, 216, 81, 16];
const DONE = 30;
const ROUTE_SQUARES = [23, 28, 29, 20, 20, 15, 16, 17, 18, 19, 20];

// One marked stick (bit 0). Reject 255 so the 255 remaining byte values split 3:2.
export function sampleThrow() {
  const bytes = new Uint8Array(4);
  do {
    crypto.getRandomValues(bytes);
  } while (bytes.includes(255));
  return faces(bytes);
}

export function faces(bytes) {
  let mask = 0;
  bytes.forEach((v, i) => {
    if (v % 5 < 3) mask |= 1 << i;
  });
  return mask;
}
export function rollFor(mask) {
  if (!mask) return 5;
  if (mask === 1) return -1;
  return mask.toString(2).split('1').length - 1;
}

export function createGame(first = 0) {
  if (first !== 0 && first !== 1) throw new RangeError('Invalid player');
  return {
    sides: [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ],
    turn: first,
    winner: -1,
    rolling: true,
    hand: [0, 0, 0, 0, 0, 0],
  };
}

export function square(code) {
  return code <= DONE ? code : ROUTE_SQUARES[code - 31];
}

// Arrival history matters when retracing a junction, even several moves later.
const BACK = {
  0: 0,
  1: 20,
  21: 5,
  24: 23,
  26: 10,
  28: 31,
  30: 30,
  31: 27,
  32: 23,
  34: 29,
  35: 33,
  36: 25,
};

function advance(code, departing) {
  if (code === DONE || square(code) === 20) return DONE;
  if (departing && code === 5) return 21;
  if (departing && code === 10) return 26;
  if (code === 23) return departing ? 32 : 24;
  if (code === 31) return 28;
  if (code === 27) return 31;
  if (code === 25) return 36;
  if (code === 29) return 34;
  if (code === 33) return 35;
  return code + 1;
}

const PATHS = Array.from({length: 42}, (_, code) => {
  const path = [BACK[code] ?? code - 1];
  let pos = code;
  for (let i = 1; i <= 5; i++) {
    pos = advance(pos, i === 1);
    path.push(pos);
  }
  return path;
});

export function trace(code, roll) {
  const path = PATHS[code];
  if (!path || code === DONE || (code === 0 && roll === -1) || !STEPS.includes(roll)) {
    throw new RangeError('Invalid movement');
  }
  if (roll === -1) return [square(path[0])];
  const steps = [];
  for (let i = 1; i <= roll; i++) {
    steps.push(square(path[i]));
    if (path[i] === DONE) break;
  }
  return steps;
}

function countAt(side, dst) {
  let n = 0;
  for (const c of side) if (square(c) === dst) n++;
  return n;
}

export function moves(game) {
  const result = [];
  if (game.rolling || game.winner >= 0) return result;
  const me = game.sides[game.turn];
  const other = game.sides[game.turn ^ 1];
  for (let i = 0; i < 4; ) {
    const code = me[i];
    const src = square(code);
    const start = i;
    while (i < 4 && me[i] === code) i++;
    if (code === DONE) continue;
    const count = code === 0 ? 1 : i - start;
    for (let r = code === 0 ? 1 : 0; r < 6; r++) {
      if (!game.hand[r]) continue;
      const dst = square(PATHS[code][r]);
      const caught = dst === DONE ? 0 : countAt(other, dst);
      const joined = dst === DONE ? 0 : countAt(me, dst);
      result.push({src, roll: STEPS[r], dst, count, caught, joined});
    }
  }
  return result;
}

function held(hand) {
  return hand[0] + hand[1] + hand[2] + hand[3] + hand[4] + hand[5];
}

function settle(game) {
  if (game.rolling || game.winner >= 0) return game;
  const n = held(game.hand);
  // A banked forward move can make Back-Do playable after deployment.
  if (!n || (n === game.hand[0] && !game.sides[game.turn].some((c) => c && c !== DONE))) {
    game.hand.fill(0);
    game.turn ^= 1;
    game.rolling = true;
  }
  return game;
}

function rolled(game, r) {
  const hand = game.hand.slice();
  hand[r]++;
  const next = {sides: game.sides, turn: game.turn, winner: -1, rolling: r >= 4, hand};
  return r === 0 ? settle(next) : next;
}

export function throwResult(game, roll) {
  const r = STEPS.indexOf(roll);
  if (r < 0 || !game.rolling || game.winner >= 0) throw new RangeError('Illegal throw');
  return rolled(game, r);
}

function ascending(a, b) {
  return a - b;
}

function moved(game, move) {
  const {src, roll, dst, caught} = move;
  const r = roll === -1 ? 0 : roll;
  const turn = game.turn;
  const sides = game.sides.slice();
  const hand = game.hand.slice();
  hand[r]--;
  const me = (sides[turn] = sides[turn].slice());
  const origin = me.findIndex((c) => square(c) === src);
  const target = PATHS[me[origin]][r];
  // The incoming stack determines the route of a merged group.
  for (let i = 0; i < 4; i++) {
    const pos = square(me[i]);
    if ((src === 0 ? i === origin : pos === src) || pos === dst) me[i] = target;
  }
  me.sort(ascending);
  if (caught) {
    sides[turn ^ 1] = sides[turn ^ 1].map((c) => (square(c) === dst ? 0 : c)).sort(ascending);
  }
  const winner = dst === DONE && me.every((c) => c === DONE) ? turn : -1;
  if (winner >= 0) hand.fill(0);
  return settle({sides, turn, winner, rolling: caught > 0, hand});
}

export function play(game, move) {
  // Derive captures and routes from the current state, never from UI metadata.
  const legal = moves(game).find((m) => m.src === move.src && m.roll === move.roll);
  if (!legal) throw new RangeError('Illegal move');
  return moved(game, legal);
}

// The binary is little-endian and stores each linear layer in PyTorch order.
// Transpose once so the sparse input can be evaluated by adding active rows.
export function loadModel(buffer) {
  const data = ArrayBuffer.isView(buffer)
    ? new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength)
    : new DataView(buffer);
  const u32 = (i) => data.getUint32(i, true);
  if (
    data.byteLength !== 32 + 40097 * 4 ||
    ![...'ALPHAYUT'].every((c, i) => data.getUint8(i) === c.charCodeAt(0)) ||
    u32(8) !== 1 ||
    u32(12) !== 384 ||
    u32(16) !== 96 ||
    u32(20) !== 32
  ) {
    throw new Error('Invalid alpha-yut model');
  }
  let offset = 32;
  function read(inputs, outputs = 1) {
    const values = new Float32Array(inputs * outputs);
    for (let j = 0; j < outputs; j++) {
      for (let i = 0; i < inputs; i++) {
        const x = data.getFloat32(offset, true);
        if (!Number.isFinite(x)) throw new Error('Nonfinite model parameter');
        values[i * outputs + j] = x;
        offset += 4;
      }
    }
    return values;
  }
  return {
    games: u32(24) + 4294967296 * u32(28),
    w1: read(384, 96),
    b1: read(96),
    w2: read(96, 32),
    b2: read(32),
    w3: read(32),
    b3: read(1)[0],
  };
}

// One mask per source route and physical destination. Bit zero is Back-Do.
const ATTACKS = PATHS.map((path, src) => {
  const row = new Uint8Array(31);
  for (let r = src === 0 ? 1 : 0; r < 6; r++) {
    if (path[r] !== DONE) row[square(path[r])] |= 1 << r;
  }
  return row;
});
const PROGRESS = [10, 11, 12, 13, 14, 15, 16, 18, 19];
const REMAINING = Array.from({length: 30}, (_, pos) => {
  const premium = pos === 5 ? 4 : pos === 10 || pos === 23 ? 5 : 0;
  return 21 - (pos <= 20 ? pos : PROGRESS[pos - 21]) - premium;
});

function evaluator(net) {
  const {w1, b1, w2, b2, w3, b3} = net;
  const a = new Float32Array(96);
  const b = new Float32Array(32);

  function activate(id) {
    const row = id * 96;
    for (let i = 0; i < 96; i++) a[i] += w1[row + i];
  }

  function unary(id, n) {
    for (let i = 0; i < n; i++) activate(id + i);
  }

  function encodeSide(me, other, base) {
    let groups = 0,
      largest = 1,
      distance = 0;
    for (let i = 0; i < 4; ) {
      const code = me[i],
        pos = square(code),
        start = i;
      while (i < 4 && me[i] === code) i++;
      const n = i - start;
      unary(base + 4 * pos, n);
      if (code > DONE) activate(base + 124 + code - 31);
      if (pos === 0) distance += 21 * n;
      else if (pos !== DONE) {
        groups++;
        largest = Math.max(largest, n);
        distance += REMAINING[pos];
      }
    }
    unary(base + 135, groups);

    // Three adjacent 6-bit masks for captures of >= 1, 2 or 3 pieces.
    let masks = 0;
    for (let i = 0; i < 4; ) {
      const code = other[i],
        pos = square(code),
        start = i;
      while (i < 4 && other[i] === code) i++;
      if (pos === 0 || pos === DONE) continue;
      let mask = 0;
      for (const src of me) mask |= ATTACKS[src][pos];
      masks |= mask;
      if (i - start >= 2) masks |= mask << 6;
      if (i - start >= 3) masks |= mask << 12;
    }
    for (let i = 0; masks; masks >>= 1, i++) {
      if (masks & 1) activate(base + 139 + i);
    }
    unary(base + 157, largest - 1);
    unary(base + 160, Math.min(16, Math.floor((distance + 2) / 5)));
  }

  return function evaluate(game) {
    const {sides, turn, hand, rolling} = game;
    a.set(b1);
    encodeSide(sides[turn], sides[turn ^ 1], 0);
    encodeSide(sides[turn ^ 1], sides[turn], 176);
    for (let r = 0; r < 6; r++) unary(352 + r * 4, Math.min(hand[r], 4));
    unary(376, Math.min(held(hand), 6));
    if (rolling) activate(382);
    if (turn) activate(383);

    b.set(b2);
    for (let i = 0; i < 96; i++) {
      const v = a[i];
      if (v <= 0) continue;
      for (let j = 0; j < 32; j++) b[j] += v * w2[i * 32 + j];
    }
    let z = b3;
    for (let j = 0; j < 32; j++) z = Math.fround(z + w3[j] * Math.max(0, b[j]));
    return Math.fround(1 / Math.fround(1 + Math.fround(Math.exp(-z))));
  };
}

export function rankMoves(game, net, depth = 2, bonus = 2) {
  if (
    !Number.isInteger(depth) ||
    !Number.isInteger(bonus) ||
    depth < 0 ||
    depth > 2 ||
    bonus < 0 ||
    bonus > 3
  ) {
    throw new RangeError('Invalid search limits');
  }
  const evaluate = evaluator(net);
  const memo = new Map();

  // Only a turn change reverses the perspective and consumes search depth.
  function value(child, parent, d, b) {
    if (child.winner >= 0) return Number(child.winner === parent);
    if (child.turn === parent) return visit(child, d, b, false);
    return 1 - visit(child, d - 1, b, true);
  }

  function visit(g, d, b, fresh) {
    const n = held(g.hand);
    const leaf = d <= 0 || (g.rolling && !fresh && b === 0) || n > 4;
    // Each route needs six bits. Group by search budget and hand first, so
    // both cache keys are exact integers in JS, with no string serialization.
    let bucket,
      board = 0;
    if (n <= 4) {
      let flags = leaf ? 0 : 1 + (d * 4 + b) * 2 + Number(fresh);
      flags = flags * 4 + Number(g.rolling) * 2 + g.turn;
      for (const count of g.hand) flags = flags * 5 + count;
      for (const side of g.sides) for (const code of side) board = board * 64 + code;
      bucket = memo.get(flags);
      if (!bucket) memo.set(flags, (bucket = new Map()));
      const cached = bucket.get(board);
      if (cached !== undefined) return cached;
    }
    let score = 0;
    if (leaf) {
      score = Math.max(1e-7, Math.min(1 - 1e-7, evaluate(g)));
    } else if (g.rolling) {
      for (let r = 0; r < 6; r++) {
        score += WEIGHTS[r] * value(rolled(g, r), g.turn, d, fresh ? b : b - 1);
      }
      score /= 625;
    } else {
      for (const move of moves(g)) {
        score = Math.max(score, value(moved(g, move), g.turn, d, b));
        if (score === 1) break;
      }
    }
    if (bucket) bucket.set(board, score);
    return score;
  }

  return moves(game)
    .map((move) => ({
      ...move,
      probability: value(moved(game, move), game.turn, depth, bonus),
    }))
    .sort((a, b) => b.probability - a.probability);
}
