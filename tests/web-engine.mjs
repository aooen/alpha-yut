// From the repository root: make coach && node tests/web-engine.mjs (Node 22+).
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {
  createGame,
  square,
  moves,
  trace,
  throwResult,
  play,
  loadModel,
  rankMoves,
  faces,
  rollFor,
} from '../web/engine.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const binary = readFileSync(new URL('../artifacts/alpha-yut.bin', import.meta.url));
const net = loadModel(binary.buffer.slice(binary.byteOffset, binary.byteOffset + binary.byteLength));
assert.equal(net.games, 3153920);
assert.throws(() => loadModel(binary.subarray(0, -1)));
const badHeader = Buffer.from(binary);
badHeader[0] = 0;
assert.throws(() => loadModel(badHeader));
const badFloat = Buffer.from(binary);
badFloat.writeFloatLE(NaN, 36);
assert.throws(() => loadModel(badFloat));

// Enumerate all equally likely face draws for four independent 3:2 sticks.
const distribution = new Map();
for (let i = 0; i < 625; i++) {
  const mask = faces([0, 1, 2, 3].map((j) => Math.floor(i / 5 ** j) % 5));
  const step = rollFor(mask);
  distribution.set(step, (distribution.get(step) || 0) + 1);
  assert.equal(step === -1, mask === 1);
}
assert.deepEqual(
  [-1, 1, 2, 3, 4, 5].map((r) => distribution.get(r)),
  [24, 72, 216, 216, 81, 16],
);

// Preserve Back-Do after a forward roll, even when deploying captures a stack.
for (const seat of [0, 1]) {
  const start = createGame(seat);
  assert.deepEqual(throwResult(start, -1), createGame(1 - seat));
  for (const roll of [4, 5]) {
    const pending = throwResult(start, roll);
    assert.deepEqual(moves(pending), []);
    assert.throws(() => play(pending, {src: 0, roll}));
    const banked = throwResult(pending, -1);
    assert.throws(() => play(banked, {src: 0, roll: -1}));
    assert.throws(() => throwResult(banked, 2));
    const entered = play(banked, {src: 0, roll});
    const back = play(entered, {src: roll, roll: -1});
    assert.deepEqual(back.sides[seat], [0, 0, 0, roll - 1]);
    assert.equal(back.turn, 1 - seat);
    assert(back.rolling);
  }
  assert.deepEqual(start, createGame(seat));
  start.sides[seat ^ 1] = [0, 4, 5, 5];
  const hand = [4, 5, -1].reduce(throwResult, start);
  const first = play(hand, {src: 0, roll: 5});
  assert(first.rolling);
  assert.deepEqual(first.hand, [1, 0, 0, 0, 1, 0]);
  const second = play(throwResult(first, -1), {src: 5, roll: -1});
  assert(second.rolling);
  assert.equal(second.turn, seat);
  assert.deepEqual(second.sides[seat ^ 1], [0, 0, 0, 0]);
  assert.deepEqual(second.hand, [1, 0, 0, 0, 1, 0]);
}

// Each route records its entire history, including return from the exit to 19.
const outer = Array.from({length: 21}, (_, i) => i);
const routes = [
  outer,
  [5, 21, 22, 23, 24, 25, 36, 37, 38, 39, 40, 41],
  [10, 26, 27, 31, 28, 29, 34],
  [23, 32, 33, 35],
];
const forward = new Map(),
  previous = new Map();
for (const route of routes) {
  for (const [i, code] of route.entries()) {
    forward.set(code, [...route.slice(i + 1), 30]);
    if (i) previous.set(code, route[i - 1]);
  }
}
previous.set(1, 20);
assert.equal(forward.size, 41);
for (const [code, path] of forward) {
  for (const roll of [-1, 1, 2, 3, 4, 5]) {
    if (!code && roll === -1) continue;
    const steps = roll === -1 ? [previous.get(code)] : path.slice(0, roll);
    assert.deepEqual(trace(code, roll), steps.map(square));
    const g = createGame();
    g.sides[0] = [0, 0, 0, code];
    const state = throwResult(g, roll);
    const ready = state.rolling ? throwResult(state, 1) : state;
    const next = play(ready, {src: square(code), roll});
    assert.deepEqual(next.sides[0], [0, 0, 0, steps.at(-1)]);
  }
}

const merged = createGame();
merged.sides[0] = [0, 0, 23, 27];
const stack = play(throwResult(merged, 1), {src: 27, roll: 1});
assert.deepEqual(stack.sides[0], [0, 0, 31, 31]);
const nearWin = createGame(1);
nearWin.sides[1] = [20, 20, 30, 30];
const winningHand = [4, 3].reduce(throwResult, nearWin);
const won = play(winningHand, rankMoves(winningHand, net)[0]);
assert.equal(won.winner, 1);
assert.deepEqual(won.hand, [0, 0, 0, 0, 0, 0]);
assert.deepEqual(moves(won), []);
assert.throws(() => throwResult(won, 3));

// Compare every alternative, including the chosen arrival route, to the C++ coach.
const extraCodes = [
  '23@C2',
  '28@A2',
  '29@A2',
  '20@D2',
  '20@D2-A2',
  '15@B2',
  '16@B2',
  '17@B2',
  '18@B2',
  '19@B2',
  '20@19-B2',
];
const via = {15: '14', 20: '19', 23: 'A2', 28: 'C2', 29: 'C2'};
const notation = (c) => (c <= 30 ? String(c) : extraCodes[c - 31]);
let checked = 0,
  maxError = 0;
function compare(me, opp, rolls, depth, bonus) {
  const game = createGame();
  game.sides = [me, opp];
  game.rolling = false;
  for (const roll of rolls) game.hand[roll === -1 ? 0 : roll]++;
  const before = structuredClone(game);
  const actual = rankMoves(game, net, depth, bonus);
  const result = execFileSync(
    './build/alpha-yut',
    [
      'coach',
      '--me',
      me.map(notation).join(','),
      '--opp',
      opp.map(notation).join(','),
      '--rolls',
      rolls.join(','),
      '--depth',
      String(depth),
      '--bonus',
      String(bonus),
      '--json',
    ],
    {cwd: root, encoding: 'utf8'},
  );
  const {choices, best} = JSON.parse(result);
  assert.equal(actual.length, choices.length);
  assert.equal(actual[0].src, best.src);
  assert.equal(actual[0].roll, best.roll);
  for (const option of choices) {
    const {src, roll, dest: dst, moved: count, captured: caught, joined} = option;
    const picked = actual.find((m) => m.src === src && m.roll === roll);
    assert(picked);
    const {probability, ...move} = picked;
    assert.deepEqual(move, {src, roll, dst, count, caught, joined});
    const code = play(game, move).sides[0].find((c) => square(c) === dst);
    assert.equal(via[code] ?? notation(code).split('@')[1] ?? null, option.via);
    const error = Math.abs(option.probability - probability);
    assert(error < 3e-6, JSON.stringify({game, option, picked}));
    maxError = Math.max(maxError, error);
    checked++;
  }
  assert.deepEqual(game, before);
}

for (let code = 0; code <= 41; code++) {
  const opp = [4, 8, 11, 19].map((c) => (c === square(code) ? 0 : c)).sort((a, b) => a - b);
  compare([0, 0, code, code], opp, [-1, 1, 2, 3, 4, 5], 0, 0);
}
for (const [depth, bonus] of [
  [0, 0],
  [1, 1],
  [2, 1],
  [2, 2],
]) {
  compare([1, 1, 5, 31], [0, 8, 8, 34], [4, 2], depth, bonus);
  compare([3, 6, 10, 17], [5, 8, 12, 19], [2], depth, bonus);
  compare([0, 22, 30, 35], [0, 0, 23, 28], [-1, 1], depth, bonus);
  compare([0, 0, 0, 0], [0, 0, 4, 4], [4, -1], depth, bonus);
}
console.log('Web engine passed. Native choices:', checked, 'max probability error:', maxError);
