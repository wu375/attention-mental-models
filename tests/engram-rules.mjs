// Single-stream Engram. Check addressing and gating separately so a correct
// residual cannot hide a different retrieval rule or a different gate.
import assert from 'node:assert/strict';
import { compute, makeWeights, memoryAt, variant } from '../js/model.js';

const spec = variant('engram');
const W = makeWeights(spec);
const before = structuredClone(W);
const run = sentence => compute(sentence.split(' '), spec, W);
const near = (a, b) => assert(Math.abs(a - b) < 1e-10, `${a} != ${b}`);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const rms = a => Math.sqrt(dot(a, a) / 6 + 1e-6);
const steps = run('the cat sat on the mat');
assert.deepEqual(W.tables.map(A => A.length), [3, 5, 7, 11]);
assert.equal(W.tables.flat(2).length, 52);
assert.deepEqual([0, 1, 2, 3, 1000].map(n => memoryAt(spec, n)), [0, 1, 2, 2, 2]);
assert.deepEqual(steps[0].window.map(w => w.id), [0, 0, 834]);
assert.deepEqual(steps[2].addresses, [0, 4, 1, 9]);
for (const [t, s] of steps.entries()) {
  // Construct addresses independently from the original stream.
  const ids = [0, 0, ...steps.slice(0, t + 1).map(u => u.window[2].id)];
  assert.deepEqual(s.window.map(w => w.id), ids.slice(-3));
  assert.deepEqual(s.history.map(w => w.id), ids.slice(-2));
  const a = 19 * ids.at(-1) ^ 31 * ids.at(-2);
  const b = a ^ 43 * ids.at(-3);
  assert.deepEqual(s.addresses, [a % 3, a % 5, b % 7, b % 11]);
  const rows = s.addresses.map((r, i) => W.tables[i][r]);
  assert.deepEqual(s.rows, rows);
  assert.deepEqual(s.e, rows.flat());
  const k = W.Wk.map(row => dot(row, rows.flat()));
  const v = W.Wv.map(row => dot(row, rows.flat()));
  const score = dot(s.h, k) / (rms(s.h) * rms(k) * Math.sqrt(6));
  const gate = 1 / (1 + Math.exp(-score));
  near(s.score, score);
  near(s.gate, gate);
  assert.deepEqual(s.k, k);
  assert.deepEqual(s.v, v);
  s.o.forEach((value, i) => {
    near(s.gated[i], gate * v[i]);
    near(value, s.h[i] + gate * v[i]);
  });
}

// A repeated suffix can have a different context. Its rows must be identical.
const first = run('red the cat sat').at(-1);
const other = run('blue the cat sat').at(-1);
assert.deepEqual(first.addresses, other.addresses);
assert.deepEqual(first.e, other.e);
assert.notDeepEqual(first.h, other.h);
assert.notEqual(first.gate, other.gate);
assert.deepEqual(run('café')[0].addresses, run('CAFE')[0].addresses);
// A real collision in one head need not collide in the second.
assert.equal(steps[0].addresses[0], steps[2].addresses[0]);
assert.notEqual(steps[0].addresses[1], steps[2].addresses[1]);
// Prefix invariance, repeatability, long inputs and read-only parameters.
assert.deepEqual(run('the cat sat'), steps.slice(0, 3));
assert.deepEqual(run('the'), [steps[0]]);
assert(run('one two three four five six seven eight nine ten').every(s => s.o.every(Number.isFinite)));
assert.deepEqual(W, before);
assert.deepEqual(W, makeWeights(spec));
console.log('Engram lookup, context gate, residual and memory checks passed.');
