import assert from 'node:assert/strict';
import { compute, makeWeights, variant, tokenize, memoryAt, isFixed, cachePerToken } from '../js/model.js';
import { loopMemory, loopWeights } from '../js/loop-model.js';

const loop = variant('loop'), vanilla = variant('single');
const near = (x, y) => assert.ok(Math.abs(x - y) < 1e-10, `${x} != ${y}`);
const vector = (a, b) => {
  assert.equal(a.length, b.length);
  a.forEach((x, i) => near(x, b[i]));
};
assert.equal(loop.passes, 3);
assert.equal(isFixed(loop), false);
assert.equal(cachePerToken(loop), 36);
const W = makeWeights(loop);
assert.deepEqual(W, makeWeights(vanilla));
assert.equal(loopWeights(loop, W), W);
const before = structuredClone(W);
const example = 'Alice put her keys in the blue bag';
const inputs = ['alone', 'the cat', 'the cat sat on the mat', 'same same same', example,
  'one two three four five six seven eight nine ten'];

// Independent depth-major traversal. Compute all positions of one pass at
// once, then pass the WHOLE sequence to the next invocation of the block.
// There are no cache arrays here. Only the causal prefix participates.
const sum = a => a.reduce((x, y) => x + y, 0);
const dot = (x, y) => sum(x.map((v, i) => v * y[i]));
const project = (M, x) => M.map(row => dot(row, x));
for (const sentence of inputs) {
  const { words } = tokenize(sentence);
  const steps = compute(words, loop, W);
  const single = compute(words, vanilla, W);
  assert.equal(steps.length, words.length);
  let hidden = single.map(s => s.x);
  for (let r = 0; r < 3; r++) {
    const keys = hidden.map(x => project(W.Wk, x));
    const values = hidden.map(x => project(W.Wv, x));
    hidden = hidden.map((x, t) => {
      const a = steps[t].passes[r];
      assert.equal(a.input, r ? steps[t].passes[r - 1].o : steps[t].x);
      vector(a.input, x);
      const q = project(W.Wq, x);
      vector(a.q, q);
      vector(a.k, keys[t]);
      vector(a.v, values[t]);
      const scores = keys.slice(0, t + 1).map(k => dot(q, k) / Math.sqrt(6));
      const numerators = scores.map(Math.exp);
      const weights = numerators.map(u => u / sum(numerators));
      vector(a.scores[0], scores);
      vector(a.w[0], weights);
      near(sum(a.w[0]), 1);
      const result = x.map((_, i) => sum(weights.map((w, j) => w * values[j][i])));
      vector(a.o, result);
      if (r === 0) {
        for (const key of ['q', 'k', 'v', 'scores', 'w', 'o']) assert.deepEqual(a[key], single[t][key]);
      }
      return result;
    });
  }
  steps.forEach((step, t) => {
    assert.equal(step.passes.length, 3);
    vector(step.o, hidden[t]);
    assert.equal(memoryAt(loop, t), 36 * t);
    assert.equal(loopMemory(loop, t + 1), 36 * (t + 1));
    // A future word cannot affect any of this token's three reads.
    assert.deepEqual(step, compute(words.slice(0, t + 1), loop, W).at(-1));
  });
  if (sentence === example) {
    const passes = steps.at(-1).passes;
    assert.deepEqual(passes.map(p => {
      const peak = Math.max(...p.w[0]);
      return [words[p.w[0].indexOf(peak)], (100 * peak).toFixed(2), p.o[0].toFixed(4)];
    }), [['her', '42.14', '0.3691'], ['blue', '15.63', '0.3308'], ['bag', '22.02', '0.0974']]);
    assert.equal(memoryAt(loop, steps.length), 288);
  }
}
assert.deepEqual(W, before);
console.log('Looped Transformer checks passed for all three depths and six inputs');
