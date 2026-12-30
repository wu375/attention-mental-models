// Run with node tests/dsa-rules.mjs. The reference read here masks the
// original dense MLA logits, independently of the sparse gather path.
import assert from 'node:assert/strict';
import { variant, compute, makeWeights, cachePerToken, memoryAt } from '../js/model.js';

const dsa = variant('dsa'), mla = variant('mla');
const W = makeWeights(dsa), base = makeWeights(mla);
assert.equal(cachePerToken(dsa), 7);
for (const name of Object.keys(base)) assert.deepEqual(W[name], base[name]);
const sum = xs => xs.reduce((s, x) => s + x, 0);
const dot = (a, b) => sum(a.map((v, i) => v * b[i]));
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-10, a + ' ≠ ' + b);
let n = 0, negative = false, skippedSelf = false;
for (const sentence of ['one', 'the cat sat on the mat', 'one two three four five six seven eight nine ten',
                         'the cat the cat the cat', 'same same same same']) {
  const words = sentence.split(' ');
  const sparse = compute(words, dsa, W), dense = compute(words, mla, base);
  for (const [t, s] of sparse.entries()) {
    n++;
    assert.deepEqual(s, compute(words.slice(0, t + 1), dsa, W).at(-1));
    assert.equal(memoryAt(dsa, t + 1), (t + 1) * 7);
    assert.deepEqual(s.q, dense[t].q);
    assert.deepEqual(s.c, dense[t].c);
    assert.equal(s.probes.length, t + 1);
    const index = dense.slice(0, t + 1).map(({ x }, i) => {
      const raw = W.Wik.map(row => dot(row, x));
      const centered = raw.map(z => z - sum(raw) / 3);
      const key = centered.map(z => z / Math.sqrt(dot(centered, centered) / 3 + 1e-5));
      key.forEach((v, j) => close(v, sparse[i].ik[j]));
      const score = sum(W.Wiw.map((row, h) => {
        const q = W.Wiq.slice(3 * h, 3 * h + 3).map(w => dot(w, s.x));
        const term = dot(row, s.x) * Math.max(0, dot(q, key)) / Math.sqrt(6);
        close(term, s.probes[i].terms[h]);
        if (term < 0) negative = true;
        return term;
      }));
      close(score, s.probes[i].score);
      return { score, i };
    });
    index.sort((a, b) => b.score - a.score || a.i - b.i);
    const chosen = index.slice(0, 2).map(v => v.i).sort((a, b) => a - b);
    if (!chosen.includes(t)) skippedSelf = true;
    assert.deepEqual(s.selected, chosen);
    assert.deepEqual(s.kv, chosen.map(i => ({ k: dense[i].k, v: dense[i].v })));
    if (t < 2) assert.deepEqual(s.o, dense[t].o);
    for (let h = 0; h < 4; h++) {
      const logits = dense[t].scores[h];
      const max = Math.max(...chosen.map(i => logits[i]));
      const a = logits.map((v, i) => chosen.includes(i) ? Math.exp(v - max) : 0);
      const weights = a.map(z => z / sum(a));
      close(sum(s.w[h]), 1);
      weights.forEach((z, i) => {
        assert.equal(s.scores[h][i], chosen.includes(i) ? logits[i] : null);
        if (!chosen.includes(i)) assert.equal(s.w[h][i], 0);
        close(z, s.w[h][i]);
      });
      for (const j of [2 * h, 2 * h + 1]) close(s.o[j], dot(weights, dense.map(row => row.v[j])));
    }
  }
}
assert.ok(negative && skippedSelf);
assert.deepEqual(compute(['x','x','x'], dsa, W)[2].selected, [0, 1]);
console.log('DSA index, masking and dense MLA reference agree over ' + n + ' steps.');
