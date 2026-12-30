// Independent small-array checks for DeepSeek-V4, §2.3 and inference/model.py.
import assert from 'node:assert/strict';
import { compute, makeWeights, memoryAt, variant } from '../js/model.js';

const sum = (a) => a.reduce((s, v) => s + v, 0);
const dot = (x, y) => sum(x.map((v, i) => v * y[i]));
const project = (M, x) => M.map((row) => dot(row, x));
const normalize = (x) => x.map((v) => v / Math.sqrt(dot(x, x) / x.length + 1e-6));
const near = (a, b) => assert(Math.abs(a - b) < 1e-10, a + ' != ' + b);
const check = (x, y) => {
  assert.equal(x.length, y.length);
  x.forEach((v, i) => near(v, y[i]));
};

// Recompute each coordinate directly from token positions and learned matrices,
// independent of the streaming implementation and its overlap buffer.
function checkBlock(block, positions, start, steps, W, stride) {
  const result = W.current.C.map((_, j) => {
    let numerator = 0, denominator = 0;
    const masses = [];
    for (const pos of positions) {
      const { C, Z, bias } = pos < start ? W.previous : W.current;
      const mass = Math.exp(dot(Z[j], steps[pos].x) + bias[pos % stride][j]);
      masses.push(mass);
      denominator += mass;
      numerator += mass * dot(C[j], steps[pos].x);
    }
    check(block.shares[j], masses.map((v) => v / denominator));
    return numerator / denominator;
  });
  check(block.sum, result);
  check(block.kv, normalize(result));
}

let count = 0;
for (const kind of ['csa', 'hca']) {
  const csa = kind === 'csa', stride = csa ? 2 : 3;
  const spec = variant(kind), W = makeWeights(spec);
  assert.equal(spec.kind, kind);
  assert.equal(memoryAt(spec, 0), 0);
  for (const sentence of ['the cat sat on the mat', 'one two three four five six seven eight nine ten', 'q q q q q q q']) {
    const words = sentence.split(' ');
    const steps = compute(words, spec, W);
    steps.forEach((s, t) => {
      const n = t + 1, num = Math.floor(n / stride);
      // Appending future tokens must never change an earlier read, including
      // the very first completed block and partial tails at each boundary.
      assert.deepEqual(compute(words.slice(0, n), spec, W).at(-1), s);
      assert.equal(s.blocks.length, num);
      assert.equal(!!s.write, n % stride === 0);
      assert.equal(s.workspace, 6 * (n % stride + (csa && n >= stride ? stride : 0)));
      assert.equal(memoryAt(spec, n), Math.min(2, n) * 6 + num * (csa ? 8 : 6));
      const local = steps.slice(Math.max(0, n - 2), n);
      assert.deepEqual(s.recent.map((e) => e.kv), local.map((e) => e.kv));
      check(s.kv, normalize(project(W.local, s.x)));
      const latent = normalize(project(W.down, s.x));
      check(s.q, normalize(project(W.up, latent)));
      if (s.write) {
        const start = n - stride;
        const first = csa ? Math.max(0, start - stride) : start;
        const positions = Array.from({ length: n - first }, (_, i) => first + i);
        assert.deepEqual(s.write.parts.map((p) => p.t), positions);
        checkBlock(s.write, positions, start, steps, W, stride);
        if (csa) checkBlock(s.write.index, positions, start, steps, W.index, stride);
      }

      let picked = s.blocks;
      if (csa) {
        const rankScores = s.blocks.map((b) => sum(W.index.queries.map((M, h) =>
          Math.max(0, dot(project(M, latent), b.index.kv)) * dot(W.index.headWeights[h], s.x) / 2
        )));
        check(s.index.scores, rankScores);
        const best = rankScores.indexOf(Math.max(...rankScores));
        picked = num ? [s.blocks[best]] : [];
      } else {
        assert.equal(s.index, null);
      }
      const attended = [...picked, ...s.recent];
      assert.deepEqual(s.read, attended);
      const masses = attended.map((e) => Math.exp(dot(s.q, e.kv) / Math.sqrt(6)));
      const total = sum(masses) + Math.exp(W.sink);
      near(s.sink.weight, Math.exp(W.sink) / total);
      check(s.w[0], masses.map((m) => m / total));
      check(s.o, s.q.map((_, j) => sum(attended.map((e, i) => masses[i] * e.kv[j])) / total));
      count++;
    });
  }
}
console.log(count + ' CSA and HCA steps checked for causal grouping, pooling, ranking, shared key/value reads, sinks and memory.');
