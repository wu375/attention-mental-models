// Independent checks of LSTM, NTM and Plastic CTM against their equations.
import assert from 'node:assert/strict';
import { compute, makeWeights, variant } from '../js/model.js';
import { PCTM_SIZE } from '../js/neuron-model.js';
import { NTM_SIZE } from '../js/ntm-model.js';

const near = (a, b, tol = 1e-9) => assert(Math.abs(a - b) < tol, `${a} != ${b}`);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const sig = (x) => 1 / (1 + Math.exp(-x));
const sum = (a) => a.reduce((x, y) => x + y, 0);
const sentences = [['the'], ['the', 'cat'], 'the cat sat on the mat'.split(' '), 'one two three four five six seven eight nine ten'.split(' ')];
let count = 0;

for (const words of sentences) {
  // ---- LSTM (Hochreiter & Schmidhuber 1997, forget gate: Gers et al. 2000) ----
  {
    const spec = variant('lstm');
    const W = makeWeights(spec);
    const steps = compute(words, spec, W);
    steps.forEach((s, t) => {
      const xh = [...s.x, ...s.h0];
      const gate = (G, act) => G.W.map((row, r) => act(dot(row, xh) + G.b[r]));
      [['i', sig], ['f', sig], ['g', Math.tanh], ['o', sig]].forEach(([k, act]) => gate(W[k], act).forEach((v, r) => near(s[k][r], v)));
      s.c.forEach((v, r) => near(v, s.f[r] * s.c0[r] + s.i[r] * s.g[r]));
      s.h.forEach((v, r) => near(v, s.o[r] * Math.tanh(s.c[r])));
      if (t > 0) {
        assert.deepEqual(s.c0, steps[t - 1].c);
        assert.deepEqual(s.h0, steps[t - 1].h);
      } else assert(s.c0.every((v) => v === 0) && s.h0.every((v) => v === 0));
      count++;
    });
  }
  // ---- NTM (Graves et al. 2014, eqs. 2-9; order as in Collier & Beel's ntm.py) ----
  {
    const spec = variant('ntm');
    const W = makeWeights(spec);
    const steps = compute(words, spec, W);
    const { N } = NTM_SIZE;
    steps.forEach((s, t) => {
      for (const h of [s.read, s.write]) {
        for (const w of [h.wc, h.wg, h.wt, h.w]) {
          near(sum(w), 1, 1e-9);
          assert(w.every((v) => v >= 0));
        }
        // eq. 5-6: content weights ∝ exp(β cos(k, M(i))) on the memory as it was
        const cos = s.M0.map((row) => dot(h.k, row) / (Math.sqrt(dot(h.k, h.k)) * Math.sqrt(dot(row, row)) + 1e-8));
        const e = cos.map((c) => Math.exp(h.beta * c));
        h.wc.forEach((v, i) => near(v, e[i] / sum(e)));
        // eq. 7
        h.wg.forEach((v, i) => near(v, h.g * h.wc[i] + (1 - h.g) * h.prev[i]));
        // eq. 8 as a circulant matrix: w̃ = C w^g, C[i][j] = s(i − j) for i − j in {−1, 0, +1} (mod N)
        const C = Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => {
          const d = (((i - j) % N) + N) % N;
          return d === 0 ? h.s[1] : d === 1 ? h.s[2] : d === N - 1 ? h.s[0] : 0;
        }));
        h.wt.forEach((v, i) => near(v, dot(C[i], h.wg)));
        // eq. 9
        const p = h.wt.map((v) => v ** h.gamma);
        h.w.forEach((v, i) => near(v, p[i] / sum(p)));
        assert(h.beta >= 0 && h.g > 0 && h.g < 1 && h.gamma >= 1);
      }
      // eq. 2: read from the memory before this token's write
      s.r.forEach((v, j) => near(v, s.M0.reduce((a, row, i) => a + s.read.w[i] * row[j], 0)));
      // eqs. 3-4: erase, then add
      s.M.forEach((row, i) => row.forEach((v, j) => near(v, s.M0[i][j] * (1 - s.write.w[i] * s.e[j]) + s.write.w[i] * s.a[j])));
      if (t > 0) {
        const p = steps[t - 1];
        assert.deepEqual(s.M0, p.M);
        assert.deepEqual(s.rPrev, p.r);
        assert.deepEqual(s.read.prev, p.read.w);
        assert.deepEqual(s.write.prev, p.write.w);
      }
      count++;
    });
  }
  // ---- Plastic CTM (Regan et al., TMLR; SakanaAI/plastic-rnns models/cells/ctm.py) ----
  {
    const spec = variant('pctm');
    const W = makeWeights(spec);
    const steps = compute(words, spec, W);
    const { D } = PCTM_SIZE;
    const fro = (A) => Math.sqrt(A.flat().reduce((a, b) => a + b * b, 0));
    // the fixed weights are orthogonal
    W.Wfix.forEach((r1, i) => W.Wfix.forEach((r2, j) => near(dot(r1, r2), i === j ? 1 : 0, 1e-9)));
    steps.forEach((s, t) => {
      // P is last tick's synchronization grid (zero before the first tick)
      if (t === 0) assert(s.P.flat().every((v) => v === 0));
      else assert.deepEqual(s.P, steps[t - 1].Smat);
      near(fro(s.G), 1, 1e-6);
      // the plastic part is always β = 0.3 of the fixed part's size
      if (t > 0) near(fro(s.P.map((row) => row.map((v) => v * s.alphaP))), 0.3 * fro(W.Wfix), 1e-6);
      // a = LN(Gᵀ u), u = W_down [x; z] + b
      const u = W.Wdown.map((row, r) => dot(row, [...s.x, ...s.zPrev]) + W.bdown[r]);
      const pre = s.G[0].map((_, j) => s.G.reduce((a, row, i) => a + u[i] * row[j], 0));
      const m = sum(pre) / D;
      const sd = Math.sqrt(pre.reduce((a, v) => a + (v - m) ** 2, 0) / D + 1e-5);
      s.a.forEach((v, j) => near(v, (pre[j] - m) / sd));
      // FIFO window of pre-activations
      s.A.forEach((row, d) => {
        row.slice(0, -1).forEach((v, k) => near(v, s.A0[d][k + 1]));
        near(row.at(-1), s.a[d]);
      });
      // synchronization over all ordered pairs, closed form, then RMSNorm
      const zs = steps.slice(0, t + 1).map((x) => x.z);
      const raw = s.keep.map((k, p) => {
        const i = Math.floor(p / D);
        const j = p % D;
        let num = 0, den = 0;
        zs.forEach((z, tau) => { const w = k ** (zs.length - 1 - tau); num += w * z[i] * z[j]; den += w; });
        return num / (Math.sqrt(den) + 1e-8);
      });
      const rms = Math.sqrt(raw.reduce((a, b) => a + b * b, 0) / raw.length + 1e-8);
      raw.forEach((v, p) => near(s.S[p], v / rms, 1e-9));
      // the output reads row 1 of S
      s.y.forEach((v, r) => near(v, dot(W.Wout[r], s.S.slice(0, D)) + W.bout[r]));
      count++;
    });
  }
}
console.log(`${count} LSTM tokens, NTM tokens and Plastic CTM ticks verified against their gate, addressing, erase/add and synchronization equations.`);
