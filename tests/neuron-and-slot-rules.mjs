// Independent checks of the CTM, CMM and Trellis recurrences against the papers' closed forms.
import assert from 'node:assert/strict';
import { compute, makeWeights, variant } from '../js/model.js';
import { CTM_SIZE, CMM_SIZE } from '../js/neuron-model.js';

const near = (a, b, tol = 1e-9) => assert(Math.abs(a - b) < tol, `${a} != ${b}`);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const silu = (x) => x / (1 + Math.exp(-x));
const sentences = [['the'], ['the', 'cat'], 'the cat sat on the mat'.split(' '), 'one two three four five six seven eight nine ten'.split(' ')];
let count = 0;

for (const words of sentences) {
  // ---- CTM ----
  {
    const spec = variant('ctm');
    const W = makeWeights(spec);
    const steps = compute(words, spec, W);
    assert.equal(steps.length, CTM_SIZE.ticks);
    steps.forEach((s, t) => {
      // FIFO: oldest column leaves, the synapse output is appended as the newest
      s.A.forEach((row, d) => {
        row.slice(0, -1).forEach((v, m) => near(v, s.A0[d][m + 1]));
        near(row.at(-1), s.a[d]);
        near(s.dropped[d], s.A0[d][0]);
      });
      near(s.w.reduce((a, b) => a + b, 0), 1);
      // Appendix H, eq. 13: S_ij = Σ_τ e^{−r(t−τ)} z_i z_j / √(Σ_τ e^{−r(t−τ)})
      // output pairs use z⁰ … z^{t+1}; action pairs use z⁰ … z^t
      const zs = [W.z0, ...steps.slice(0, t + 1).map((x) => x.z)];
      s.outPairs.forEach(([i, j], p) => {
        let num = 0, den = 0;
        zs.forEach((z, tau) => { const w = s.keepOut[p] ** (zs.length - 1 - tau); num += w * z[i] * z[j]; den += w; });
        near(s.Sout[p], num / Math.sqrt(den));
      });
      const za = zs.slice(0, -1);
      s.actPairs.forEach(([i, j], p) => {
        let num = 0, den = 0;
        za.forEach((z, tau) => { const w = s.keepAct[p] ** (za.length - 1 - tau); num += w * z[i] * z[j]; den += w; });
        near(s.Sact[p], num / Math.sqrt(den));
      });
      assert(s.certainty >= 0 && s.certainty <= 1);
      // the input's keys and values never change between ticks
      assert.deepEqual(s.K, steps[0].K);
      count++;
    });
  }
  // ---- CMM ----
  {
    const spec = variant('cmm');
    const W = makeWeights(spec);
    const steps = compute(words, spec, W);
    steps.forEach((s, t) => {
      assert.equal(s.A.length, CMM_SIZE.MS);
      s.A.slice(0, -1).forEach((col, m) => col.forEach((v, d) => near(v, s.A0[m + 1][d])));
      s.a.forEach((v, d) => near(s.A.at(-1)[d], v));
      // the Transformer reads the previous long-term memory and the updated window
      assert.deepEqual(s.X.slice(1, 1 + CMM_SIZE.ML), s.B0);
      assert.deepEqual(s.X.slice(1 + CMM_SIZE.ML), s.A);
      s.attn.forEach((row) => near(row.reduce((a, b) => a + b, 0), 1));
      // long-term memory is LayerNormed: mean 0 per token
      s.B.forEach((col) => near(col.reduce((a, b) => a + b, 0) / col.length, 0, 1e-6));
      // synchronization: α/β is a decayed weighted average of z_i z_j (no square root), then RMSNorm
      const zs = steps.slice(0, t + 1).map((x) => x.z);
      const raw = s.pairs.map(([i, j], p) => {
        let num = 0, den = 0;
        zs.forEach((z, tau) => { const w = s.keep[p] ** (zs.length - 1 - tau); num += w * z[i] * z[j]; den += w; });
        return num / den;
      });
      const rms = Math.sqrt(raw.reduce((a, b) => a + b * b, 0) / raw.length + 1e-8);
      raw.forEach((v, p) => near(s.S[p], (v + 1e-8) / rms, 1e-7));
      count++;
    });
  }
  // ---- Trellis ----
  {
    const spec = variant('trellis');
    const W = makeWeights(spec);
    const steps = compute(words, spec, W);
    steps.forEach((s) => {
      for (const [P, M0, inp] of [[s.kp, s.MK0, s.k], [s.vp, s.MV0, s.v]]) {
        // eq. 8: M_t = β M_{t−1} − γ ∇, with ∇ the gradient of ½‖φ(M k) − α‖² at M_{t−1} (finite differences)
        const loss = (M) => 0.5 * M.map((row, r) => silu(dot(row, inp)) - s.alpha[r]).reduce((a, e) => a + e * e, 0);
        P.next.forEach((row, r) => row.forEach((v, c) => {
          const h = 1e-6;
          const plus = M0.map((rr, i) => rr.map((x, j) => (i === r && j === c ? x + h : x)));
          const minus = M0.map((rr, i) => rr.map((x, j) => (i === r && j === c ? x - h : x)));
          const grad = (loss(plus) - loss(minus)) / (2 * h);
          near(v, s.beta * M0[r][c] - s.gamma * grad, 1e-6);
        }));
      }
      // read: ŷ = MK q, s = LN(SiLU(ŷ)), y = φ(MVᵀ s)
      s.yhat.forEach((v, r) => near(v, dot(s.MK[r], s.q)));
      near(s.sw.reduce((a, b) => a + b, 0), 0, 1e-6);
      s.o.forEach((v, c) => near(v, silu(s.MV.reduce((a, row, r) => a + row[c] * s.sw[r], 0))));
      count++;
    });
  }
}
console.log(`${count} CTM ticks, CMM steps and Trellis tokens verified against closed-form synchronization, FIFO windows and finite-difference gradients.`);
