// Neural Turing Machine (Graves, Wayne & Danihelka 2014, arXiv 1410.5401), toy-sized, with
// seeded random (untrained) weights. Equations are the paper's; what the paper leaves open
// (activations, step order, initial state) follows Collier & Beel 2018 (arXiv 1807.08518,
// MarkPKCollier/NeuralTuringMachine, ntm.py), the implementation that made NTMs train reliably.
//
// One token, in the order ntm.py runs it:
//   1. h = tanh(W_c [x; r_{t−1}] + b_c)            a feedforward controller (C&B use an LSTM)
//   2. each head reads its parameters off h:
//        key k = tanh(·), strength β = softplus(·), gate g = σ(·), shift s = softmax(·) over −1, 0, +1,
//        sharpening γ = 1 + softplus(·); the write head also erase e = σ(·) and add a = tanh(·)
//   3. addressing, both heads, on the memory as it was (M_{t−1}) and the head's last weighting:
//        content      w^c(i) = softmax_i(β cos(k, M(i)))          eqs. 5-6
//        interpolate  w^g = g w^c + (1 − g) w_{t−1}               eq. 7
//        shift        w̃(i) = Σ_j w^g(j) s(i − j)   (circular)      eq. 8
//        sharpen      w(i) = w̃(i)^γ / Σ_j w̃(j)^γ                eq. 9
//   4. read  r = Σ_i w^r(i) M_{t−1}(i)                            eq. 2 (before this token's write)
//   5. erase M̃(i) = M_{t−1}(i) ⊙ (1 − w^w(i) e), then add M(i) = M̃(i) + w^w(i) a   eqs. 3-4
//   6. y = W_y [h; r] + b_y                                       (no activation; ntm.py)
// Initial state: memory a small constant (C&B: trains fastest of the three they tried), so every
// row starts the same; r₀ and each head's w₀ are learned biases (here: the read head starts on
// row 0, the write head on the last row, so its first step lands on row 0). Biases on g and s are chosen so the write head mostly steps along (location) and the
// read head mostly looks things up (content), the two modes the paper shows.
// Left out: the ±20 clipping of head outputs, several heads of each kind.

import { rng, gauss, matvec, add, softmax, sigmoid, softplus, dot, zeros } from './math.js';

export const NTM_SIZE = { N: 6, W: 6 };
const mat = (r, rows, cols, s) => Array.from({ length: rows }, () => Array.from({ length: cols }, () => gauss(r) * s));

export function ntmWeights(d) {
  const { W } = NTM_SIZE;
  const r = rng(71);
  const H = d; // controller size
  const head = (bias) => ({
    k: { W: mat(r, W, H, 1.2 / Math.sqrt(H)), b: zeros(W) },
    beta: { w: mat(r, 1, H, 0.5)[0], b: bias.beta },
    g: { w: mat(r, 1, H, 0.5)[0], b: bias.g },
    s: { W: mat(r, 3, H, 0.4), b: bias.s },
    gamma: { w: mat(r, 1, H, 0.3)[0], b: bias.gamma },
  });
  const write = {
    ...head({ beta: 1, g: -3, s: [-1, -1, 2.5], gamma: 0.8 }),
    e: { W: mat(r, W, H, 0.6), b: zeros(W).map(() => -0.5) },
    a: { W: mat(r, W, H, 1.4 / Math.sqrt(H)), b: zeros(W) },
  };
  const read = head({ beta: 6, g: 2.5, s: [0, 1.5, 0], gamma: 0.5 });
  // the read key is made the way the write head makes what it adds, so a word that comes
  // back looks up the row its first occurrence wrote (what a trained NTM learns on recall tasks)
  read.k = write.a;
  return {
    Wc: mat(r, H, d + W, 1.4 / Math.sqrt(d + W)),
    bc: zeros(H),
    read,
    write,
    Wy: mat(r, d, H + W, 1 / Math.sqrt(H + W)),
    by: zeros(d),
    // learned initial state
    r0: zeros(W).map(() => Math.tanh(0.1 * gauss(r))),
    w0r: softmax([4, 0, 0, 0, 0, 0]),
    w0w: softmax([0, 0, 0, 0, 0, 4]),
    M0: 1e-6,
  };
}

const cosine = (u, v) => dot(u, v) / (Math.sqrt(dot(u, u)) * Math.sqrt(dot(v, v)) + 1e-8);

// eqs. 5-9 for one head; returns every stage so the scene can show them in turn
export function address(M, prev, k, beta, g, s, gamma) {
  const N = M.length;
  const sim = M.map((row) => cosine(k, row));
  const wc = softmax(sim.map((c) => beta * c));
  const wg = wc.map((c, i) => g * c + (1 - g) * prev[i]);
  // s = [s(−1), s(0), s(+1)]: w̃(i) = Σ_j wg(j) s(i − j)
  const wt = wg.map((_, i) => [-1, 0, 1].reduce((acc, sh, m) => acc + wg[(i - sh + N) % N] * s[m], 0));
  const pw = wt.map((v) => v ** gamma);
  const z = pw.reduce((a, b) => a + b, 0);
  const w = pw.map((v) => v / z);
  return { sim, wc, wg, wt, w };
}

function headParams(P, h) {
  return {
    k: add(matvec(P.k.W, h), P.k.b).map(Math.tanh),
    beta: softplus(dot(P.beta.w, h) + P.beta.b),
    g: sigmoid(dot(P.g.w, h) + P.g.b),
    s: softmax(add(matvec(P.s.W, h), P.s.b)),
    gamma: 1 + softplus(dot(P.gamma.w, h) + P.gamma.b),
  };
}

export function computeNTM(words, xs, P) {
  const { N, W } = NTM_SIZE;
  let M = Array.from({ length: N }, () => new Array(W).fill(P.M0));
  let rPrev = P.r0;
  let wr = P.w0r;
  let ww = P.w0w;
  return words.map((word, t) => {
    const x = xs[t];
    const h = add(matvec(P.Wc, [...x, ...rPrev]), P.bc).map(Math.tanh);
    const rp = headParams(P.read, h);
    const wp = headParams(P.write, h);
    const e = add(matvec(P.write.e.W, h), P.write.e.b).map(sigmoid);
    const a = add(matvec(P.write.a.W, h), P.write.a.b).map(Math.tanh);
    const rd = { ...rp, prev: wr, ...address(M, wr, rp.k, rp.beta, rp.g, rp.s, rp.gamma) };
    const wr_ = { ...wp, prev: ww, ...address(M, ww, wp.k, wp.beta, wp.g, wp.s, wp.gamma) };
    const M0 = M;
    const r = M0[0].map((_, j) => M0.reduce((acc, row, i) => acc + rd.w[i] * row[j], 0));
    const Me = M0.map((row, i) => row.map((v, j) => v * (1 - wr_.w[i] * e[j])));
    M = Me.map((row, i) => row.map((v, j) => v + wr_.w[i] * a[j]));
    const y = add(matvec(P.Wy, [...h, ...r]), P.by);
    const step = { word, x, rPrev, h, read: rd, write: wr_, e, a, M0, Me, M, r, y, o: y, q: rd.k, k: wr_.k, v: a };
    rPrev = r;
    wr = rd.w;
    ww = wr_.w;
    return step;
  });
}
