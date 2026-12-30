// Continuous Thought Machine (CTM) and Continuous Memory Machine (CMM): toy-sized but
// step-for-step re-creations of the official code, with seeded random (untrained) weights.
//
// CTM (Darlow et al. 2025, arXiv 2505.05522; SakanaAI/continuous-thought-machines,
// models/ctm.py ContinuousThoughtMachine.forward). The input is fixed and attended on
// every internal tick. One tick, in the order the code runs it:
//   1. S_action = α/√β over the action neuron pairs (eqs. 16-17, recursion with decay e^(−r))
//   2. q = W_in S_action                                   (eq. 7)
//   3. o = Attention(q, K, V) over the input tokens        (eq. 8; one head here)
//   4. a = LN(GLU(W_syn [o; z] + b))                       (eq. 1; synapse of depth 1)
//   5. A ← [A without its oldest column, a]                (eq. 2; FIFO of the last M pre-activations)
//   6. z_d = GLU(W2_d GLU(W1_d A_d + b1_d) + b2_d)         (eq. 3; one tiny model per neuron)
//   7. S_out = α/√β over the output neuron pairs, now including the new z
//   8. y = W_out S_out                                     (eq. 6)
// Pairs: the "dense" (first-last) selection: output pairs from the first J neurons,
// action pairs from the last J, upper triangle including the diagonal.
// Left out: the backbone and kv LayerNorm (the input keys and values are the vanilla
// layer's k and v), the attention's own in/out projections (folded into W_in), dropout,
// and the learnable temperature of the neuron-level models.
//
// CMM (Regan et al. 2026, arXiv 2610.07907; SakanaAI/continuous-memory-machines,
// models/cells/cmm.py ContinuousMemoryMachine.forward). On the algorithmic tasks one
// sequence element arrives per tick:
//   1. o = W_emb x                                         (the element, linearly embedded)
//   2. a = LN(W2 tanh(W1 [o; z] + b1) + b2)                (eq. 1; MLP synapse)
//   3. A ← [A without its oldest column, a]                (short-term memory, M_S columns)
//   4. X = [s; B; A] → one pre-norm Transformer block      (eqs. 4, 7-12; no mask; sink value zeroed;
//                                                          positions on queries and keys only)
//   5. B ← LN(B̃) is kept; Ã goes to the neurons, then is discarded (eqs. 5, 13)
//   6. z = LN(GLU(W_i Ã_i)) per neuron, along time         (eq. 14)
//   7. S = RMSNorm(α/β) over random neuron pairs, decay e^(−r) (no square root, unlike CTM)
//   8. y = W_out S + b
// Left out: dropout, multiple heads (4 in the paper; one here) and the gated residual
// (γ = 1, as on the algorithmic tasks).

import { rng, gauss, matvec, dot, softmax, add, zeros, sigmoid, silu, sub } from './math.js';

const mat = (r, rows, cols, s) => Array.from({ length: rows }, () => Array.from({ length: cols }, () => gauss(r) * s));
const vec = (r, n, s) => Array.from({ length: n }, () => gauss(r) * s);
const unif = (r, n, a, b) => Array.from({ length: n }, () => a + (b - a) * r());

// LayerNorm without affine parameters; RMSNorm without gain.
export function layerNorm(x) {
  const m = x.reduce((a, b) => a + b, 0) / x.length;
  const v = x.reduce((a, b) => a + (b - m) ** 2, 0) / x.length;
  return x.map((u) => (u - m) / Math.sqrt(v + 1e-5));
}
export function rmsNorm(x) {
  const r = Math.sqrt(x.reduce((a, b) => a + b * b, 0) / x.length + 1e-8);
  return x.map((u) => u / r);
}
// GLU(x) = first half ⊙ σ(second half)
export const glu = (x) => {
  const h = x.length / 2;
  return x.slice(0, h).map((u, i) => u * sigmoid(x[h + i]));
};

// Upper triangle (with diagonal) of a block of neurons: the dense pairing.
function densePairs(from, J) {
  const out = [];
  for (let i = 0; i < J; i++) for (let j = i; j < J; j++) out.push([from + i, from + j]);
  return out;
}

// One synchronisation update: α ← e^(−r) α + z_i z_j, β ← e^(−r) β + 1.
function syncStep(pairs, keep, alpha, beta, z) {
  const a = pairs.map(([i, j], p) => (alpha ? keep[p] * alpha[p] : 0) + z[i] * z[j]);
  const b = pairs.map((_, p) => (beta ? keep[p] * beta[p] : 0) + 1);
  return { alpha: a, beta: b };
}

export const CTM_SIZE = { D: 6, M: 4, J: 3, H: 2, ticks: 6 };
export const CMM_SIZE = { D: 6, MS: 3, ML: 3, pairs: 6 };

export function ctmWeights(base) {
  const { D, M, J, H } = CTM_SIZE;
  const r = rng(53);
  const s = 1 / Math.sqrt(D);
  return {
    Wk: base.Wk,
    Wv: base.Wv,
    Win: mat(r, D, J * (J + 1) / 2, 1.6 * s),
    Wsyn: mat(r, 2 * D, 2 * D, 1.4 / Math.sqrt(2 * D)),
    bsyn: vec(r, 2 * D, 0.1),
    nlm: Array.from({ length: D }, () => ({
      W1: mat(r, 2 * H, M, 1.2 / Math.sqrt(M)),
      b1: vec(r, 2 * H, 0.1),
      W2: mat(r, 2, H, 1.4 / Math.sqrt(H)),
      b2: vec(r, 2, 0.1),
    })),
    // trained decay rates differ per pair; the code clamps r to [0, 15] and starts at 0
    rAct: unif(r, J * (J + 1) / 2, 0, 0.9),
    rOut: unif(r, J * (J + 1) / 2, 0, 0.9),
    Wout: mat(r, D, J * (J + 1) / 2, 1.6 * s),
    z0: unif(r, D, -Math.sqrt(1 / D), Math.sqrt(1 / D)),
    A0: Array.from({ length: D }, () => unif(r, M, -Math.sqrt(1 / (D + M)), Math.sqrt(1 / (D + M)))),
  };
}

// xs: the input token vectors (fixed). Returns the input's keys/values once, then one step per tick.
export function computeCTM(words, xs, W) {
  const { D, M, J, ticks } = CTM_SIZE;
  const act = densePairs(D - J, J);
  const out = densePairs(0, J);
  const keepAct = W.rAct.map((r) => Math.exp(-r));
  const keepOut = W.rOut.map((r) => Math.exp(-r));
  const K = xs.map((x) => matvec(W.Wk, x));
  const V = xs.map((x) => matvec(W.Wv, x));
  let A = W.A0.map((row) => [...row]); // D × M, newest column last
  let z = [...W.z0];
  let sa = null; // the action recursion starts on the first tick
  let so = syncStep(out, keepOut, null, null, z); // the output recursion is seeded with z⁰
  const steps = [];
  for (let t = 0; t < ticks; t++) {
    const A0 = A;
    const zPrev = z;
    sa = syncStep(act, keepAct, sa?.alpha, sa?.beta, z);
    const Sact = sa.alpha.map((a, p) => a / Math.sqrt(sa.beta[p]));
    const q = matvec(W.Win, Sact);
    const scores = K.map((k) => dot(q, k) / Math.sqrt(D));
    const w = softmax(scores);
    const o = V.reduce((acc, v, i) => add(acc, v.map((u) => u * w[i])), zeros(D));
    const pre = add(matvec(W.Wsyn, [...o, ...z]), W.bsyn);
    const a = layerNorm(glu(pre));
    const dropped = A.map((row) => row[0]);
    A = A.map((row, d) => [...row.slice(1), a[d]]);
    const hidden = [];
    z = A.map((row, d) => {
      const n = W.nlm[d];
      const h = glu(add(matvec(n.W1, row), n.b1));
      hidden.push(h);
      return glu(add(matvec(n.W2, h), n.b2))[0];
    });
    const soPrev = so;
    so = syncStep(out, keepOut, so.alpha, so.beta, z);
    const Sout = so.alpha.map((a2, p) => a2 / Math.sqrt(so.beta[p]));
    const y = matvec(W.Wout, Sout);
    const pr = softmax(y);
    const certainty = 1 + pr.reduce((acc, p) => acc + (p > 0 ? p * Math.log(p) : 0), 0) / Math.log(pr.length);
    steps.push({
      word: `tick ${t + 1}`, tick: t, words, xs, K, V, actPairs: act, outPairs: out, keepAct, keepOut,
      A0, A, a, dropped, zPrev, z, hidden, Sact, alphaAct: sa.alpha, betaAct: sa.beta, q, scores, w, o,
      SoutPrev: soPrev.alpha.map((a2, p) => a2 / Math.sqrt(soPrev.beta[p])), Sout, alphaOut: so.alpha, betaOut: so.beta, y, certainty,
    });
  }
  return steps;
}

export function cmmWeights() {
  const { D, MS, ML, pairs } = CMM_SIZE;
  const r = rng(59);
  const s = 1 / Math.sqrt(D);
  const P = 1 + ML + MS;
  const pairList = Array.from({ length: pairs }, () => [Math.floor(r() * D), Math.floor(r() * D)]);
  return {
    Wemb: mat(r, D, D, 1.4 * s),
    W1: mat(r, D, 2 * D, 1.4 / Math.sqrt(2 * D)),
    b1: vec(r, D, 0.1),
    W2: mat(r, D, D, 1.4 * s),
    b2: vec(r, D, 0.1),
    // learned positions on queries and keys (larger than the paper's N(0, 0.02²) init, to be visible untrained)
    P: mat(r, P, D, 0.4),
    WQ: mat(r, D, D, 1.4 * s),
    WK: mat(r, D, D, 1.4 * s),
    WV: mat(r, D, D, 1.2 * s),
    WO: mat(r, D, D, 1.0 * s),
    Wf1: mat(r, D, D, 1.2 * s),
    Wf2: mat(r, D, D, 1.0 * s),
    B0: Array.from({ length: ML }, () => vec(r, D, 0.01)), // learned, N(0, 0.01²) at init
    // neuron-level models: neuron i reads its own row of Ã (M_S numbers) and makes 2 numbers
    Wn: Array.from({ length: D }, () => mat(r, 2, MS, 1.3 / Math.sqrt(MS))),
    bn: Array.from({ length: D }, () => vec(r, 2, 0.1)),
    pairs: pairList,
    r: unif(r, pairs, 0, 1), // learned, bounded to [0, 15], initialised U(0, 1)
    Wout: mat(r, D, pairs, 1.4 / Math.sqrt(pairs)),
    bout: vec(r, D, 0.05),
  };
}

// One pre-norm Transformer block over tokens X (rows), sink first.
function memoryBlock(X, W) {
  const D = X[0].length;
  const Xn = X.map(layerNorm);
  const Q = Xn.map((x, i) => matvec(W.WQ, add(x, W.P[i])));
  const K = Xn.map((x, i) => matvec(W.WK, add(x, W.P[i])));
  const V = Xn.map((x, i) => (i === 0 ? zeros(D) : matvec(W.WV, x))); // the sink's value is zeroed
  const attn = Q.map((q) => softmax(K.map((k) => dot(q, k) / Math.sqrt(D))));
  const X1 = X.map((x, i) => add(x, matvec(W.WO, V.reduce((acc, v, j) => add(acc, v.map((u) => u * attn[i][j])), zeros(D)))));
  const X2 = X1.map((x) => add(x, matvec(W.Wf2, matvec(W.Wf1, layerNorm(x)).map(silu))));
  return { attn, X1, X2 };
}

export function computeCMM(words, xs, W) {
  const { D, MS, ML } = CMM_SIZE;
  const keep = W.r.map((r) => Math.exp(-r));
  let A = Array.from({ length: MS }, () => zeros(D)); // columns, oldest first; fixed zero buffer at start
  let B = W.B0.map((b) => [...b]);
  let z = zeros(D);
  let alpha = zeros(W.pairs.length);
  let beta = zeros(W.pairs.length);
  const sink = zeros(D);
  return words.map((word, t) => {
    const x = xs[t];
    const o = matvec(W.Wemb, x);
    const a = layerNorm(add(matvec(W.W2, add(matvec(W.W1, [...o, ...z]), W.b1).map(Math.tanh)), W.b2));
    const A0 = A;
    const dropped = A[0];
    A = [...A.slice(1), a];
    const B0 = B;
    const X = [sink, ...B0, ...A];
    const { attn, X2 } = memoryBlock(X, W);
    B = X2.slice(1, 1 + ML).map(layerNorm);
    const At = X2.slice(1 + ML);
    const zPrev = z;
    const gates = Array.from({ length: D }, (_, i) => {
      const row = At.map((col) => col[i]); // neuron i along time
      return add(matvec(W.Wn[i], row), W.bn[i]);
    });
    z = layerNorm(gates.map((u) => u[0] * sigmoid(u[1])));
    alpha = W.pairs.map(([i, j], p) => keep[p] * alpha[p] + z[i] * z[j]);
    beta = beta.map((b, p) => keep[p] * b + 1);
    const S = rmsNorm(alpha.map((al, p) => al / beta[p] + 1e-8));
    const y = add(matvec(W.Wout, S), W.bout);
    return { word, x, o, a, A0, A, dropped, B0, B, X, attn, Xout: X2, At, zPrev, z, alpha, beta, keep, pairs: W.pairs, S, y };
  });
}

export { sub };

// Plastic CTM (Regan, Arulkumaran, Risi & Jones, "Differentiable Plastic Recurrent Neural
// Networks: A Systematic Evaluation", TMLR; SakanaAI/plastic-rnns, models/cells/ctm.py with
// plastic=True). One sequence element per tick, as in RecurrentModel.forward. One tick:
//   1. P = last tick's synchronization S, viewed as a d × d matrix (every ordered pair, i = j included)
//   2. α = β ‖W‖_F / (‖P‖_F + 1e-6);  G = (W + α P) / ‖W + α P‖_F    (PlasticLinear; β = 0.3, W orthogonal)
//   3. u = W_down [x; z] + b;  a = LN(Gᵀ u)                          (no embedding; the element goes in raw)
//   4. A ← [A without its oldest column, a]                          (FIFO of the last M pre-activations)
//   5. z_d = GLU(W_d A_d)  per neuron, no bias                       (one SuperLinear layer, then GLU)
//   6. α ← e^(−r) α + z_i z_j,  β ← e^(−r) β + 1,  S = RMSNorm(α / √β)  over all d² pairs
//   7. y = W_out S[row 1] + b                                        (the cell returns the first d entries)
// The blog writes a = G W_down [z; o]; the code is the transpose, with the input first, a bias
// and a LayerNorm, as above. The learned start state (window, z) is zero at initialization,
// so the first tick's P is zero and the synapse uses W alone. Left out: dropout.
export const PCTM_SIZE = { D: 6, M: 4 };

export function pctmWeights() {
  const { D, M } = PCTM_SIZE;
  const r = rng(73);
  // orthogonal W (Gram-Schmidt of a random matrix), as nn.init.orthogonal_
  const Wfix = [];
  for (let i = 0; i < D; i++) {
    let v = vec(r, D, 1);
    for (const u of Wfix) v = sub(v, u.map((x) => x * dot(u, v)));
    const n = Math.sqrt(dot(v, v));
    Wfix.push(v.map((x) => x / n));
  }
  return {
    Wdown: mat(r, D, 2 * D, 1.4 / Math.sqrt(2 * D)),
    bdown: vec(r, D, 0.1),
    Wfix,
    betaP: 0.3,
    nlm: Array.from({ length: D }, () => mat(r, 2, M, 1 / Math.sqrt(M + 2))),
    r: unif(r, D * D, 0, 1),
    Wout: mat(r, D, D, 1.4 / Math.sqrt(D)),
    bout: vec(r, D, 0.05),
  };
}

const fro = (A) => Math.sqrt(A.flat().reduce((a, b) => a + b * b, 0));

export function computePCTM(words, xs, W) {
  const { D, M } = PCTM_SIZE;
  const keep = W.r.map((r) => Math.exp(-r));
  let A = Array.from({ length: D }, () => zeros(M)); // rows: neurons
  let z = zeros(D);
  let alpha = zeros(D * D);
  let beta = zeros(D * D);
  let S = Array.from({ length: D * D }, (_, p) => z[Math.floor(p / D)] * z[p % D]); // initial_synch, no norm
  return words.map((word, t) => {
    const x = xs[t];
    const o = x;
    const P = Array.from({ length: D }, (_, i) => S.slice(i * D, (i + 1) * D));
    const alphaP = (fro(W.Wfix) * W.betaP) / (fro(P) + 1e-6);
    const Wt = W.Wfix.map((row, i) => row.map((v, j) => v + alphaP * P[i][j]));
    const nW = fro(Wt) + 1e-6;
    const G = Wt.map((row) => row.map((v) => v / nW));
    const u = add(matvec(W.Wdown, [...o, ...z]), W.bdown);
    const pre = G[0].map((_, j) => G.reduce((acc, row, i) => acc + u[i] * row[j], 0)); // Gᵀ u
    const a = layerNorm(pre);
    const A0 = A;
    const dropped = A0.map((row) => row[0]);
    A = A0.map((row, d) => [...row.slice(1), a[d]]);
    const zPrev = z;
    z = A.map((row, d) => glu(matvec(W.nlm[d], row))[0]);
    alpha = alpha.map((v, p) => keep[p] * v + z[Math.floor(p / D)] * z[p % D]);
    beta = beta.map((v, p) => keep[p] * v + 1);
    const SPrev = S;
    S = rmsNorm(alpha.map((v, p) => v / (Math.sqrt(beta[p]) + 1e-8)));
    const Smat = Array.from({ length: D }, (_, i) => S.slice(i * D, (i + 1) * D));
    const Srow = S.slice(0, D);
    const y = add(matvec(W.Wout, Srow), W.bout);
    return { word, x, o, P, alphaP, G, Wfix: W.Wfix, u, pre, a, A0, A, dropped, zPrev, z, alpha, beta, keep, SPrev, S, Smat, Srow, y };
  });
}
