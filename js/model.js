// The numbers behind the picture: causal softmax self-attention, in several variants
// that differ only in what is cached per token and how query heads find their keys.
//
//   x_t           token embedding (seeded per word, so a repeated word repeats its vector)
//   q             W_q x_t, cut into H heads of dh numbers
//   k, v          W_k x_t, W_v x_t, cut into G key/value heads (G = H, G < H, G = 1)
//   latent (MLA)  c = W_c x_t is cached instead; k = W_uk c and v = W_uv c are rebuilt to read
//   s_h,i         q_h · k_g(h),i / √dh      for every i ≤ t, where g(h) is head h's key/value head
//   w_h           softmax(s_h)
//   o_t           concat over heads of Σ_i w_h,i v_g(h),i
//
// Weights are random (untrained): which token attends where is arbitrary,
// but every step of the mechanism is computed exactly.

import {
  rng, gauss, hash, matvec, dot, softmax, scale, add, zeros, sub, mul, sigmoid, softplus, silu, dsilu, elu1,
  l2norm, zerosMat, outer, matAdd, matScale, matTvec,
} from './math.js';
import { CTM_SIZE, CMM_SIZE, PCTM_SIZE, ctmWeights, cmmWeights, pctmWeights, computeCTM, computeCMM, computePCTM, layerNorm } from './neuron-model.js';
import { NTM_SIZE, ntmWeights, computeNTM } from './ntm-model.js';
import { dsaVariant, dsaWeights, computeDsa, dsaMemory } from './dsa-model.js';
import { loopVariant, loopWeights, computeLoop, loopMemory } from './loop-model.js';
import { compressedVariants, compressedWeights, computeCompressed, compressedMemory } from './compressed-model.js';
import { engramVariant, engramWeights, computeEngram, engramMemory } from './engram-model.js';

// These families reuse the original projection seeds. Their own modules define
// the extra weights, causal step calculation and persistent history per token.
// See the model modules for the reference implementations and simplifications.
// DSA uses DeepSeek-V3.2 (1–2), CSA/HCA use DeepSeek-V4 (9–27), Engram uses
// Cheng et al. (1–4), and Loop uses the attention in Universal Transformers (5).
const families = {
  dsa: { weights: dsaWeights, compute: computeDsa, memory: dsaMemory },
  compressed: { weights: compressedWeights, compute: computeCompressed, memory: compressedMemory },
  loop: { weights: loopWeights, compute: computeLoop, memory: loopMemory },
  engram: { weights: engramWeights, compute: computeEngram, memory: engramMemory },
};

// Each method: its canonical name, the paper(s) that introduced it, and its shape.
//   H query heads of dh numbers, G key/value heads, and (MLA) a cached latent of `latent` numbers.
const VASWANI = { label: 'Vaswani et al., 2017', url: 'https://arxiv.org/abs/1706.03762' };

export const GROUPS = [
  { id: 'softmax', label: 'softmax attention' },
  { id: 'sparse', label: 'sparse and compressed attention' },
  { id: 'depth', label: 'recurrent depth' },
  { id: 'lookup', label: 'conditional memory' },
  { id: 'recurrent', label: 'fixed-size memory' },
  { id: 'neurons', label: 'neuron synchronization' },
  { id: 'classic', label: 'earlier recurrent memory' },
];

export const VARIANTS = [
  {
    id: 'single',
    group: 'softmax',
    name: 'Vanilla attention',
    abbr: '',
    nav: 'single head',
    sub: 'how each token reads everything before it',
    papers: [VASWANI],
    H: 1,
    G: 1,
    dh: 6,
  },
  {
    id: 'mha',
    group: 'softmax',
    name: 'Multi-head attention',
    abbr: 'MHA',
    sub: 'several heads read the same sequence in parallel',
    papers: [VASWANI],
    H: 4,
    G: 4,
    dh: 2,
  },
  {
    id: 'mqa',
    group: 'softmax',
    name: 'Multi-query attention',
    abbr: 'MQA',
    sub: 'all query heads share one key and value head',
    papers: [{ label: 'Shazeer, 2019', url: 'https://arxiv.org/abs/1911.02150' }],
    H: 4,
    G: 1,
    dh: 2,
  },
  {
    id: 'gqa',
    group: 'softmax',
    name: 'Grouped-query attention',
    abbr: 'GQA',
    sub: 'query heads share keys and values in groups',
    papers: [{ label: 'Ainslie et al., 2023', url: 'https://arxiv.org/abs/2305.13245' }],
    H: 4,
    G: 2,
    dh: 2,
  },
  {
    id: 'mla',
    group: 'softmax',
    name: 'Multi-head latent attention',
    abbr: 'MLA',
    sub: 'cache a small latent, rebuild keys and values to read',
    papers: [
      { label: 'DeepSeek-V2, 2024', url: 'https://arxiv.org/abs/2405.04434' },
      { label: 'DeepSeek-V3, 2024', url: 'https://arxiv.org/abs/2412.19437' },
    ],
    H: 4,
    G: 4,
    dh: 2,
    latent: 4,
  },

  dsaVariant,
  ...compressedVariants,
  loopVariant,
  engramVariant,

  // Fixed-size memory: one state, updated in place as tokens arrive, read by the query.
  // All of them use the vanilla single-head projections (d = 6), so only the memory differs.
  {
    id: 'linear',
    group: 'recurrent',
    family: 'state',
    kind: 'linear',
    name: 'Linear attention',
    abbr: '',
    sub: 'add to fixed-size memory instead of appending to a growing cache',
    papers: [{ label: 'Katharopoulos et al., 2020', url: 'https://arxiv.org/abs/2006.16236' }],
    H: 1,
    G: 1,
    dh: 6,
  },
  {
    id: 'mamba2',
    group: 'recurrent',
    family: 'state',
    kind: 'mamba2',
    name: 'Mamba-2',
    abbr: '',
    sub: 'retain part of a fixed-size memory, then add new context',
    papers: [{ label: 'Dao & Gu, 2024', url: 'https://arxiv.org/abs/2405.21060' }],
    H: 1,
    G: 1,
    dh: 6,
  },
  {
    id: 'gdn',
    group: 'recurrent',
    family: 'state',
    kind: 'gdn',
    name: 'Gated DeltaNet',
    abbr: '',
    sub: 'retain context, predict the value, then write only the correction',
    papers: [
      { label: 'Yang, Kautz & Hatamizadeh, 2024', url: 'https://arxiv.org/abs/2412.06464' },
      { label: 'DeltaNet: Yang et al., 2024', url: 'https://arxiv.org/abs/2406.06484' },
    ],
    H: 1,
    G: 1,
    dh: 6,
  },
  {
    id: 'titans',
    group: 'recurrent',
    family: 'state',
    kind: 'titans',
    name: 'Titans',
    abbr: '',
    nav: 'neural memory',
    sub: 'encode context in neural-network weights, updated at test time',
    papers: [{ label: 'Behrouz, Zhong & Mirrokni, 2024', url: 'https://arxiv.org/abs/2501.00663' }],
    H: 1,
    G: 1,
    dh: 6,
    hidden: 4,
  },
  {
    id: 'trellis',
    group: 'recurrent',
    family: 'slots',
    kind: 'trellis',
    name: 'Trellis',
    abbr: '',
    nav: 'slot memory',
    sub: 'compress keys and values into a few slots, learned at test time',
    papers: [{ label: 'Karami, Behrouz, Kacham & Mirrokni, 2025', url: 'https://arxiv.org/abs/2512.23852' }],
    H: 1,
    G: 1,
    dh: 6,
    slots: 4,
  },

  // Neuron-level recurrence: no keys and values are stored; memory is the recent history
  // of every neuron (and, in CMM, a few long-term memory tokens).
  // Earlier recurrent memories that CMM and Plastic CTM compare against.
  {
    id: 'lstm',
    group: 'classic',
    family: 'cell',
    kind: 'lstm',
    name: 'Long short-term memory',
    abbr: 'LSTM',
    sub: 'a gated cell: forget part of each number, write new content, read through a gate',
    papers: [
      { label: 'Hochreiter & Schmidhuber, 1997', url: 'https://doi.org/10.1162/neco.1997.9.8.1735' },
      { label: 'forget gate: Gers et al., 2000', url: 'https://doi.org/10.1162/089976600300015015' },
    ],
    H: 1,
    G: 1,
    dh: 6,
  },
  {
    id: 'ntm',
    group: 'classic',
    family: 'tape',
    kind: 'ntm',
    name: 'Neural Turing Machine',
    abbr: 'NTM',
    sub: 'a memory of rows, read and written by soft heads that look up by content or step along',
    papers: [
      { label: 'Graves, Wayne & Danihelka, 2014', url: 'https://arxiv.org/abs/1410.5401' },
      { label: 'stable training: Collier & Beel, 2018', url: 'https://arxiv.org/abs/1807.08518' },
    ],
    H: 1,
    G: 1,
    dh: 6,
  },
  {
    id: 'ctm',
    group: 'neurons',
    family: 'neurons',
    kind: 'ctm',
    name: 'Continuous Thought Machine',
    abbr: 'CTM',
    sub: 'think in internal ticks; neuron synchronization is the representation',
    papers: [
      { label: 'Darlow et al., 2025', url: 'https://arxiv.org/abs/2505.05522' },
      { label: 'code', url: 'https://github.com/SakanaAI/continuous-thought-machines' },
    ],
    H: 1,
    G: 1,
    dh: 6,
  },
  {
    id: 'cmm',
    group: 'neurons',
    family: 'neurons',
    kind: 'cmm',
    name: 'Continuous Memory Machine',
    abbr: 'CMM',
    sub: 'a thought machine with long-term memory tokens, rewritten by a Transformer each tick',
    papers: [
      { label: 'Regan et al., 2026', url: 'https://arxiv.org/abs/2610.07907' },
      { label: 'code', url: 'https://github.com/SakanaAI/continuous-memory-machines' },
    ],
    H: 1,
    G: 1,
    dh: 6,
  },
  {
    id: 'pctm',
    group: 'neurons',
    family: 'neurons',
    kind: 'pctm',
    name: 'Plastic Continuous Thought Machine',
    abbr: 'Plastic CTM',
    sub: 'neuron synchronization becomes fast weights inside the synapse',
    papers: [
      { label: 'Regan, Arulkumaran, Risi & Jones, TMLR', url: 'https://openreview.net/forum?id=8z0trg6tku' },
      { label: 'code', url: 'https://github.com/SakanaAI/plastic-rnns' },
    ],
    H: 1,
    G: 1,
    dh: 6,
  },
];

export const fullName = (v) => (v.abbr ? `${v.name} (${v.abbr})` : v.name);

export const variant = (id) => VARIANTS.find((v) => v.id === id) ?? VARIANTS[0];

// Which key/value head query head h reads.
export const kvHead = (spec, h) => (spec.latent ? h : Math.floor((h * spec.G) / spec.H));

// For caches with a constant cost per position. For windowed or compressed
// caches use memoryAt instead, since the cost changes at group boundaries.
export function cachePerToken(spec) {
  if (spec.family === 'loop' || spec.family === 'dsa') return families[spec.family].memory(spec, 1);
  return spec.latent ?? (2 * spec.G * spec.dh);
}

export const isState = (spec) => spec.family === 'state';
// Fixed capacity, including the bounded prefix of IDs for Engram.
export const isFixed = (spec) => ['state', 'slots', 'cell', 'tape', 'neurons', 'engram'].includes(spec.family);

// Numbers in a fixed-size memory: the state matrix (linear attention also keeps the sum
// of keys), or for Titans the network's weights plus their momentum.
export function stateSize(spec) {
  const d = spec.H * spec.dh;
  if (spec.family === 'engram') return spec.maxOrder - 1;
  if (spec.kind === 'titans') return 2 * (2 * d * spec.hidden);
  // two slot memories, keys and values, each slots × d
  if (spec.kind === 'trellis') return 2 * spec.slots * d;
  // window of pre-activations, the post-activations, and α, β for every synchronized pair
  if (spec.kind === 'ctm') return CTM_SIZE.D * CTM_SIZE.M + CTM_SIZE.D + 2 * 2 * (CTM_SIZE.J * (CTM_SIZE.J + 1)) / 2;
  // window, z, and α, β for every one of the d² pairs (the synchronization that is also the plastic weights)
  if (spec.kind === 'pctm') return PCTM_SIZE.D * PCTM_SIZE.M + PCTM_SIZE.D + 2 * PCTM_SIZE.D * PCTM_SIZE.D;
  if (spec.kind === 'cmm') return CMM_SIZE.D * (CMM_SIZE.MS + CMM_SIZE.ML) + CMM_SIZE.D + 2 * CMM_SIZE.pairs;
  // the cell c and the hidden state h
  if (spec.kind === 'lstm') return 2 * d;
  // the memory rows, the last read vector, and each head's last weighting over the rows
  if (spec.kind === 'ntm') return NTM_SIZE.N * NTM_SIZE.W + NTM_SIZE.W + 2 * NTM_SIZE.N;
  return d * d + (spec.kind === 'linear' ? d : 0);
}

// Persistent numbers at integer token boundaries. Compressed caches can grow in steps.
export function memoryAt(spec, n) {
  const family = families[spec.family];
  if (family) return family.memory(spec, n);
  return isFixed(spec) ? stateSize(spec) : n * cachePerToken(spec);
}

export function tokenize(str, max = 10) {
  const words = str.trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return { error: 'type a few words' };
  if (words.length > max) return { error: `up to ${max} words` };
  return { words };
}

function embed(word, d) {
  const r = rng(hash(word));
  return Array.from({ length: d }, () => gauss(r) * 0.9);
}

const matrix = (r, rows, cols, s) =>
  Array.from({ length: rows }, () => Array.from({ length: cols }, () => gauss(r) * s));

export function makeWeights(spec) {
  const { H, G, dh, latent } = spec;
  const family = families[spec.family];
  if (family) return family.weights(spec, makeWeights({ H, G, dh, latent }));
  const d = H * dh;
  if (H === 1) {
    // the single-head explainer's original weights
    const r = rng(7);
    const s = 1.5 / Math.sqrt(d);
    const base = { Wq: matrix(r, d, d, s), Wk: matrix(r, d, d, s), Wv: matrix(r, d, d, s) };
    if (spec.kind === 'ctm') return ctmWeights(base);
    if (spec.kind === 'cmm') return cmmWeights();
    if (spec.kind === 'pctm') return pctmWeights();
    if (spec.kind === 'lstm') {
      // four gates, each from [x; h]; the forget bias starts at +1 (a common initialization)
      const r5 = rng(67);
      const gate = (b) => ({ W: matrix(r5, d, 2 * d, 1.3 / Math.sqrt(2 * d)), b: Array.from({ length: d }, () => b + 0.1 * gauss(r5)) });
      return { i: gate(0), f: gate(1), g: gate(0), o: gate(0) };
    }
    if (spec.kind === 'ntm') return ntmWeights(d);
    if (!isFixed(spec)) return base;
    // the recurrent methods' own parameters: data-dependent gates, and Titans' memory network
    const r3 = rng(41);
    const vec = (sc) => Array.from({ length: d }, () => gauss(r3) * sc);
    const gates = { wa: vec(0.6), wb: vec(0.6), we: vec(0.6), wt: vec(0.6) };
    if (spec.kind === 'trellis') {
      // the slot code α = W_α x (one number per slot) is the regression target of both memories
      const r4 = rng(61);
      return { ...base, ...gates, Wa: matrix(r4, spec.slots, d, 1.2 / Math.sqrt(d)) };
    }
    if (spec.kind !== 'titans') return { ...base, ...gates };
    const n = spec.hidden;
    return { ...base, ...gates, W1: matrix(r3, n, d, 0.7), W2: matrix(r3, d, n, 0.7) };
  }
  // Shared across the multi-head variants, so they can be compared head for head:
  // the same queries everywhere, and G key/value heads taken from the same full matrices.
  const r = rng(11);
  const s = 2.2 / Math.sqrt(d);
  const Wq = matrix(r, d, d, s);
  const Wk = matrix(r, d, d, s).slice(0, G * dh);
  const Wv = matrix(r, d, d, 1.5 / Math.sqrt(d)).slice(0, G * dh);
  if (!latent) return { Wq, Wk, Wv };
  const r2 = rng(23);
  return {
    Wq,
    Wc: matrix(r2, latent, d, 1.4 / Math.sqrt(d)),
    Wuk: matrix(r2, d, latent, 2.2 / Math.sqrt(latent)),
    Wuv: matrix(r2, d, latent, 1.5 / Math.sqrt(latent)),
  };
}

export function compute(words, spec, W) {
  const xs = () => words.map((w) => embed(w, spec.H * spec.dh));
  const family = families[spec.family];
  if (family) return family.compute(words, xs(), W, spec);
  if (spec.kind === 'ctm') return computeCTM(words, xs(), W);
  if (spec.kind === 'cmm') return computeCMM(words, xs(), W);
  if (spec.kind === 'pctm') return computePCTM(words, xs(), W);
  if (spec.kind === 'lstm') return computeLSTM(words, xs(), W);
  if (spec.kind === 'ntm') return computeNTM(words, xs(), W);
  if (isFixed(spec)) return computeState(words, spec, W);
  const { H, dh, latent } = spec;
  const d = H * dh;
  const slice = (a, j) => a.slice(j * dh, (j + 1) * dh);
  const K = [];
  const V = [];
  return words.map((word) => {
    const x = embed(word, d);
    const q = matvec(W.Wq, x);
    let k, v, c;
    if (latent) {
      c = matvec(W.Wc, x);
      k = matvec(W.Wuk, c);
      v = matvec(W.Wuv, c);
    } else {
      k = matvec(W.Wk, x);
      v = matvec(W.Wv, x);
    }
    K.push(k);
    V.push(v);
    const scores = [];
    const w = [];
    const o = [];
    for (let h = 0; h < H; h++) {
      const g = kvHead(spec, h);
      const qh = slice(q, h);
      const sc = K.map((ki) => dot(qh, slice(ki, g)) / Math.sqrt(dh));
      const wh = softmax(sc);
      const oh = V.reduce((acc, vi, i) => add(acc, scale(slice(vi, g), wh[i])), zeros(dh));
      scores.push(sc);
      w.push(wh);
      o.push(...oh);
    }
    return { word, x, q, k, v, c, scores, w, o };
  });
}

// The recurrent methods, one token at a time. The state S is d_v × d_k (rows: value
// numbers, columns: key numbers), so writing adds v kᵀ and reading is S q. Only the
// recurrence is shown: short convolutions, output gates, norms and Mamba-2's D·x skip
// are left out.
//
//   linear  (Katharopoulos et al. 2020, eqs. 18-20)
//           φ(x) = elu(x) + 1;  S ← S + v φ(k)ᵀ;  z ← z + φ(k);  o = S φ(q) / (zᵀ φ(q))
//   mamba2  (Dao & Gu 2024, eq. 2 with A = −a I; step as in the reference code)
//           x, B, C = SiLU(·);  Δ = softplus(w·x + b);  S ← exp(−Δ a) S + Δ v kᵀ;  o = S q      (C, B, x play q, k, v)
//   gdn     (Yang et al. 2024, arXiv v1 eq. 8)  q, k = L2(SiLU(·)), v = SiLU(·)
//           α = exp(−a softplus(w·x + b)), β = σ(w·x + b)
//           S ← α S;  v̂ = S k;  S ← S + β (v − v̂) kᵀ;  o = S q
//   titans  (Behrouz et al. 2024, eqs. 12-15)  memory M(k) = W₂ SiLU(W₁ k)
//           loss ‖M(k) − v‖²;  momentum m ← η m − θ ∇loss;  W ← (1 − α) W + m;  o = M(q)
// Reference implementations checked for the write rule:
// Mamba2.step: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py
//   dA = exp(dt*A); dBx = dt*B*x; state = state*dA + dBx.
// Gated delta: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py
//   decay first, subtract the retained state's prediction, scale by beta, add outer product.
// FLA stores the transpose of our S. Its optional read-query scaling is omitted here
// (equivalent to calling the reference with scale=1); it does not affect the write.
function computeState(words, spec, W) {
  const d = spec.H * spec.dh;
  const g = (w, b, x) => dot(w, x) + b; // a gate's pre-activation
  let S = zerosMat(d, d);
  let z = zeros(d);
  let W1 = W.W1;
  let W2 = W.W2;
  let m1 = W1 && zerosMat(W1.length, d);
  let m2 = W2 && zerosMat(d, W2[0].length);
  let MK = zerosMat(spec.slots ?? 1, d);
  let MV = zerosMat(spec.slots ?? 1, d);
  return words.map((word) => {
    const x = embed(word, d);
    let q = matvec(W.Wq, x);
    let k = matvec(W.Wk, x);
    let v = matvec(W.Wv, x);
    const S0 = S;
    switch (spec.kind) {
      case 'linear': {
        q = q.map(elu1);
        k = k.map(elu1);
        const z0 = z;
        const dS = outer(v, k);
        S = matAdd(S0, dS);
        z = add(z0, k);
        const den = dot(z, q);
        const o = scale(matvec(S, q), 1 / den);
        return { word, x, q, k, v, S0, Sd: S0, dS, S, z0, z, den, o };
      }
      case 'mamba2': {
        // x, B and C pass through a short convolution and SiLU (convolution not shown)
        q = q.map(silu);
        k = k.map(silu);
        v = v.map(silu);
        const dt = softplus(g(W.wa, -0.4, x));
        const a = Math.exp(-0.6 * dt);
        const Sd = matScale(S0, a);
        const dS = matScale(outer(v, k), dt);
        S = matAdd(Sd, dS);
        return { word, x, q, k, v, a, dt, S0, Sd, dS, S, o: matvec(S, q) };
      }
      case 'gdn': {
        q = l2norm(q.map(silu));
        k = l2norm(k.map(silu));
        v = v.map(silu);
        const a = Math.exp(-0.6 * softplus(g(W.wa, -0.4, x)));
        const beta = sigmoid(g(W.wb, 0.4, x));
        const Sd = matScale(S0, a);
        const pred = matvec(Sd, k);
        const err = sub(v, pred);
        const dS = matScale(outer(err, k), beta);
        S = matAdd(Sd, dS);
        const predAfter = matvec(S, k);
        const loss = dot(err, err);
        const afterError = sub(v, predAfter);
        const lossAfter = dot(afterError, afterError);
        return { word, x, q, k, v, a, beta, S0, Sd, pred, predAfter, err, loss, lossAfter, dS, S, o: matvec(S, q) };
      }
      case 'titans': {
        q = l2norm(q.map(silu));
        k = l2norm(k.map(silu));
        v = v.map(silu);
        const eta = sigmoid(g(W.we, 0.5, x)); // how much of the last surprise carries over
        const theta = 0.6 * sigmoid(g(W.wt, 0, x)); // step size on the new surprise
        const alpha = 0.1 * sigmoid(g(W.wa, 0, x)); // forgetting
        const W1a = W1;
        const W2a = W2;
        const u = matvec(W1a, k);
        const h = u.map(silu);
        const pred = matvec(W2a, h);
        const err = sub(v, pred);
        // gradient of ‖W₂ SiLU(W₁ k) − v‖²
        const e2 = scale(err, -2);
        const g2 = outer(e2, h);
        const g1 = outer(mul(matTvec(W2a, e2), u.map(dsilu)), k);
        const previousMomentum = [m1, m2];
        m1 = matAdd(matScale(m1, eta), matScale(g1, -theta));
        m2 = matAdd(matScale(m2, eta), matScale(g2, -theta));
        W1 = matAdd(matScale(W1a, 1 - alpha), m1);
        W2 = matAdd(matScale(W2a, 1 - alpha), m2);
        // Diagnostics for the explainer: measured on this same key/value pair.
        // These do not feed back into the recurrence.
        const grad = [g1, g2];
        const norm = (ms) => Math.sqrt(ms.flat(Infinity).reduce((a, x) => a + x * x, 0));
        const loss = dot(err, err);
        const hAfter = matvec(W1, k).map(silu);
        const predAfter = matvec(W2, hAfter);
        const afterError = sub(v, predAfter);
        const lossAfter = dot(afterError, afterError);
        const gradientStepNorm = theta * norm(grad);
        const updateNorm = norm([W1.map((r, i) => sub(r, W1a[i])), W2.map((r, i) => sub(r, W2a[i]))]);
        const updateParts = [
          grad.map(M => matScale(M, -theta)),
          previousMomentum.map(M => matScale(M, eta)),
          [W1a, W2a].map(M => matScale(M, -alpha)),
        ];
        let weightFocus = null;
        [W1a, W2a].forEach((M, layer) => M.forEach((row, i) => row.forEach((before, j) => {
          const parts = updateParts.map(part => part[layer][i][j]);
          const change = parts.reduce((a, x) => a + x, 0);
          if (!weightFocus || Math.abs(change) > Math.abs(weightFocus.change))
            weightFocus = { layer, row: i, col: j, before, parts, change, gradient: grad[layer][i][j] };
        })));
        const uq = matvec(W1, q);
        const hq = uq.map(silu);
        return {
          word, x, q, k, v, eta, theta, alpha, grad, loss, lossAfter, gradientStepNorm, updateNorm, predAfter, hAfter, updateParts, weightFocus,
          W0: [W1a, W2a], h, pred, err, W: [W1, W2], hq, o: matvec(W2, hq),
        };
      }
      case 'trellis': {
        // Trellis (Karami et al. 2025, eqs. 4-9 and 13-14), per head, one token at a time.
        // Two memories with m slots each: MK (m × d) compresses keys, MV (m × d) values.
        // Both regress onto the same slot code α = W_α x with one gradient step per token:
        //   u = φ'(M k) ⊙ (φ(M k) − α),  M ← β M − γ u kᵀ      (eq. 8; gradient at M_{t−1})
        // Read: ŷ = MK q (one score per slot), s = LN(SiLU(ŷ)), y = φ(MVᵀ s).
        // Not stated in the paper, chosen here: φ = SiLU (elementwise); q, k, v = L2(SiLU(·)), so one
        // gradient step cannot overshoot (γ φ′ ‖k‖² < 2, as Gated DeltaNet's unit keys ensure);
        // β = σ(·) and γ = σ(·) from the token. Short convolutions and the output gate are left out.
        q = l2norm(q.map(silu));
        k = l2norm(k.map(silu));
        v = l2norm(v.map(silu));
        const alphaCode = matvec(W.Wa, x);
        const beta = sigmoid(g(W.wb, 2.0, x));
        const gamma = sigmoid(g(W.we, 0, x));
        const MK0 = MK;
        const MV0 = MV;
        const pass = (M, inp) => {
          const pre = matvec(M, inp);
          const pred = pre.map(silu);
          const err = sub(pred, alphaCode);
          const u = mul(pre.map(dsilu), err);
          const retained = matScale(M, beta);
          const dM = matScale(outer(u, inp), -gamma);
          const next = matAdd(retained, dM);
          const after = matvec(next, inp).map(silu);
          const errAfter = sub(after, alphaCode);
          return { pre, pred, err, u, retained, dM, next, after, loss: dot(err, err), lossAfter: dot(errAfter, errAfter) };
        };
        const kp = pass(MK0, k);
        MK = kp.next;
        const vp = pass(MV0, v);
        MV = vp.next;
        const yhat = matvec(MK, q);
        const sw = layerNorm(yhat.map(silu));
        const o = matTvec(MV, sw).map(silu);
        return { word, x, q, k, v, alpha: alphaCode, beta, gamma, MK0, MV0, kp, vp, MK, MV, yhat, sw, o };
      }
    }
    return null;
  });
}

// LSTM with a forget gate (Hochreiter & Schmidhuber 1997; Gers, Schmidhuber & Cummins 2000),
// in the form PyTorch's nn.LSTM computes:
//   i = σ(W_i [x; h] + b_i)   f = σ(W_f [x; h] + b_f)   g = tanh(W_g [x; h] + b_g)   o = σ(W_o [x; h] + b_o)
//   c ← f ⊙ c + i ⊙ g        h ← o ⊙ tanh(c)
// The cell c is the memory; h is both the output and an input to the next step's gates.
function computeLSTM(words, xs, W) {
  const d = xs[0].length;
  let c = zeros(d);
  let h = zeros(d);
  return words.map((word, t) => {
    const x = xs[t];
    const xh = [...x, ...h];
    const pre = (G) => add(matvec(G.W, xh), G.b);
    const i = pre(W.i).map(sigmoid);
    const f = pre(W.f).map(sigmoid);
    const g = pre(W.g).map(Math.tanh);
    const o = pre(W.o).map(sigmoid);
    const c0 = c;
    const h0 = h;
    const cf = mul(f, c0);
    const ig = mul(i, g);
    c = add(cf, ig);
    const tc = c.map(Math.tanh);
    h = mul(o, tc);
    return { word, x, h0, c0, i, f, g, o, cf, ig, c, tc, h };
  });
}
