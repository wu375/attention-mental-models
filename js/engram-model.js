// Engram, Cheng et al. (2026), https://arxiv.org/abs/2601.07372, §§2.2–2.3.
// A single conditional-memory branch, *before* ordinary attention and MoE.
// The static tables are model parameters. The two previous token IDs are the
// only history the lookup itself needs to carry into a new decoding step.

import { rng, gauss, hash, dot, add, scale, matvec, sigmoid, zeros } from './math.js';

export const engramVariant = {
  id: 'engram', group: 'lookup', family: 'engram', kind: 'engram',
  name: 'DeepSeek Engram', abbr: '',
  sub: 'short phrases select table rows, context decides how much to use',
  papers: [{ label: 'Cheng et al., 2026', url: 'https://arxiv.org/abs/2601.07372' }],
  H: 1, G: 1, dh: 6,
  // Two hash heads per order, with a different prime size for each table.
  tableSizes: [3, 5, 7, 11], rowWidth: 2, maxOrder: 3,
};

export const engramMemory = (spec, n) => Math.min(n, spec.maxOrder - 1);

export function engramWeights(spec, base) {
  const r = rng(83);
  const tables = spec.tableSizes.map(size => Array.from({ length: size },
    () => Array.from({ length: spec.rowWidth }, () => gauss(r))));
  // Eight retrieved components feed the demo's six-dimensional key and value.
  const width = spec.tableSizes.length * spec.rowWidth;
  const widen = W => W.map(row => row.concat(
    Array.from({ length: width - row.length }, () => gauss(r) * 1.5 / Math.sqrt(spec.dh))));
  return { Wq: base.Wq, Wk: widen(base.Wk), Wv: widen(base.Wv), tables };
}

// Proxy for the preceding Transformer layers, outside Engram's memory budget.
// A projected prefix mean makes h context-dependent even for a repeated phrase.
function hiddenStates(xs, W) {
  let sum = zeros(W.Wq.length);
  return xs.map((x, t) => {
    sum = add(sum, x);
    return add(x, matvec(W.Wq, scale(sum, 1 / (t + 1))));
  });
}

const rms = a => scale(a, 1 / Math.sqrt(dot(a, a) / a.length + 1e-6));

// Approximate tokenizer compression with normalized whole words and tiny,
// stable IDs (1…997), reserving zero for left padding. Like any small hash,
// this toy vocabulary can itself have collisions.
export function normalizedWord(word) {
  return word.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase() || word;
}

function token(word) {
  const name = normalizedWord(word);
  return { name, id: 1 + hash(name) % 997 };
}

// Eqs. (1–2): hash each suffix, read one row per head, concatenate the rows.
// The odd position multipliers, XOR, left padding and reduction by distinct
// primes follow github.com/deepseek-ai/Engram/blob/main/engram_demo_v1.py,
// NgramHashMapping, here with small constants so the arithmetic fits on screen.
// Eqs. (3–4): k = Wk e, v = Wv e, α = σ(rms(h)ᵀ rms(k) / √d).
// Use the paper's gate, without the demo code's extra signed square root.
// Return h + αv, omitting the short causal convolution (5), multi-branch
// connections (6) and downstream layers. All demo weights are untrained.
export function computeEngram(words, xs, W, spec) {
  const hidden = hiddenStates(xs, W);
  const pad = { name: 'pad', id: 0 };
  let history = [pad, pad];
  return words.map((word, t) => {
    const window = [...history, token(word)];
    const pair = window[2].id * 19 ^ window[1].id * 31;
    const triple = pair ^ window[0].id * 43;
    const addresses = spec.tableSizes.map((size, j) => (j < 2 ? pair : triple) % size);
    const rows = addresses.map((i, j) => W.tables[j][i]);
    const e = rows.flat();
    const h = hidden[t];
    const k = matvec(W.Wk, e);
    const v = matvec(W.Wv, e);
    const hn = rms(h), kn = rms(k);
    const score = dot(hn, kn) / Math.sqrt(spec.dh);
    const gate = sigmoid(score);
    const gated = scale(v, gate);
    const o = add(h, gated);
    history = window.slice(1);
    return { word, x: xs[t], window, history, pair, triple, addresses,
      tables: W.tables, rows, e, h, k, v, hn, kn, score, gate, gated, o };
  });
}
