// Two different attention layers, interleaved in DeepSeek-V4. See §2.3,
// https://arxiv.org/html/2606.19348v1#S2.SS3 and the reference implementation
// https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py
// (Compressor, Indexer, Attention and get_compress_topk_idxs).
import { add, dot, gauss, matvec, rng, scale, softmax, zeros } from './math.js';

const common = {
  family: 'compressed', group: 'sparse', H: 1, G: 1, dh: 6, window: 2, rank: 3,
  papers: [{ label: 'DeepSeek-V4, 2026', url: 'https://arxiv.org/abs/2606.19348' }],
};

export const compressedVariants = [
  {
    ...common, id: 'csa', kind: 'csa', name: 'Compressed sparse attention', abbr: 'CSA',
    sub: 'rank overlapping summaries and read the best alongside recent tokens',
    stride: 2, indexDim: 2, indexHeads: 2, topK: 1,
  },
  {
    ...common, id: 'hca', kind: 'hca', name: 'Heavily compressed attention', abbr: 'HCA',
    sub: 'compress larger groups and read every summary alongside recent tokens',
    stride: 3, indexDim: 0,
  },
];

// Count the attention cache including the indexer's keys. The separate bounded
// compressor workspace holds input vectors for re-projection, reported on hover.
export function compressedMemory(spec, n) {
  return Math.min(n, spec.window) * spec.dh + Math.floor(n / spec.stride) * (spec.dh + spec.indexDim);
}

export function compressedWeights(spec, base) {
  const { dh, rank, stride, indexDim, indexHeads } = spec;
  const r = rng(98);
  const matrix = (rows, cols = dh, sigma = 1 / Math.sqrt(cols)) =>
    Array.from({ length: rows }, () => Array.from({ length: cols }, () => sigma * gauss(r)));
  const branch = (dim, C = matrix(dim)) => ({ C, Z: matrix(dim), bias: matrix(stride, dim, 0.35) });
  const W = {
    down: base.Wq.slice(0, rank), up: matrix(dh, rank), local: base.Wk,
    sink: gauss(r) * 0.5, current: branch(dh, base.Wv),
  };
  if (indexDim) {
    W.previous = branch(dh);
    W.index = {
      current: branch(indexDim), previous: branch(indexDim),
      queries: Array.from({ length: indexHeads }, () => matrix(indexDim, rank)),
      headWeights: matrix(indexHeads),
    };
  }
  return W;
}

const rms = (v) => scale(v, 1 / Math.sqrt(dot(v, v) / v.length + 1e-6));

// Eqs. 9–12 and 20–23. Different projections for the previous and current
// group. A missing previous group is equivalent to padding its logits with −∞.
// Normalize over tokens separately for EACH coordinate, then RMS-normalize.
function pool(inputs, W, stride) {
  const parts = inputs.map(({ x, t, previous }) => {
    const { C, Z, bias } = previous ? W.previous : W.current;
    return { t, previous, c: matvec(C, x), z: add(matvec(Z, x), bias[t % stride]) };
  });
  const shares = parts[0].c.map((_, j) => softmax(parts.map(({ z }) => z[j])));
  const sum = shares.map((a, j) => dot(a, parts.map(({ c }) => c[j])));
  return { parts, shares, sum, kv: rms(sum) };
}

// Eqs. 13–17. A separate compressor makes the small index keys. Signed,
// input-dependent head coefficients include the reference code's constant scale.
function rank(blocks, x, latent, W, spec) {
  const heads = W.queries.map((M) => matvec(M, latent));
  const factors = scale(matvec(W.headWeights, x), 1 / Math.sqrt(spec.indexHeads * spec.indexDim));
  const terms = blocks.map(({ index }) =>
    heads.map((q, h) => factors[h] * Math.max(0, dot(q, index.kv)))
  );
  const scores = terms.map((row) => row.reduce((a, b) => a + b, 0));
  const selected = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, spec.topK);
  return { scores, selected, heads, factors, terms };
}

// One small untrained head. Toy strides 2 / 3 (V4: 4 / 128), window 2
// (V4: 128), top 1, unit RMS gains. Omit partial rotary embeddings and their
// inverse, precision-specific rotations/quantization and grouped output projection.
// Only completed blocks enter attention. With ZERO-based t the official inference
// masks allow floor((t + 1) / stride) blocks, including a block just completed.
// We retain the input tail and re-project it, instead of buffering every gate.
// Detailed snapshots of each write are solely for playback and scrubbing.
export function computeCompressed(words, xs, W, spec) {
  const blocks = [], recent = [];
  let overlap = [], tail = [];
  return words.map((word, t) => {
    const x = xs[t];
    const latent = rms(matvec(W.down, x));
    const q = rms(matvec(W.up, latent));
    const kv = rms(matvec(W.local, x));
    recent.push({ t, kv });
    if (recent.length > spec.window) recent.shift();

    tail.push({ x, t, previous: false });
    const inputs = [...overlap, ...tail];
    const ready = tail.length === spec.stride;
    const c = matvec(W.current.C, x);
    let write = null;
    if (ready) {
      write = {
        ...pool(inputs, W, spec.stride),
        index: W.index ? pool(inputs, W.index, spec.stride) : null,
        start: inputs[0].t, end: t, id: blocks.length,
      };
      blocks.push(write);
      overlap = W.index ? tail.map((item) => ({ ...item, previous: true })) : [];
      tail = [];
    }

    const index = W.index ? rank(blocks, x, latent, W.index, spec) : null;
    const selected = index ? index.selected : blocks.map(({ id }) => id);
    // Eqs. 18–19, 24–27. Every attended vector is both key and value.
    // One softmax spans summaries, the uncompressed window and the sink.
    // A token may appear in BOTH branches. The sink contributes no value.
    const read = [...selected.map((id) => blocks[id]), ...recent];
    const scores = read.map((e) => dot(q, e.kv) / Math.sqrt(spec.dh));
    const weights = softmax([...scores, W.sink]);
    const sink = { score: W.sink, weight: weights.pop() };
    const o = read.reduce((acc, e, i) => add(acc, scale(e.kv, weights[i])), zeros(spec.dh));
    return {
      word, x, q, kv, c, latent, recent: [...recent], blocks: [...blocks], write, index,
      pending: tail.map((item) => item.t), workspace: (overlap.length + tail.length) * spec.dh,
      read, scores: [scores], w: [weights], sink, o,
    };
  });
}
