// DeepSeek-V3.2, §2.1, equations (1) and (2).
// https://arxiv.org/html/2512.02556v1#S2.SS1
// https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py
// Indexer.forward: a shared normalized index key, signed head coefficients,
// and scales 1/√heads and 1/√width. The query projections here are direct.
// This isolates selection on the same untrained latent path as the MLA scene.
// No RoPE/positional key, low-rank query bottleneck, FP8, or output projection.
import { rng, gauss, dot, matvec, scale, add, softmax, zeros } from './math.js';
import { layerNorm } from './neuron-model.js';

export const dsaVariant = {
  id: 'dsa', group: 'sparse', family: 'dsa', kind: 'dsa',
  name: 'DeepSeek sparse attention', abbr: 'DSA',
  sub: 'rank every token with a small index, then attend to the top two',
  papers: [{ label: 'DeepSeek-V3.2, 2025', url: 'https://arxiv.org/abs/2512.02556' }],
  H: 4, G: 4, dh: 2, latent: 4, indexDim: 3, indexHeads: 2, topK: 2,
};

export function dsaWeights(spec, base) {
  const r = rng(22), d = spec.H * spec.dh;
  const matrix = rows => Array.from({ length: rows }, () =>
    Array.from({ length: d }, () => gauss(r) / Math.sqrt(d)));
  return { ...base, Wiq: matrix(spec.indexDim * spec.indexHeads),
    Wik: matrix(spec.indexDim), Wiw: matrix(spec.indexHeads) };
}

export const dsaMemory = (spec, n) => n * (spec.latent + spec.indexDim);

// For a tie, take the earlier position first. Sort the chosen subset back into
// sequence order so positions stay aligned with the tokens throughout the read.
export function computeDsa(words, xs, W, spec) {
  const { H, dh, indexDim, indexHeads, topK } = spec;
  const head = (x, h, width) => x.slice(h * width, (h + 1) * width);
  const cache = [];
  return words.map((word, t) => {
    const x = xs[t], q = matvec(W.Wq, x), c = matvec(W.Wc, x);
    const iq = matvec(W.Wiq, x), ik = layerNorm(matvec(W.Wik, x));
    const coeff = scale(matvec(W.Wiw, x), 1 / Math.sqrt(indexDim * indexHeads));
    cache.push({ ik, c });

    // Eq. 1: the lightning indexer scores the entire causal prefix.
    const probes = cache.map(entry => {
      const products = coeff.map((_, j) => dot(head(iq, j, indexDim), entry.ik));
      const terms = products.map((v, j) => coeff[j] * Math.max(0, v));
      return { products, terms, score: terms.reduce((a, b) => a + b, 0) };
    });
    const ranked = probes.map((_, i) => i).sort((a, b) => probes[b].score - probes[a].score || a - b);
    const selected = ranked.slice(0, topK).sort((a, b) => a - b);
    // Eq. 2: rebuild and score only the selected entries for all MLA heads.
    const kv = selected.map(i => ({ k: matvec(W.Wuk, cache[i].c), v: matvec(W.Wuv, cache[i].c) }));
    const scores = [], w = [], o = [];
    for (let h = 0; h < H; h++) {
      const query = head(q, h, dh);
      const logits = kv.map(({ k }) => dot(query, head(k, h, dh)) / Math.sqrt(dh));
      const weights = softmax(logits);
      const sc = Array(t + 1).fill(null), full = zeros(t + 1);
      let out = zeros(dh);
      selected.forEach((i, j) => {
        sc[i] = logits[j];
        full[i] = weights[j];
        out = add(out, scale(head(kv[j].v, h, dh), weights[j]));
      });
      scores.push(sc);
      w.push(full);
      o.push(...out);
    }
    return { word, x, q, c, iq, ik, coeff, probes, ranked, selected, kv, scores, w, o };
  });
}
