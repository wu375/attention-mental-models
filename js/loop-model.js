// A tiny causal, attention-only loop. Every visit to the block uses the same
// three projection matrices. The three lists of activations are independent.
import { add, dot, matvec, scale, softmax, zeros } from './math.js';

export const loopVariant = {
  id: 'loop', group: 'depth', family: 'loop', kind: 'loop',
  name: 'Looped Transformer', abbr: '',
  sub: 'an attention-only example with three passes through the same block',
  papers: [
    { label: 'Dehghani et al., 2018', url: 'https://arxiv.org/abs/1807.03819' },
    { label: 'Geiping et al., 2025', url: 'https://arxiv.org/abs/2502.05171' },
    { label: 'Inkling 2 Mini', url: 'https://thinkingmachines.ai/news/inkling-2-mini/' },
  ],
  H: 1, G: 1, dh: 6, passes: 3,
};

// Use exactly the vanilla demo's weights, including its seed and scale.
export const loopWeights = (spec, base) => base;
export const loopMemory = (spec, n) => n * spec.passes * 2 * spec.G * spec.dh;

// Dehghani et al., Universal Transformers, Fig. 1 and eqs. (1)–(5).
// Keep only the attention part of (5), with one head and a causal mask.
// h₀ = embedding; q,k,v = Wq hᵣ₋₁, Wk hᵣ₋₁, Wv hᵣ₋₁
// hᵣ(t) = Σᵢ softmaxᵢ(qᵣ(t)ᵀ kᵣ(i) / √d) vᵣ(i), i ≤ t.
// Tokens arrive sequentially. Running all positions at depth r before r+1
// gives identical results because each read stops at its own position.
//
// The full-cache convention follows Geiping et al., §§6.1–6.2, and Huginn's
// key_cache[step_idx] and value_cache[step_idx] in the reference code:
// https://huggingface.co/tomg-group-umd/huginn-0125/blob/main/raven_modeling_minimal.py
// Reusing cache entries across passes would be a separate design choice.
// Three fixed passes illustrate the schedule in Inkling 2 Mini. This is not
// its architecture. Omitted: prelude, coda, gated messages, positional and
// depth encodings, residuals, norms, feed-forward layers, output projection,
// dropout, adaptive stopping and language modeling head.
export function computeLoop(words, xs, W, spec) {
  const histories = Array.from({ length: spec.passes }, () => []);
  return words.map((word, t) => {
    const x = xs[t];
    let h = x;
    const passes = histories.map((entries) => {
      const input = h;
      const q = matvec(W.Wq, input);
      const k = matvec(W.Wk, input);
      const v = matvec(W.Wv, input);
      entries.push({ k, v });
      const scores = entries.map(entry => dot(q, entry.k) / Math.sqrt(spec.dh));
      const w = softmax(scores);
      h = entries.reduce((sum, entry, i) => add(sum, scale(entry.v, w[i])), zeros(spec.dh));
      // Same head-shaped arrays as vanilla attention, for the shared read animation.
      return { input, q, k, v, scores: [scores], w: [w], o: h };
    });
    return { word, x, passes, projections: W, ...passes.at(-1) };
  });
}
