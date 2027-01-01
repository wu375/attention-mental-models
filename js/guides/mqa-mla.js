import { number, chapter, hold, view, link } from './parts.js';
import { cachePerToken, kvHead, memoryAt } from '../model.js';
import { fmtPct, headPhase } from '../scene.js';

// Shazeer §3 and DeepSeek-V2 §§2.1.2–2.1.3, equations 9–11 and 15–19.
// This demo uses the same queries, omits RoPE and draws both up-projections.
export function mqaMla(a, b, t = a.steps.length - 1) {
  const mqa = a.steps[t], mla = b.steps[t], n = t + 1;
  const { H, dh } = a.spec;
  const pair = s => [s.fk, s.fv];
  const cache = ({ spec }) => `+${cachePerToken(spec)} numbers, ${memoryAt(spec, n)} in total`;

  // Find the most different output cell, then the position contributing
  // the largest absolute difference to that sum. Keep both indices fixed.
  const largest = gaps => gaps.indexOf(Math.max(...gaps));
  const j = largest(mqa.o.map((x, r) => Math.abs(x - mla.o[r])));
  const h = Math.floor(j / dh), cell = j % dh;
  const valueCell = spec => kvHead(spec, h) * dh + cell;
  const value = (s, i) => s.steps[i].v[valueCell(s.spec)];
  const term = (s, i) => s.steps[t].w[h][i] * value(s, i);
  const i = largest(mqa.w[h].map((_, r) => Math.abs(term(a, r) - term(b, r))));
  const uniform = [mqa, mla].every(step => step.w[h].every(w => w === step.w[h][0]));
  const weight = s => s.chips[h][i];
  const sameShare = mqa.w[h][i] === mla.w[h][i];
  const share = step => view('softmax', `Position ${i + 1} gets ${fmtPct(step.w[h][i], 1)}`, weight);

  // Stop while the chosen head's curves and value slices are still visible.
  const { start, active, filled: pause } = headPhase(H, h);
  const source = s => s.V[i].cells[valueCell(s.spec)];
  const output = s => s.O[t].cells[j];
  const mix = scene => view('mix',
    `${number(value(scene, i))} × weight ≈ ${number(term(scene, i))}`,
    (s, p) => p > active ? source(s) : null, start, pause);
  const result = step => view('mix', `Output cell ${j + 1} ≈ ${number(step.o[j])}`, output, pause);

  const query = (s, u) => u < .62 ? s.xcopies[0] : s.fq;
  const heads = v => Array.from({ length: H }, (_, r) => v.cells[r * dh]);
  // Follow the newest latent until its value slices emerge, then follow
  // the column being scored as the query moves through the cache.
  const rebuilt = (s, u) => u < .33 + t * Math.min(.08, .4 / n) ? s.C[t] : heads(s.V[t]);
  const key = (s, u) => s.K[Math.max(0, Math.min(t, Math.floor((u - .2) / (.74 / n))))];

  return [
    chapter('Start with the same four queries',
      `For token ${n}, MQA makes a key and a value alongside the queries. MLA makes a compact vector called a latent, marked c.`,
      view('project', 'One key k and one value v', pair),
      view('project', 'One latent c', s => s.fc),
      link('Same four queries', query, query, 'same')),

    chapter('Count four numbers per token',
      'Here MQA saves two numbers each for k and v. MLA saves all four in c. DeepSeek-V2 also caches a separate position key.',
      view('append', cache(a), pair),
      view('append', cache(b), s => s.fc),
      link('4 numbers each', pair, s => s.fc)),

    chapter('Expand each latent',
      'MLA builds four pairs per latent here. In practice, the query and output projections can do this work implicitly.',
      hold('append', 'Use the cached pair directly', pair),
      view('expand', 'One pair per head', null),
      link(['1 value', '4 values'], s => s.fv, rebuilt, 'different')),

    chapter('Follow each query to its key',
      'At each position, all four MQA queries score the same key. Each MLA query scores its own slice of the rebuilt key.',
      view('score', 'Four lines meet at one key', s => s.fq),
      view('score', 'Four lines reach four slices', s => s.fq), 4300 + 510 * n,
      link(['1 key', '4 keys'], key, (s, u) => heads(key(s, u)), 'different')),

    chapter(`Compare the weights in head ${h + 1}`,
      n === 1 ? 'Softmax gives the only position 100% in both models. Any difference in the result must come from the values.'
        : uniform ? 'Every position ties within this head. Softmax splits the weight evenly in both models, so compare the values.'
          : 'Softmax divides 100% across each row. The same query met different keys, so compare the weight at the marked position.',
      share(mqa), share(mla), 5200,
      link(sameShare ? `Same share at #${i + 1}` : `Weight at #${i + 1}`, weight, weight,
        sameShare ? 'same' : 'different')),

    chapter('Trace one contribution',
      `Head ${h + 1} weights the ${cell ? 'second' : 'first'} number at position ${i + 1}. MQA shares this value across heads. MLA gives each head its own.`,
      mix(a), mix(b), 6400,
      link(`Value at #${i + 1}`, source, source, 'different')),

    chapter('Compare the sums',
      `Head ${h + 1} adds the weighted values. Cell ${j + 1} shows the largest output difference, even with the same cache size here.`,
      result(mqa), result(mla),
      link(`Output cell ${j + 1}`, output, output, mqa.o[j] === mla.o[j] ? 'same' : 'different')),
  ];
}
