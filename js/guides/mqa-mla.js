import { number, chapter, hold, view } from './parts.js';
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
  const share = step => view('softmax', `Position ${i + 1} gets ${fmtPct(step.w[h][i], 1)}`,
    s => s.chips[h][i]);

  // Stop while the chosen head's curves and value slices are still visible.
  const { start, active, filled: pause } = headPhase(H, h);
  const mix = scene => view('mix',
    `${number(value(scene, i))} × weight ≈ ${number(term(scene, i))}`,
    (s, p) => p > active ? s.V[i].cells[valueCell(s.spec)] : null, start, pause);
  const result = step => view('mix', `Output cell ${j + 1} ≈ ${number(step.o[j])}`,
    s => s.O[t].cells[j], pause);

  return [
    chapter('Start with the same four queries',
      `For token ${n}, MQA makes a key and a value alongside the queries. MLA makes a compact vector called a latent, marked c.`,
      view('project', 'One key k and one value v', pair),
      view('project', 'One latent c', s => s.fc)),

    chapter('Count four numbers per token',
      'Here MQA saves two numbers each for k and v. MLA saves all four in c. DeepSeek-V2 also caches a separate position key.',
      view('append', cache(a), pair),
      view('append', cache(b), s => s.fc)),

    chapter('Expand each latent',
      'MLA builds four pairs per latent here. In practice, the query and output projections can do this work implicitly.',
      hold('append', 'Use the cached pair directly', pair),
      view('expand', 'One pair per head', null)),

    chapter('Follow each query to its key',
      'At each position, all four MQA queries score the same key. Each MLA query scores its own slice of the rebuilt key.',
      view('score', 'Four lines meet at one key', s => s.fq),
      view('score', 'Four lines reach four slices', s => s.fq), 4300 + 510 * n),

    chapter(`Compare the weights in head ${h + 1}`,
      n === 1 ? 'Softmax gives the only position 100% in both models. Any difference in the result must come from the values.'
        : uniform ? 'Every position ties within this head. Softmax splits the weight evenly in both models, so compare the values.'
          : 'Softmax divides 100% across each row. The same query met different keys, so compare the weight at the marked position.',
      share(mqa), share(mla), 5200),

    chapter('Trace one contribution',
      `Head ${h + 1} weights the ${cell ? 'second' : 'first'} number at position ${i + 1}. MQA shares this value across heads. MLA gives each head its own.`,
      mix(a), mix(b), 6400),

    chapter('Compare the sums',
      `Head ${h + 1} adds the weighted values. Cell ${j + 1} shows the largest output difference, even with the same cache size here.`,
      result(mqa), result(mla)),
  ];
}
