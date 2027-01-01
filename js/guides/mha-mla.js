import { tokenName, number, chapter, hold, view, link } from './parts.js';
import { cachePerToken, memoryAt } from '../model.js';
import { fmtPct, headPhase } from '../scene.js';

// Vaswani et al. §3.2.2 and DeepSeek-V2 §2.1.2. The demo shares Wq,
// omits the separate position key and shows both up-projections explicitly.
export function mhaMla(a, b, t = a.steps.length - 1) {
  const mha = a.steps[t], mla = b.steps[t], n = t + 1;
  const { H, dh } = a.spec;
  const query = (s, u) => u < .62 ? s.xcopies[0] : s.fq;
  const pairs = s => [s.fk, s.fv];
  const latent = s => s.fc;
  const cache = ({ spec }) => `+${cachePerToken(spec)} numbers, ${memoryAt(spec, n)} in total`;
  const rebuilt = (s, u) => u < .33 + t * Math.min(.08, .4 / n) ? s.C[t] : [s.K[t], s.V[t]];

  // Follow the largest change in attention share. If all shares match,
  // pick the largest score change so the effect of softmax is still visible.
  const gaps = field => mha[field].flatMap((row, r) =>
    row.map((x, j) => Math.abs(x - mla[field][r][j])));
  const weights = gaps('w');
  const same = weights.every(x => x === 0);
  const delta = same ? gaps('scores') : weights;
  const index = delta.indexOf(Math.max(...delta));
  const h = Math.floor(index / n), i = index % n, offset = h * dh;
  const uniform = mha.w[h].every(w => w === mha.w[h][0]);
  const chip = s => s.chips[h][i];
  const scored = .2 + .74 * (i + .62) / n;
  const key = (s, u) => u < scored ? s.K[i].cells[offset] : chip(s);
  const score = step => view('score', `Position ${i + 1} scores ${number(step.scores[h][i], 2)}`, key);
  const share = step => view('softmax', `Position ${i + 1} gets ${fmtPct(step.w[h][i], 1)}`, chip);

  // Keep the same two coordinates in view from the value to the head's sum.
  const { start, active, filled } = headPhase(H, h);
  const slice = v => v.slice(offset, offset + dh);
  const format = v => slice(v).map(x => number(x, 2)).join(', ');
  const value = (s, u) => u > active ? s.V[i].segRect : s.V[i].cells[offset];
  const output = s => slice(s.O[t].cells);
  const mix = side => view('mix', `Value at #${i + 1} = [${format(side.steps[i].v)}]`, value, start, filled);
  const result = step => view('mix', `Head ${h + 1} = [${format(step.o)}]`, output, filled);
  const match = (x, y) => slice(x).every((v, j) => v === y[offset + j]) ? 'same' : 'different';

  return [
    chapter('Start with the same four queries',
      `The four slices of q for ${tokenName(a.steps, t)} match across models here. Compare what each model makes alongside q.`,
      view('project', 'Four keys and four values', pairs),
      view('project', 'One compact vector called a latent', latent),
      link('Same four queries', query, query, 'same')),

    chapter('Count what stays in the cache',
      'MHA saves four pairs per token, each with two numbers for the key and two for the value. MLA saves one four-number latent c here.',
      view('append', cache(a), pairs),
      view('append', cache(b), latent),
      link(['4 pairs', '1 latent'], pairs, latent, 'different')),

    chapter('Give each head its own pair',
      'MLA expands each shared latent into a separate key and value for each head. In MQA all heads read one shared pair.',
      hold('append', 'Four pairs ready in the cache', pairs),
      view('expand', 'Four temporary pairs per latent', null),
      link(['cached', 'rebuilt'], pairs, rebuilt, 'different')),

    chapter(`Follow head ${h + 1} to position ${i + 1}`,
      'Both models score every position. MHA makes each key directly from the token. MLA makes it from the latent.',
      score(mha), score(mla), 4300 + 510 * n,
      link(`Head ${h + 1} at #${i + 1}`, key, key, mha.scores[h][i] === mla.scores[h][i] ? 'same' : 'different')),

    chapter('Turn scores into weights',
      n === 1 ? 'With one position, softmax always gives it 100%. Only the values can change the result.'
        : same && uniform ? 'Every position ties in this row. Softmax splits the weight evenly in both models.'
          : same ? 'The scores give the same weights in both models. Compare the values next.'
            : `Softmax divides 100% across each row. Head ${h + 1} at position ${i + 1} shows the largest change in weight.`,
      share(mha), share(mla), 5200,
      link(`Weight at #${i + 1}`, chip, chip, same ? 'same' : 'different')),

    chapter(`Trace the value at position ${i + 1}`,
      `Head ${h + 1} multiplies both numbers in its slice by the same weight. Follow the orange curve from that slice to the output.`,
      mix(a), mix(b),
      link(`Head ${h + 1} value`, value, value, match(a.steps[i].v, b.steps[i].v))),

    chapter('Join the four weighted sums',
      `Each head sums its weighted values. Compare the two numbers from head ${h + 1}. MLA keeps all four heads with a quarter of the cache here.`,
      result(mha), result(mla),
      link(`Head ${h + 1} output`, output, output, match(mha.o, mla.o))),
  ];
}
