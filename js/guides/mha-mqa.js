import { tokenName, number, chapter, view, link } from './parts.js';
import { cachePerToken, kvHead, memoryAt } from '../model.js';
import { fmtPct, headPhase } from '../scene.js';

// Vaswani et al. §3.2.2 and Shazeer §3. Only this demo ties MQA's key
// and value projections to MHA's first head (see makeWeights).
export function mhaMqa(a, b, t = a.steps.length - 1) {
  const mha = a.steps[t], mqa = b.steps[t], n = t + 1;
  const { H, dh } = a.spec;
  const token = tokenName(a.steps, t);
  const cache = ({ spec }) => view('append',
    `+${cachePerToken(spec)} numbers, ${memoryAt(spec, n)} in total`, s => [s.fk, s.fv]);

  // Track one value through two reads. Pick the position where changing
  // just the query has the largest effect on its weight in MQA.
  const gaps = mqa.w[0].map((w, i) => Math.abs(w - mqa.w[1][i]));
  const i = gaps.indexOf(Math.max(...gaps));
  const uniform = mqa.w.every(row => row.every(w => w === row[0]));
  const share = (step, h) => fmtPct(step.w[h][i], 1);
  const pause = h => headPhase(H, h).filled;
  const mix = (step, h) => view('mix', `Position ${i + 1} gets ${share(step, h)}`,
    (s, p) => p > headPhase(H, h).active ? s.V[i].segRect : null,
    h === 0 ? 0 : pause(h - 1), pause(h));

  // Compare the same coordinate in both heads, before output projection.
  const delta = mqa.o.slice(0, dh).map((v, j) => Math.abs(v - mqa.o[dh + j]));
  const j = delta.indexOf(Math.max(...delta));
  const result = step => view('mix',
    `Head 1 = ${number(step.o[j])}, head 2 = ${number(step.o[dh + j])}`,
    s => [s.O[t].cells[j], s.O[t].cells[dh + j]], pause(1));

  const query = (s, u) => u < .62 ? s.xcopies[0] : s.fq;
  // Pin one cell per MHA slice. Follow the same column as Scene.apply_score.
  const heads = v => Array.from({ length: H }, (_, h) => v.cells[h * dh]);
  const key = (s, u) => s.K[Math.max(0, Math.min(t, Math.floor((u - .2) / (.74 / n))))];
  const weight = s => s.chips[0][i];
  const value = h => (s, u) => u > headPhase(H, h).active
    ? s.V[i].segRect : s.V[i].cells[kvHead(s.spec, h) * dh];
  const output = s => s.O[t].cells[dh + j];

  return [
    chapter('Keep all four queries',
      `Each head makes a different query for ${token}. Compare the four slices of q. They match across the two models.`,
      view('project', 'Four queries, four keys', s => s.fq),
      view('project', 'Four queries, one key', s => s.fq),
      link('Same four queries', query, query, 'same')),

    chapter('Count the cached numbers',
      'MHA stores four key and value pairs per token. MQA stores one shared pair, so its cache takes a quarter of the space.',
      cache(a), cache(b),
      link(['4 values', '1 value'], s => heads(s.fv), s => s.fv, 'different')),

    chapter('Follow the lines to the keys',
      'Each head scores every position so far. In MHA the lines reach four separate keys. In MQA they meet at the same key.',
      view('score', 'Each query uses its own key', s => s.fq),
      view('score', 'All queries use the same key', s => s.fq), 4300 + 510 * n,
      link(['4 keys', '1 key'], (s, u) => heads(key(s, u)), key, 'different')),

    chapter('Read each orange row',
      n === 1 ? 'Softmax gives the only position 100% of the weight in every head, regardless of its score.'
        : uniform ? 'Repeating one word gives every position the same key within a head. Softmax splits each row evenly.'
          : 'Softmax turns each row of scores into weights that sum to 100%. Different queries can give the same key different weights.',
      view('softmax', 'Four rows of weights', null),
      view('softmax', 'Four rows of weights', null), 5000,
      link(`Same share at #${i + 1}`, weight, weight, 'same')),

    chapter('Match head 1',
      'In this example, MQA shares the keys and values from MHA’s first head. Follow the matching curves into the first slice.',
      mix(mha, 0), mix(mqa, 0),
      link(`Same value at #${i + 1}`, value(0), value(0), 'same')),

    chapter('Switch to head 2',
      uniform ? 'The weights stay the same. MHA switches to its second set of values. MQA reads the same values again.'
        : `MHA switches keys and values. MQA changes only the query. Compare head 2’s weight at position ${i + 1} with head 1’s ${share(mqa, 0)}.`,
      mix(mha, 1), mix(mqa, 1),
      link(['separate', 'shared'], value(1), value(1), 'different')),

    chapter('Join the four results',
      `Compare the ${j === 0 ? 'first' : 'second'} number from heads 1 and 2. ` + (uniform
        ? 'MQA gets the same result from the same values and weights here.'
        : 'Different weights let MQA mix the same values into different results.'),
      result(mha), result(mqa),
      link(`Head 2, cell ${j + 1}`, output, output, mha.o[dh + j] === mqa.o[dh + j] ? 'same' : 'different')),
  ];
}
