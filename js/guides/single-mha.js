import { tokenName, chapter, hold, view, link } from './parts.js';
import { cachePerToken } from '../model.js';
import { fmtPct, headPhase } from '../scene.js';

// Vaswani et al. §§3.2.1–3.2.2. The demo uses separate projection matrices
// and widths for these two models and stops before the output projection.
export function singleMha(a, b, t = a.steps.length - 1) {
  const single = a.steps[t], mha = b.steps[t], n = t + 1;
  const { H, dh } = b.spec;
  const heads = v => mha.w.map((_, h) => v.cells[h * dh]);
  const query = (s, p) => p < .62 ? s.xcopies[0] : heads(s.fq);
  const pair = s => [s.fk, s.fv];
  // Keep the pins on the column under the query in Scene.apply_score.
  const key = (s, p) => s.K[Math.max(0, Math.min(t, Math.floor((p - .2) / (.74 / n))))];

  // Track the second position when available. Choose the later head whose
  // share there differs most from head 1, taking the first in a tie.
  const i = Math.min(1, t), token = tokenName(a.steps, i);
  const gaps = mha.w.slice(1).map(row => Math.abs(row[i] - mha.w[0][i]));
  const h = 1 + gaps.indexOf(Math.max(...gaps));
  const uniform = [single, mha].every(step => step.w.every(row => row.every(w => w === row[0])));
  const share = (step, r) => fmtPct(step.w[r][i], 1);
  const label = `Position ${i + 1} gets ${share(single, 0)}`;
  const weight = s => s.wl[i];
  const same = single.w[0][i] === mha.w[h][i];
  const first = headPhase(H, 0), next = headPhase(H, h);
  const slice = (s, p) => p > first.active ? s.V[i].segRect : s.V[i].cells[0];
  const output = s => s.O[t];
  const filled = (s, p) => heads(output(s)).filter((_, r) => p >= headPhase(H, r).filled);

  return [
    chapter('Count the queries',
      `For ${tokenName(a.steps, t)}, Vanilla makes one query. MHA uses its own projection and splits the result into four queries.`,
      view('project', 'One query of six numbers', s => s.fq),
      view('project', 'Four queries of two numbers each', s => s.fq),
      link(['1 query', '4 queries'], (s, p) => p < .58 ? s.fq.g : s.fq, query, 'different')),

    chapter('Store a pair for each head',
      'Each head stores a key to match against queries and a value to mix into the output.',
      view('append', `One pair adds ${cachePerToken(a.spec)} numbers`, pair),
      view('append', `Four pairs add ${cachePerToken(b.spec)} numbers`, pair),
      link(['1 value', '4 values'], s => s.fv, s => heads(s.fv), 'different')),

    chapter('Match each query to its keys',
      'Each query scores every position so far, including the current token. Follow the four lines in MHA to the matching key slices.',
      view('score', 'One score per position', s => s.fq),
      view('score', 'Four scores per position', s => s.fq), 4300 + 510 * n,
      link(['1 key', '4 keys'], key, (s, p) => heads(key(s, p)), 'different')),

    chapter('Read the weights across each row',
      n === 1 ? 'Softmax gives the only token 100% in every head. Each head still has its own value to read.'
        : uniform ? 'All positions tie within each head. Softmax splits the weight evenly across each row.'
          : `Softmax divides 100% across each row independently. Look down the column for ${token} to compare its share across heads.`,
      view('softmax', label, weight),
      view('softmax', 'Each of four rows totals 100%', null), 5500,
      link(['1 row', '4 rows'], (s, p) => p < .32 ? s.K[i] : weight(s), s => s.chips.map(row => row[i]), 'different')),

    chapter('Follow one value into the mix',
      `Vanilla applies one weight to all six numbers of the value at ${token}. MHA’s first head weights only its own two numbers.`,
      view('mix', label, s => s.V[i]),
      view('mix', `Head 1 gives it ${share(mha, 0)}`, slice, 0, first.filled),
      link(['6 numbers', '2 numbers'], s => s.V[i], slice, 'different')),

    chapter(`Watch head ${h + 1} read the same position`,
      `The heads can run in parallel. At ${token}, head 1 gives its slice ${share(mha, 0)} and head ${h + 1} gives its slice ${share(mha, h)}.`,
      hold('mix', label, weight),
      view('mix', `Head ${h + 1} gives it ${share(mha, h)}`, s => s.chips[h][i], first.filled, next.filled),
      link(`Weight at #${i + 1}`, weight, s => s.chips[h][i], same ? 'same' : 'different')),

    chapter('Join the four results',
      'Each head sums its weighted values. MHA stacks the four results into one vector. The usual output projection comes next, outside this demo.',
      hold('mix', 'One sum of six numbers', output),
      view('mix', 'Four sums of two numbers each', output, next.filled),
      link(['1 mix', '4 mixes'], output, filled, 'different')),
  ];
}
