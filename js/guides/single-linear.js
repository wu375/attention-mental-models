import { chapter, hold, link, number, tokenName, view } from './parts.js';
import { vanilla } from './vanilla.js';
import { dot } from '../math.js';
import { cachePerToken, memoryAt } from '../model.js';
import { fmtPct } from '../scene.js';

// Katharopoulos et al., Eqs. 18–20. The linear scene's k and q already
// include ELU + 1. Expand just one term of S q to recover its implied share.
export function singleLinear(a, b, t = a.steps.length - 1) {
  const v = vanilla(a, t), { i, n } = v;
  const single = a.steps[t], linear = b.steps[t];
  const match = dot(b.steps[i].k, linear.q);
  const share = fmtPct(match / linear.den, 1);
  const write = beat => ({ ...beat, t: i });
  const value = s => s.fv;
  const key = s => s.fk;
  const pair = s => [s.fk, s.fv];
  const product = (s, u) => u < .18 ? s.fv : u < .70 ? s.motion.grid.g : s.grid.g;
  const sum = (s, u) => u < .90 ? s.motion.key : s.zrow.g;
  const memory = s => [s.grid.g, s.zrow.g];
  const numerator = (s, u) => u < .37 ? s.grid.g : s.motion.readNumerator;
  const total = (s, u) => u < .53 ? s.motion.readNumerator : s.motion.readDen;

  // Repeated copies of one value yield the same output up to roundoff.
  const gaps = single.o.map((x, j) => Math.abs(x - linear.o[j]));
  const same = Math.max(...gaps) < 1e-10;
  const j = same ? 0 : gaps.indexOf(Math.max(...gaps));
  const result = step => `Output cell ${j + 1} ≈ ${number(step.o[j])}`;
  const mixed = (s, u) => v.mix(s, u).cells[j];
  const divided = (s, u) => (u < .70 ? s.motion.readNumerator : u < .97 ? s.out : s.O[t]).cells[j];

  return [
    chapter('Follow one value',
      `Both methods project ${v.word} with the same matrices. Linear attention applies ELU + 1 to the key and query, leaving the value unchanged.`,
      write(view('project', 'Keep the projected key and query', value)),
      write(view('project', 'Make the key and query positive', value)),
      link(`Same value at #${i + 1}`, value, value, 'same')),

    chapter('Where does the value go?',
      'Vanilla stores a separate key and value. Linear attention multiplies each value component by the whole mapped key, then adds this outer product to S.',
      write(view('append', `Keep the pair at #${i + 1}`, pair)),
      write(view('append', 'Add six rows of products to S', product, 0, .79)), 10000,
      link(['pair', 'grid'], pair, product, 'different')),

    chapter('Keep track of the keys',
      'Vanilla can revisit this key on its own. Linear attention adds the mapped key to z, a running sum used to calculate the total weight.',
      write(hold('append', `Keep key #${i + 1}`, key)),
      write(view('append', 'Add the key to z', sum, .79, 1)), 5200,
      link(['one key', 'key sum'], key, sum, 'different')),

    chapter('Count the stored numbers',
      `By ${tokenName(a.steps, t)}, Vanilla has stored ${cachePerToken(a.spec)} numbers per position. Linear attention always keeps 36 in S and six in z.`,
      view('score', `${memoryAt(a.spec, n)} numbers in the cache`, s => s.box, 0, .20),
      view('mix', `${memoryAt(b.spec, n)} numbers in memory`, memory, 0, .30), 5100,
      link(['growing', 'fixed'], s => s.box, memory, 'different')),

    chapter('What does the query read?',
      `Vanilla scores each key separately. Find the score for ${v.word}. The mapped query reads S directly to get a weighted sum of values.`,
      view('score', 'One scaled dot product per key', v.score, .20),
      view('mix', 'S q combines the columns', numerator, .30, .45), 4300 + 510 * n,
      link(['one score', 'sum'], v.score, numerator, 'different')),

    chapter(`Find the share at #${i + 1}`,
      `Softmax turns Vanilla’s scores into percentages. To find the linear share, divide the dot product of the mapped key and query (${number(match, 2)}) by the total zᵀq (${number(linear.den, 2)}).`,
      view('softmax', `Softmax gives #${i + 1} ${v.percent}`, v.share),
      view('mix', `Implied share at #${i + 1} ≈ ${share}`, total, .45, .61), 7500,
      link(['share', 'total'], v.share, total, 'different')),

    chapter('Compare the two averages',
      n === 1 ? 'Both methods give the only value 100% of the weight. The outputs match.'
        : same ? 'Both methods return the same average here. Repeating one value gives that value back under either weighting rule.'
          : `Vanilla adds the weighted values. Linear attention divides S q by zᵀq. The outputs differ most in cell ${j + 1}.`,
      view('mix', result(single), mixed),
      view('mix', result(linear), divided, .61),
      link(`Output cell ${j + 1}`, mixed, divided, same ? 'same' : 'different')),
  ];
}
