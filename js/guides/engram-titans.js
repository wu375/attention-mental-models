import { chapter, hold, link, number, tokenName, view } from './parts.js';
import { fmtPct } from '../scene.js';

// Compare actual phrases. Distinct phrases can collide in the tiny hash tables.
function previous(words, t, size) {
  const suffix = words.slice(t + 1 - size, t + 1);
  for (let i = t - 1; i >= size - 1; i--) {
    if (suffix.every((word, j) => words[i + 1 - size + j] === word)) return i;
  }
  return -1;
}

// Prefer a repeat that reproduces all four rows, then one that repeats two.
export function repeatedSuffix(words) {
  for (const size of [3, 2]) {
    for (let t = words.length - 1; t >= size; t--) {
      if (previous(words, t, size) >= 0) return t;
    }
  }
  return words.length - 1;
}

// Cheng et al. (arXiv:2601.07372, eqs. 1–4), Behrouz et al. (arXiv:2501.00663, eqs. 12–15).
export function engramTitans(a, b, t = repeatedSuffix(a.steps.map(s => s.word))) {
  const e = a.steps[t], n = b.steps[t];
  const words = a.steps.map(s => s.window[2].name);
  const triple = previous(words, t, 3);
  const prior = triple >= 0 ? triple : previous(words, t, 2);
  const lookup = prior < 0
    ? 'Engram hashes each phrase twice to select four rows. Titans uses the key to predict the target value.'
    : `The ${triple >= 0 ? 'triple' : 'pair'} ending at #${prior + 1} picks ${triple >= 0 ? 'all four' : 'the first two'} rows again. Titans predicts the value using its current weights.`;
  const gate = prior < 0 ? `Pass ${fmtPct(e.gate, 1)} of the value`
    : `Gate #${prior + 1} ${fmtPct(a.steps[prior].gate, 1)} → #${t + 1} ${fmtPct(e.gate, 1)}`;
  const gaps = n.err.map(Math.abs);
  const i = gaps.indexOf(Math.max(...gaps));
  const line = (s, p) => p > .60 ? s.motion.rails[i].g : null;
  const rows = s => s.heads.map(head => head.mark);
  const num = x => number(x, 2);

  // Revisit the first pair lookup and the largest prediction gap after the update.
  const row = s => s.heads[0].mark;
  const lookupRow = (s, u) => u < .20 ? s.guideRows[0].name : row(s);
  const prediction = (s, u) => u < .04 ? s.fk : u < .42 + i * .025
    ? s.motion.matchLegend : s.motion.rails[i].dot;
  const value = (s, u) => u < .34 ? row(s) : u < .80 ? s.e : s.v;
  const loss = (s, u) => {
    if (u < .04) return s.pred.cells[i];
    if (u < .12) return s.motion.rails[i].dot;
    if (u < .35) return n.err[i] === 0 ? s.motion.lossSum : s.motion.squares[i].box;
    return u < .64 + i * .018 ? s.motion.squares[i].value : s.motion.lossSum;
  };
  const gateSignal = (s, u) => u < .22 ? s.k : u < .54 ? s.sweep : u < .62 ? s.score : s.gauge;
  const weight = (s, u) => u < .04 ? s.net.g : s.motion.weightValue;
  const check = (s, u) => u < .04 ? s.pred.cells[i] : s.motion.rails[i].dot;
  const residual = (s, u) => u < .48 ? s.gated : u < .97 ? s.result : s.O[t];
  const read = (s, u) => u < .56 ? s.fq : u < .97 ? s.out : s.O[t];

  return [
    chapter('What does the token supply?',
      `At ${tokenName(a.steps, t)}, Engram groups recent token IDs. Titans makes a key, a target value and a query.`,
      view('append', t < 2 ? 'Pad missing IDs with zeros' : 'Take the last 2 and 3 IDs',
        (s, p) => p > .62 ? s.numbers.map(item => item.g) : null),
      view('project', 'Save q for the final read', (s, p) => p > .55 ? [s.fq, s.fk, s.fv] : null),
      link(['token ID', 'key k'], s => s.numbers[2].g, s => s.fk, 'different')),

    chapter('Look up rows or predict a value',
      lookup,
      view('hash', `Rows ${e.addresses.join(', ')}`, (s, p) => p > .85 ? rows(s) : null),
      view('predict', `Line ${i + 1} gap = ${num(n.err[i])}`, line, 0, .90), 7600,
      link(['row', 'prediction'], lookupRow, prediction, 'different')),

    chapter('Where does the value come from?',
      'Engram projects the four joined rows into a key and value. Titans sums the squared prediction errors to get its loss.',
      view('read', 'Project the joined rows into k, v', (s, p) => p > .90 ? [s.k, s.v] : p > .60 ? s.e : null),
      view('loss', `Loss = ${num(n.loss)}`, (s, p) => p > .74 ? s.motion.lossSum : null, 0, .90),
      link(['value', 'loss'], value, loss, 'different')),

    chapter('How much should change?',
      'Engram compares context h with its key to scale the value. Titans traces the loss back to each memory weight.',
      view('gate', gate, (s, p) => p > .64 ? s.gauge : p > .22 ? [s.h, s.k] : null),
      view('gradient', 'Find each weight’s gradient', null, 0, .90), 7900,
      link(['gate', 'gradient'], gateSignal, weight, 'different')),

    chapter('What changes at inference?',
      'Engram keeps its learned tables fixed. Titans updates its memory weights using the gradient, momentum and decay.',
      hold('gate', 'The gate scales a copy', s => [s.v, s.gated]),
      view('append', 'Update both layers', (s, p) => p > .78 ? s.motion.weightValue : null, 0, .90), 7800,
      link(['fixed', 'updated'], s => s.heads[0].grid.cells[e.addresses[0]][0], weight, 'different')),

    chapter('Check the same input again',
      'The same IDs always select the same rows. Titans checks the same key after one update. Its loss can rise or fall.',
      hold('gate', 'Table rows stay unchanged', rows),
      view('recheck', `Final loss ${num(n.loss)} → ${num(n.lossAfter)}`, line, 0, .90),
      link(['same row', 'new M(k)'], row, check)),

    chapter('Read the result',
      'Engram adds the gated value to h. Titans sends the saved query through the updated network without another write.',
      view('mix', 'Add h + αv', (s, p) => p < .48 ? [s.h, s.gated] : p < .97 ? s.result : s.O[t]),
      view('mix', 'Read with q', read),
      link(['h + αv', 'M(q)'], residual, read, 'different')),
  ];
}
