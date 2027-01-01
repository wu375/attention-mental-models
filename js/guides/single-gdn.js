import { chapter, hold, link, number, view } from './parts.js';
import { vanilla } from './vanilla.js';
import { fmtPct } from '../scene.js';
import { productProgress } from '../write-motion.js';

// Yang et al. (2024, v1, Eq. 8). Track one value component from the
// prediction error through its row update, then distinguish S k from S q.
export function singleGdn(a, b, t = a.steps.length - 1) {
  const single = a.steps[t], g = b.steps[t];
  const v = vanilla(a, t, t), { n } = v;
  const earlier = a.steps.findIndex(s => s.word === single.word);
  const copy = earlier < t ? vanilla(a, t, earlier) : null;
  const store = copy ? `Vanilla keeps the pair at #${earlier + 1} and adds another copy at #${n}.`
    : `Vanilla adds a pair at #${n} and keeps every earlier pair intact.`;
  const weights = copy ? `The same query gives the identical keys at #${earlier + 1} and #${n} equal softmax weights.`
    : 'Softmax gives each stored value a share of the output.';
  const gaps = g.err.map(Math.abs);
  const i = gaps.indexOf(Math.max(...gaps));
  const row = g.dS[i].map(Math.abs);
  const j = row.indexOf(Math.max(...row));
  const num = x => number(x, 2);
  const value = s => s.fv.cells[i];
  const retention = (s, u) => u < .04 ? s.fv
    : t ? s.motion.retentionPercent : s.motion.retentionGrids[1].g;
  const guess = (s, u) => u < .04 ? s.fk : u < .46 + i * .025
    ? s.motion.matchLegend : s.motion.rails[i].dot;
  const correction = (s, u) => u < .06 ? s.err.cells[i] : s.motion.correctionRows[i].number;
  const write = (s, u) => {
    const p = productProgress(s.kind, u);
    if (p < .56) return s.err.cells[i];
    return p < .87 ? s.motion.grid.cells[i][j] : s.grid.cells[i][j];
  };
  const shares = (s, u) => copy ? [copy.share(s, u), v.share(s, u)] : v.share(s, u);
  const check = (s, u) => u < .04 ? s.pred.cells[i] : s.motion.rails[i].dot;
  const mixed = (s, u) => v.mix(s, u).cells[i];
  const read = (s, u) => u < .56 ? s.fq : (u < .97 ? s.out : s.O[t]).cells[i];

  return [
    chapter('Follow one value',
      `Both start with the same projections of ${v.word}. Gated DeltaNet applies SiLU to all three, then scales its key and query to unit length.`,
      view('project', `Value cell ${i + 1} ≈ ${num(single.v[i])}`, value),
      view('project', `Target cell ${i + 1} ≈ ${num(g.v[i])}`, value),
      link(['v', 'SiLU(v)'], value, value, 'different')),

    chapter('What happens to the past?',
      t === 0 ? 'Vanilla stores the first key and value. Gated DeltaNet starts with an empty grid, so scaling every cell leaves it at zero.'
        : `${store} Gated DeltaNet keeps ${fmtPct(g.a)} of each grid cell before writing.`,
      view('append', `Store key and value #${n}`, v.cached),
      view('decay', 'Scale all 36 cells by α', retention, 0, .84),
      link(['new pair', 'old grid'], v.cached, retention, 'different')),

    chapter('What does the key predict?',
      `Vanilla already has the full value. Gated DeltaNet multiplies the retained grid by the key. On line ${i + 1}, the dot predicts ${num(g.pred[i])} and the tick marks the target ${num(g.v[i])}.`,
      hold('append', `Keep value #${n}`, value),
      view('predict', `Line ${i + 1} error ≈ ${num(g.err[i])}`,
        (s, u) => u > .60 ? s.motion.rails[i].g : null, 0, .92), 7600,
      link(['stored', 'predicted'], value, guess, 'different')),

    chapter('How much should change?',
      'Subtract the prediction from the target to get the signed error. The gate β scales that error. A perfect prediction would leave the row unchanged.',
      hold('append', `Full value cell ≈ ${num(single.v[i])}`, value),
      view('append', `${fmtPct(g.beta)} of the error ≈ ${num(g.beta * g.err[i])}`, correction, 0, .28),
      link(['value', 'correction'], value, correction, 'different')),

    chapter('Two uses for a key',
      `Vanilla scores each key against the query. Gated DeltaNet multiplies the correction by each key component and adds the products to row ${i + 1} of the grid.`,
      view('score', `Score for #${n} ≈ ${num(single.scores[0][t])}`, v.score),
      view('append', `Add ${num(g.dS[i][j])} in column ${j + 1}`, write, .28), 9500,
      link(['score', 'update'], v.score, write, 'different')),

    chapter('Check the same key again',
      `${weights} Gated DeltaNet tries the unit key again. The update closed ${fmtPct(g.beta)} of each gap.`,
      view('softmax', copy ? `Each gets ${v.percent}` : `Value #${n} gets ${v.percent}`, shares),
      view('recheck', `Line ${i + 1} predicts ${num(g.pred[i])} → ${num(g.predAfter[i])}`, check, 0, .92), 7600,
      link(['share', 'prediction'], shares, check, 'different')),

    chapter('Read with the query',
      'Vanilla averages the cached values using their weights. Gated DeltaNet replaces the key with the query, so the output can differ from the prediction we just checked.',
      view('mix', `Output cell ${i + 1} ≈ ${num(single.o[i])}`, mixed),
      view('mix', `Output cell ${i + 1} ≈ ${num(g.o[i])}`, read),
      link(`Output cell ${i + 1}`, mixed, read, single.o[i] === g.o[i] ? 'same' : 'different')),
  ];
}
