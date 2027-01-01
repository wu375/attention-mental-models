import { number, tokenName, chapter, hold, view, link } from './parts.js';
import { fmtPct } from '../scene.js';
import { productProgress } from '../write-motion.js';

// Dao & Gu §5.1 and Mamba2.step (Δ x Bᵀ), Yang et al. v1 Eq. 8 (β e kᵀ).
// The demo shares retention parameters. Each method carries its own state.
export function mambaGdn(a, b, t = a.steps.length - 1) {
  const m = a.steps[t], g = b.steps[t];
  const repeated = a.steps.slice(0, t).some(s => s.word === m.word);
  const token = tokenName(a.steps, t);
  const split = (s, p) => p > .55 ? [s.fk, s.fv] : null;
  const retain = s => view('decay', `Keep ${fmtPct(s.a)} of every cell`,
    (sc, p) => p > .2 ? sc.motion.retentionPercent : null, 0, .84);
  const written = (s, p) => p > .97 ? s.grid.g : null;
  const read = (s, p) => p < .56 ? s.fq : p < .97 ? s.out : s.O[t];

  // Follow the largest gap on the same numbered line before and after writing.
  const gaps = g.err.map(Math.abs);
  const i = gaps.indexOf(Math.max(...gaps));
  const num = x => number(x, 2);
  const prediction = `Line ${i + 1} predicts ${num(g.pred[i])}`;
  const change = `On line ${i + 1}, the prediction moves from ${num(g.pred[i])} to ${num(g.predAfter[i])} toward ${num(g.v[i])}.`;

  // Both projections share the value. Normalizing B into k preserves the
  // strongest column, so follow that column through both row updates.
  const keys = g.k.map(Math.abs);
  const j = keys.indexOf(Math.max(...keys));
  const value = s => s.fv.cells[i];
  const fraction = (s, u) => u < .04 ? value(s) : s.motion.retentionPercent;
  const guess = (s, u) => u < .04 ? value(s) : u < .46 + i * .025
    ? s.motion.matchLegend : s.motion.rails[i].dot;
  const correction = (s, u) => u < .06 ? s.err.cells[i] : s.motion.correctionRows[i].number;
  const cell = s => s.grid.cells[i][j];
  const write = (s, u) => {
    const p = productProgress(s.kind, u);
    // The last product cell appears by .56. Follow it into the state grid.
    if (p < .56) return s.delta ? s.err.cells[i] : value(s);
    return p < .87 ? s.motion.grid.cells[i][j] : cell(s);
  };
  const output = (s, u) => u < .56 ? cell(s) : read(s, u).cells[i];

  return [
    chapter('Find the key and value',
      repeated
        ? `For ${token}, each method sees a familiar key and value. What should it write this time?`
        : `For ${token}, both methods make a key and value for writing. They save the query for reading.`,
      view('project', 'Key B and value x', split),
      view('project', 'Key k and value v', split),
      link(`Same value #${i + 1}`, value, value, 'same')),

    chapter('Keep part of each grid',
      t === 0
        ? 'Both grids start at zero. Multiplying every cell by the same fraction still gives zero.'
        : 'Earlier writes gave the two grids different numbers. Here both keep the same fraction of every cell.',
      retain(m), retain(g),
      link(`Both keep ${fmtPct(m.a)}`, fraction, fraction, 'same')),

    chapter('What does the key predict?',
      t === 0
        ? 'Mamba-2 can write x directly. Gated DeltaNet predicts zero from the empty grid, so each gap equals the target value.'
        : 'Mamba-2 can write x directly. Gated DeltaNet uses k to predict v from the retained grid. Each gap is an error.',
      hold('decay', 'Use the incoming value', s => s.fv),
      view('predict', prediction, (s, p) => p > .72 ? s.motion.rails[i].g : null, 0, .94),
      link('GDN predicts first', value, guess, 'different')),

    chapter('Choose what to scale',
      'Mamba-2 uses Δ to control retention and scale the value. Gated DeltaNet uses a separate gate β to scale the error e.',
      view('append', `Scale x by Δ = ${num(m.dt)}`, s => s.fv, 0, .10),
      view('append', `Scale the error by β = ${num(g.beta)}`, (s, p) => p > .11 ? s.motion.correctionRows[i].number : s.err, 0, .28),
      link(['value', 'error'], value, correction, 'different')),

    chapter('Update the grids',
      'Multiply each scaled number by the whole key to build a row. Both methods add the resulting grid to memory.',
      view('append', 'Add Δ x Bᵀ', written, .10),
      view('append', 'Add β e kᵀ', written, .28), 10000,
      link(`Row ${i + 1}, column ${j + 1}`, write, write, 'different')),

    chapter('Check the same key again',
      `${change} This check leaves the grid unchanged.`,
      hold('append', 'Write complete', s => s.grid.g),
      view('recheck', `Close ${fmtPct(g.beta)} of each gap`,
        (s, p) => p > .10 ? s.motion.rails[i].g : null, 0, .92), 7800,
      link(`GDN checks row ${i + 1}`, cell,
        (s, u) => u < .04 ? s.pred.cells[i] : s.motion.rails[i].dot, 'different')),

    chapter('Read with the query',
      'Now the query takes the key’s place. It combines the columns of the updated grid to produce this token’s output.',
      view('mix', 'Read with C', read),
      view('mix', 'Read with q', read),
      link(`Read row ${i + 1}`, output, output)),
  ];
}
