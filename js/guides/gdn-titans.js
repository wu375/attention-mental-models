import { number, tokenName, chapter, view, link } from './parts.js';
import { fmtPct } from '../scene.js';
import { productProgress } from '../write-motion.js';

// Yang et al. (arXiv:2412.06464v1, eq. 8), Behrouz et al. (arXiv:2501.00663v1, eqs. 12–15).
export function gdnTitans(a, b, t = a.steps.length - 1) {
  const g = a.steps[t], n = b.steps[t];
  const token = tokenName(a.steps, t);
  const split = (s, p) => p > .55 ? [s.fq, s.fk, s.fv] : null;
  const read = (s, p) => p < .56 ? s.fq : p < .97 ? s.out : s.O[t];

  // Follow a single component with a large combined mismatch in both memories.
  const gaps = g.err.map((v, i) => Math.abs(v) + Math.abs(n.err[i]));
  const i = gaps.indexOf(Math.max(...gaps));
  const num = x => number(x, 2);
  const predict = step => view('predict', `Line ${i + 1} gap = ${num(step.err[i])}`,
    (s, p) => p > .52 ? s.motion.rails[i].g : null, 0, .90);
  const recheck = step => view('recheck',
    `Gap ${num(step.err[i])} → ${num(step.v[i] - step.predAfter[i])}`,
    (s, p) => p > .10 ? s.motion.rails[i].g : null, 0, .90);
  const result = n.lossAfter < n.loss ? 'falls here, but can rise' :
    n.lossAfter > n.loss ? 'rises on this token' : 'stays the same';

  const key = s => s.fk;
  const prediction = (s, u) => u < .04 ? key(s) : u < .42 + i * .025
    ? s.motion.matchLegend : s.motion.rails[i].dot;
  const scaled = (s, u) => u < .06 ? s.err.cells[i] : s.motion.correctionRows[i].number;
  const squared = (s, u) => {
    if (u < .04) return s.pred.cells[i];
    if (u < .12) return s.motion.rails[i].dot;
    const square = s.motion.squares[i];
    if (u < .35) return n.err[i] === 0 ? s.motion.lossSum : square.box;
    return square.value;
  };

  // Follow the largest correction in this row from the product into memory.
  // Titans shows its own selected weight and the gradient for that weight.
  const row = g.dS[i].map(Math.abs);
  const j = row.indexOf(Math.max(...row));
  const write = (s, u) => {
    const p = productProgress(s.kind, u);
    if (p < .56) return s.err.cells[i];
    return p < .87 ? s.motion.grid.cells[i][j] : s.grid.cells[i][j];
  };
  const weight = (s, u) => u < .04 ? s.net.g : s.motion.weightValue;
  const checked = (s, u) => u < .04 ? s.pred.cells[i] : s.motion.rails[i].dot;
  const output = (s, u) => u < .56 ? s.fq : read(s, u).cells[i];

  return [
    chapter('One key, two memories',
      `For ${token}, both use the same key k to learn the value v. They save the same query q for reading.`,
      view('project', 'A matrix stores the memory', split),
      view('project', 'A two-layer network stores it', split),
      link('Same key k', key, key, 'same')),

    chapter('Predict the value from the key',
      `Gated DeltaNet keeps ${fmtPct(g.a)} of its matrix before predicting. On line ${i + 1}, the gap is ${num(g.v[i])} minus the prediction.`,
      predict(g), predict(n),
      link(`Prediction #${i + 1}`, prediction, prediction)),

    chapter('Use the prediction gaps',
      'Gated DeltaNet scales each signed gap by β. Titans squares the gaps and adds them to measure the loss.',
      view('append', `Scale each gap by β = ${num(g.beta)}`, (s, p) => p > .11 ? s.motion.correctionRows[i].number : s.err, 0, .28),
      view('loss', `Sum of squares = ${num(n.loss)}`, (s, p) => p > .74 ? s.motion.lossSum : null, 0, .90),
      link([`βe #${i + 1}`, `e² #${i + 1}`], scaled, squared, 'different')),

    chapter('Find what to change',
      'Each scaled gap times the key gives one matrix row. Titans traces the loss through both layers to find each weight’s gradient.',
      view('append', 'Build the correction β e kᵀ', (s, p) => p > .73 ? s.motion.grid.g : null, .28, .78),
      view('gradient', 'Find the gradient of the loss', null, 0, .90), 8500,
      link(['write', 'gradient'], write, weight, 'different')),

    chapter('Update the memory',
      t === 0
        ? 'Titans takes a step against the gradient and shrinks old weights. On the first token, past momentum is zero.'
        : `Titans steps against the gradient, carries over ${fmtPct(n.eta)} of past momentum and shrinks old weights by ${fmtPct(n.alpha, 1)}.`,
      view('append', 'Add to the retained matrix', (s, p) => p > .97 ? s.grid.g : null, .78),
      view('append', 'Update both layers', (s, p) => p > .78 ? s.motion.weightValue : null, 0, .90), 7600,
      link(['cell', 'weight'], write, weight)),

    chapter('Try the same key again',
      `With a unit key, Gated DeltaNet closes ${fmtPct(g.beta)} of each gap. Titans’ total squared error ${result}.`,
      recheck(g), recheck(n), 7800,
      link(`Recheck line ${i + 1}`, checked, checked)),

    chapter('Read with the query',
      'Now q replaces k. Each memory returns an output for this token without changing what it just learned.',
      view('mix', 'Multiply the matrix by q', read),
      view('mix', 'Run q through the network', read),
      link(`Read output #${i + 1}`, output, output)),
  ];
}
