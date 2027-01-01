import { chapter, hold, view, link } from './parts.js';
import { fmtPct } from '../scene.js';

// Graves, Wayne & Danihelka §3.2, eqs. 3–4, and §3.3. The read precedes
// the write here because computeNTM follows Collier & Beel's step order.
export function lstmNtm(a, b, t = a.steps.length - 1) {
  const l = a.steps[t], n = b.steps[t];
  const peak = weights => weights.indexOf(Math.max(...weights));
  const r = peak(n.read.w), w = peak(n.write.w);
  const weight = n.write.w[w];
  // Track the entry shown in CellScene's example and the corresponding
  // column of the row TapeScene uses for both parts of the write.
  const j = peak(l.c0.map((v, k) => Math.abs(v - l.cf[k])));
  const keep = 1 - weight * n.e[j];
  const address = (key, column, row) => (s, p) =>
    p < .34 ? s.parts[key] : p < .9 ? s[column].g : s[column].labels[row];
  const edit = key => (s, p) => p < .4 ? s.parts[key] : s.grid.cells[w][j];
  const cell = s => s.cv;
  const output = (s, p) => p >= .97 ? s.O[t] : s.outV;

  // Entry j has one source in the cell and one per row in the tape.
  // The read gathers column j before the write edits that column.
  const entry = s => s.cv.cells[j];
  const column = s => s.grid.cells.map(row => row[j]);
  const target = s => s.grid.cells[w][j];
  const write = key => (s, u) => u < .4 ? s.parts[key].cells[j] : target(s);
  const add = (s, u) => u < .49 ? s.gates.g.cells[j] : u < .82 ? s.prod.cells[j] : entry(s);
  // Only the LSTM output preserves the entry index. The NTM's output
  // projection mixes the whole saved read with the controller state.
  const updated = (s, u) => u < .37 ? entry(s) : u < .56 ? s.tcv.cells[j]
    : u < .69 ? s.hv.cells[j] : output(s, u);
  const saved = (s, u) => u < .16 ? s.rv.cells[j] : output(s, u);

  return [
    chapter('Where did erase and add come from?',
      'The LSTM forget and input gates inspired the NTM’s two writing steps. First erase some old content, then add new content.',
      view('project', 'Forget f and input i', (s, p) => p > .72 ? [s.gates.f, s.gates.i] : null),
      view('project', 'Erase e and add a', (s, p) => p > .72 ? [s.parts.e, s.parts.a] : null),
      link(['keep', 'erase'],
        (s, u) => (u < .25 ? s.tokens[t] : s.gates.f).cells[j],
        (s, u) => (u < .25 ? s.tokens[t] : s.parts.e).cells[j], 'different')),

    chapter('Where can the model read?',
      t === 0
        ? 'The LSTM cell starts at zero. The NTM read key q matches all six rows equally because they start with the same tiny values.'
        : 'The LSTM has one cell vector. The NTM read head compares q with every row and blends those matches with its last weights.',
      view('decay', 'One cell vector c', (s, p) => p > .18 ? s.cv : null, 0, .34),
      view('score', `Row ${r + 1} gets ${fmtPct(n.read.w[r], 1)} of the read`, address('q', 'colR', r)), 8200,
      link(['1 source', `${n.M0.length} sources`], entry, column, 'different')),

    chapter('Save the read before writing',
      `For token ${t + 1}, this NTM mixes the old rows using the read weights. The LSTM reads the cell after updating it.`,
      hold('decay', 'The cell still holds its old values', cell, .34),
      view('read', 'Save the weighted sum r', (s, p) => p < .35 ? s.colR.g : s.rv),
      link('NTM reads first', entry, (s, u) => u < .35 ? column(s) : s.rv.cells[j], 'different')),

    chapter('Where will the write land?',
      'The NTM write head blends matches for k with its own last weights, shifts them along the rows, then sharpens the peaks.',
      hold('decay', 'The gates act on the same cell', cell, .34),
      view('waddress', `Row ${w + 1} gets ${fmtPct(weight, 1)} of the write`, address('k', 'colW', w)), 8200,
      link(`NTM favors row ${w + 1}`, entry, target, 'different')),

    chapter('How much survives?',
      'Each LSTM entry keeps the fraction f. Each NTM entry loses its column’s erase fraction e times its row’s write weight.',
      view('decay', `Entry ${j + 1} keeps ${fmtPct(l.f[j])}`, s => [s.keepPct[j], s.cv.cells[j]], .34, .84),
      view('erase', `Row ${w + 1}, column ${j + 1} keeps ${fmtPct(keep, 1)}`, edit('e'), 0, .86),
      link(`What #${j + 1} keeps`, (s, u) => u < .45 ? s.gates.f.cells[j] : entry(s), write('e'))),

    chapter('Add to what survived',
      'The LSTM input gate i scales each entry of candidate g. The NTM reuses each row’s write weight to scale the add vector a.',
      view('append', 'Add i ⊙ g to the cell',
        (s, p) => p < .5 ? [s.gates.i, s.gates.g] : p < .82 ? s.prod : s.cv.cells[j]),
      view('write', `Row ${w + 1} adds ${fmtPct(weight, 1)} × a`, edit('a'), 0, .86),
      link(`Addition to #${j + 1}`, add, write('a'))),

    chapter('Which memory reaches the output?',
      'The LSTM output gate scales tanh(c) after the update. This NTM combines the earlier read r with its controller state.',
      view('mix', 'Read the updated cell', (s, p) => p < .52 ? s.gates.o : p < .69 ? s.hv : output(s, p)),
      view('mix', 'Use the read saved before writing', (s, p) => p < .16 ? s.rv : output(s, p)),
      link('NTM uses saved r', updated, saved, 'different')),
  ];
}
