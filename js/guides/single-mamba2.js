import { chapter, hold, link, number, tokenName, view } from './parts.js';
import { vanilla } from './vanilla.js';
import { dot } from '../math.js';
import { memoryAt } from '../model.js';
import { fmtPct } from '../scene.js';

// Expand one term of h C in the Mamba-2 recurrence. Decay precedes
// addition, so only steps strictly after i scale the write made at i.
export function singleMamba(a, b, t = a.steps.length - 1) {
  const v = vanilla(a, t, t > 1 ? 1 : 0), { i, n } = v;
  const single = a.steps[t], m = b.steps[t], first = b.steps[i];
  const kept = b.steps.slice(i + 1, n).reduce((r, step) => r * step.a, 1);
  const factor = first.dt * kept * dot(first.k, m.q);
  const earlier = beat => ({ ...beat, t: i });
  const pair = s => [s.fk, s.fv];
  const value = s => s.fv;
  const grid = s => s.grid.g;
  const write = (s, u) => u < .18 ? value(s) : u < .87 ? s.motion.grid.g : grid(s);
  const retention = (s, u) => u < .04 ? value(s)
    : t ? s.motion.retentionPercent : s.motion.retentionGrids[1].g;
  const read = (s, u) => u < .56 ? s.fq : u < .97 ? s.out : s.O[t];

  const gaps = single.o.map((x, j) => Math.abs(x - m.o[j]));
  const j = gaps.indexOf(Math.max(...gaps));
  const result = step => `Output cell ${j + 1} ≈ ${number(step.o[j])}`;
  const mixed = (s, u) => v.mix(s, u).cells[j];
  const output = (s, u) => read(s, u).cells[j];

  return [
    chapter('Follow one value',
      `Both methods start with the same projections of ${v.word}. Mamba-2 applies SiLU to each one. B directs the write, x supplies the value and C reads the state.`,
      earlier(view('project', 'Query q, key k and value v', value)),
      earlier(view('project', 'Query C, key B and value x', value)),
      link(['v', 'SiLU(v)'], value, value, 'different')),

    ...(t ? [chapter('Where does the value go?',
      `Vanilla keeps the key and value at #${i + 1} together. Mamba-2 multiplies each number in x by the whole key B and scales the resulting grid by Δ.`,
      earlier(view('append', `Store the pair at #${i + 1}`, pair)),
      earlier(view('append', `Add Δ x Bᵀ with Δ ≈ ${number(first.dt, 2)}`, write)), 9300,
      link(['pair', 'grid'], pair, write, 'different'))] : []),

    chapter('How much survives?',
      t === 0 ? 'The first token scales an empty grid. Every cell stays zero. The first write comes after this step, so none of it has decayed yet.'
        : t === i + 1 ? `At ${tokenName(a.steps, t)}, Mamba-2 keeps ${fmtPct(m.a, 1)} of each cell. This is the first decay since write #${i + 1}, so that same fraction of the write remains.`
        : `At ${tokenName(a.steps, t)}, Mamba-2 keeps ${fmtPct(m.a, 1)} of each cell. Multiply the factors from #${i + 2} through #${n} to find how much of write #${i + 1} remains.`,
      earlier(hold(t ? 'append' : 'project', t ? `Value #${i + 1} stays intact` : 'First value ready to store', value)),
      view('decay', t ? `${fmtPct(kept, 1)} of write #${i + 1} remains` : 'The old state is zero', retention, 0, .84), 7400,
      link(t ? ['unchanged', 'decay'] : ['value', 'empty grid'], value, retention, 'different')),

    chapter(`Write position ${n}`,
      `Vanilla adds a fresh pair for ${tokenName(a.steps, t)}. Mamba-2 uses the same step Δ that set the decay to scale the new write, then adds it to the retained grid.`,
      view('append', `Add key and value #${n}`, pair),
      view('append', `Add Δ x Bᵀ with Δ ≈ ${number(m.dt, 2)}`, write), 9300,
      link(['append', 'add'], pair, write, 'different')),

    chapter('Where does the query look?',
      'Vanilla compares q with each stored key. Mamba-2 uses C to combine the columns of its fixed grid. It can read the whole state in one matrix multiplication.',
      view('score', `Score keys in a cache of ${memoryAt(a.spec, n)} numbers`, v.score),
      view('mix', `Read the same ${memoryAt(b.spec, n)} cells each time`, grid, 0, .44), 4300 + 510 * n,
      link(['key score', 'grid'], v.score, grid, 'different')),

    chapter(`How much does #${i + 1} contribute?`,
      'Softmax splits 100% across the values. Retention measures how much of a write survives. Multiply that fraction by the original Δ and the dot product of B with the current C.',
      view('softmax', `Value #${i + 1} gets ${v.percent}`, v.share),
      view('mix', `Multiplier on x at #${i + 1} ≈ ${number(factor)}`, read, .44, .60), 8500,
      link(['share', 'multiplier'], v.share, read, 'different')),

    chapter('Compare the outputs',
      'Vanilla returns a weighted average. Mamba-2 reads h C directly. Its multipliers can be negative and need not sum to one.',
      view('mix', result(single), mixed),
      view('mix', result(m), output, .60),
      link(`Output cell ${j + 1}`, mixed, output, gaps[j] === 0 ? 'same' : 'different')),
  ];
}
