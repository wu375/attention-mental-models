import { number, tokenName, chapter, hold, view, link } from './parts.js';
import { memoryAt } from '../model.js';
import { fmtPct } from '../scene.js';

// Universal Transformers §2.1, recurrence over depth. This attention-only
// example keeps all three histories. Geiping et al. §§6.1–6.2 also discuss
// sharing cache entries across passes as a separate memory-saving choice.
export function singleLoop(a, b, t = a.steps.length - 1) {
  const single = a.steps[t], loop = b.steps[t], n = t + 1;
  const token = tokenName(a.steps, t);
  // The moving vectors lose their background tint just before they land.
  const pair = (s, p) => p < .86 ? [s.fk.g, s.fv.g] : [s.K[t], s.V[t]];
  const feedback = r => (s, p) => {
    if (p < .07) return s.hidden[r].v;
    if (p < .46) return s.input;
    if (p < .74) return s.maps;
    if (r === 1 && p > .97) return s.banks.map(bank => bank.box);
    return pair(s, (p - .74) / .26);
  };
  const output = (s, p) => p > .88 ? s.O[t] : null;
  const done = () => hold('mix', 'One pass completes this token', output);

  // Track the same position through two reads, even when the peak moves.
  const w = single.w[0], i = w.indexOf(Math.max(...w));
  const share = step => `Position ${i + 1} gets ${fmtPct(step.w[0][i], 1)}`;
  const gaps = single.o.map((x, j) => Math.abs(x - loop.o[j]));
  const j = gaps.indexOf(Math.max(...gaps));
  const result = step => `Output cell ${j + 1} = ${number(step.o[j])}`;
  const cell = (s, p) => p > .88 ? s.O[t].cells[j] : null;

  const weight = s => s.wl[i];
  const firstShare = (s, u) => u < .32 ? s.K[i] : weight(s);
  const sameShare = w[i] === loop.passes[1].w[0][i];
  // Track the weighted copy in Scene.apply_mix until the sum appears.
  const launch = .36 + i * Math.min(.04, .16 / n);
  const mix = (s, u, dest) => u <= launch ? s.V[i] : u < .85 ? s.flyers[i] : dest;
  const finalCell = (s, u) => mix(s, u, s.O[t]).cells[j];

  return [
    chapter('Start with the same projections',
      `Both heads use the same matrices for ${token}. They make identical queries and store identical keys and values.`,
      view('append', 'Store one key and value', s => [s.fk, s.fv]),
      view('append', 'Store the pair in cache 1', pair),
      link(`Same key at #${n}`, s => s.fk, (s, u) => pair(s, u)[0], 'same')),

    chapter('Follow the same first read',
      `The same query meets the same keys. Watch both softmaxes give position ${i + 1} the same share.`,
      view('softmax', share(single), weight),
      view('softmax', share(loop.passes[0]), weight), 4600,
      link(`Same share at #${i + 1}`, firstShare, firstShare, 'same')),

    chapter('Compare the first results',
      'Both heads mix the same values with the same weights. Vanilla returns the result. The loop calls it h₁.',
      view('mix', 'Return the output', output),
      view('read', 'Keep h₁ for another pass', (s, p) => p > .88 ? s.hidden[0].v : null),
      link('Same first mix', (s, u) => mix(s, u, s.O[t]), (s, u) => mix(s, u, s.hidden[0].v), 'same')),

    chapter('Feed h₁ back into the same head',
      'Follow h₁ back through the same three matrices. Pass 2 makes a new query, key and value for the same token.',
      done(),
      view('loop2', 'Reuse the projection weights', feedback(0)), 9300,
      link('Vanilla mix = h₁', output, (s, u) => u < .07 ? s.hidden[0].v : s.input, 'same')),

    chapter('Read only the second cache',
      'Cache 1 stays intact. The new query scores only keys made on pass 2, including this token’s own key.',
      done(),
      view('attend2', `Read ${n} ${n === 1 ? 'key' : 'keys'} from pass 2`, s => s.fq), 4800 + 500 * n,
      link(`New key at #${n}`, s => s.K[t], s => s.K[t], 'different')),

    chapter('Follow one value into h₂',
      n === 1
        ? 'The only value gets 100% on both passes. Pass 2 made its value from h₁, so the result can still change.'
        : `Compare the weight at position ${i + 1}. Pass 2 mixes its own values to form h₂, the next input for this token.`,
      hold('mix', share(single), weight),
      view('read2', share(loop.passes[1]), (s, p) => p > .88 ? s.hidden[1].v : s.wl[i]),
      link(`${sameShare ? 'Same' : 'New'} share at #${i + 1}`, weight, weight, sameShare ? 'same' : 'different')),

    chapter('Count the cached numbers',
      'Pass 3 feeds h₂ through the same matrices. Here each pass keeps its own key and value per token, tripling cache storage.',
      hold('mix', `1 cache holds ${memoryAt(a.spec, n)} numbers`, s => s.box),
      view('loop3', `3 caches hold ${memoryAt(b.spec, n)} numbers`, feedback(1)), 9100,
      link(['1 cache', '3 caches'], s => s.box, s => s.banks.map(bank => bank.box), 'different')),

    chapter('Compare the final outputs',
      `Each method returns one vector for ${token}. The loop uses its third mix. Cell ${j + 1} shows the largest difference.`,
      hold('mix', result(single), cell),
      view('mix', result(loop), cell),
      link(`Output cell ${j + 1}`, cell, finalCell, gaps[j] === 0 ? 'same' : 'different')),
  ];
}
