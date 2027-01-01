import { tokenName, chapter, hold, view } from './parts.js';
import { fmtPct, headPhase } from '../scene.js';

// DeepSeek-V3.2 §2.1, equations 1–2. The index decides eligibility once.
// Every main head then computes its own weights over the same shortlist.
export function mlaDsa(a, b, t = a.steps.length - 1) {
  const dense = a.steps[t], sparse = b.steps[t];
  const n = t + 1, { selected } = sparse, k = selected.length;
  const allFit = k === n;
  const positions = selected.map(i => i + 1).join(' and ');
  const prefix = n === 1 ? '1 position' : `all ${n} positions`;
  const name = i => tokenName(a.steps, i);

  // Pause while Scene._mixHeads has drawn the curves and filled head 2.
  const h = 1, { start: headStart, filled: pause } = headPhase(a.spec.H, h);
  const peak = step => step.w[h].indexOf(Math.max(...step.w[h]));
  const i = peak(dense), j = peak(sparse);
  const share = (step, pos) => view('mix', `${name(pos)} gets ${fmtPct(step.w[h][pos], 1)}`,
    s => s.chips[h][pos], headStart, pause);
  const tied = dense.w[h].filter(w => w === dense.w[h][i]).length > 1;
  const weights = allFit
    ? 'Each head turns the same scores into the same weights. Watch the orange curves match.'
    : tied
      ? 'Several positions tied for the most weight in head 2. DSA splits 100% among the shortlisted positions.'
      : selected.includes(i)
        ? `Head 2 still favors ${name(i)}. DSA divides the full 100% among the shortlisted positions.`
        : `DSA skipped ${name(i)}, the strongest match for head 2 in MLA. Follow the thickest orange curve in each view.`;
  const sameOutput = dense.o.every((x, r) => Math.abs(x - sparse.o[r]) < 1e-10);

  return [
    chapter('Start with the same query',
      `Both make the same main query q and compact latent c for ${name(t)}. DSA adds a small query and key for ranking.`,
      view('project', 'Main query and latent', s => [s.fq, s.fc]),
      view('project', 'Two extra projections in the middle', s => [s.fq, s.fc])),

    chapter('What goes into the cache?',
      'The latent stores the information used to rebuild keys and values. DSA keeps a small index key beside each latent.',
      view('append', 'Cache the latent', s => [s.fq, s.fc]),
      view('append', 'Cache the latent and index key', s => [s.fq, s.fc, s.fik])),

    chapter('Rank the candidates',
      'MLA can read every latent. DSA first runs a smaller query past every index key, including the new one.',
      hold('append', `Ready to read ${prefix}`, s => s.fc),
      view('index', `Score ${prefix} for selection`, s => s.fiq), 4800 + 550 * n),

    chapter('Choose one shortlist',
      allFit
        ? `The shortlist has room for ${b.spec.topK} positions, so every entry qualifies for this read.`
        : `DSA picks positions ${positions} for all ${b.spec.H} heads. The skipped latents stay in the cache for later queries.`,
      hold('append', `Read ${prefix}`, s => s.C.slice(0, n)),
      view('select', allFit ? 'Every position fits' : `Select ${k} of ${n} positions`,
        (s, p) => p > .57 ? selected.map(r => s.C[r]) : null)),

    chapter('Rebuild keys and values',
      allFit
        ? 'The same latents open into the same dashed key and value columns in both views.'
        : 'Look for gaps in the dashed columns. DSA rebuilds keys and values only where a latent made the shortlist.',
      view('expand', `Expand ${prefix}`, null),
      view('expand', `Expand ${k === 1 ? 'position' : 'positions'} ${positions}`, null)),

    chapter('Score the keys',
      'Now follow the main query. Each head scores the keys it can see. The index scores have already done their job.',
      view('score', `Compare with ${n} ${n === 1 ? 'key' : 'keys'}`, s => s.fq),
      view('score', `Compare with ${k} ${k === 1 ? 'key' : 'keys'}`, s => s.fq), 4300 + 510 * n),

    chapter('Turn scores into weights',
      allFit ? 'Each row represents a head. Its orange weights add up to 100% in both panels.'
        : 'Each head divides 100% among the positions it scored. DSA leaves the other positions empty.',
      view('softmax', `Share across ${prefix}`, null),
      view('softmax', allFit ? `Share across ${prefix}` : `Share across ${k} of ${n} positions`, null), 4900),

    chapter('Follow head 2', weights, share(dense, i), share(sparse, j), 6700),

    chapter('Compare the outputs',
      sameOutput
        ? allFit
          ? 'Every head mixed the same values with the same weights, so the output vectors match.'
          : 'The shortlist changed which positions contributed, but their weighted sums give the same output here.'
        : 'Each head fills one slice of the output. The shortlist changed the mix of values, so the two outputs differ.',
      view('mix', `Mix values from ${prefix}`, s => s.O[t], pause),
      view('mix', allFit ? `Mix values from ${prefix}` : `Mix values from ${k} of ${n} positions`, s => s.O[t], pause)),
  ];
}
