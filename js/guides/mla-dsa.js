import { tokenName, chapter, hold, view, link } from './parts.js';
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

  // The held append frame still shows the moving latent in the newest slot.
  const cached = (s, r) => r === t ? s.fc : s.C[r];
  const query = (s, u) => u < .62 ? s.xcopies[0] : s.fq;
  // Trace the strongest omitted position for head 2, then follow its strongest
  // surviving position from latent to key to score to normalized weight.
  const skipped = dense.w[h].reduce((best, w, r) =>
    !selected.includes(r) && (best == null || w > dense.w[h][best]) ? r : best, null);
  const slot = skipped ?? j;
  const key = (s, u) => u < .3 + j * Math.min(.08, .4 / n) ? s.C[j] : s.K[j];
  // The two scans visit this column at different times. Wait for both chips.
  const scored = Math.max(.2 + .74 * (j + .62) / n, .1 + .83 * (selected.indexOf(j) + .68) / k);
  const score = (s, u) => u < scored ? s.K[j] : s.chips[h][j];
  const weight = s => s.chips[h][j];
  const sameShare = dense.w[h][j] === sparse.w[h][j];
  const peakLabel = i !== j ? `MLA #${i + 1}, DSA #${j + 1}`
    : tied ? `#${i + 1} tied in MLA` : `Both favor #${i + 1}`;

  return [
    chapter('Start with the same query',
      `Both make the same main query q and compact latent c for ${name(t)}. DSA adds a small query and key for ranking.`,
      view('project', 'Main query and latent', s => [s.fq, s.fc]),
      view('project', 'Two extra projections in the middle', s => [s.fq, s.fc]),
      link('Same main query', query, query, 'same')),

    chapter('What goes into the cache?',
      'The latent stores the information used to rebuild keys and values. DSA keeps a small index key beside each latent.',
      view('append', 'Cache the latent', s => [s.fq, s.fc]),
      view('append', 'Cache the latent and index key', s => [s.fq, s.fc, s.fik]),
      link(`Same latent at #${n}`, s => s.fc, s => s.fc, 'same')),

    chapter('Rank the candidates',
      'MLA can read every latent. DSA first runs a smaller query past every index key, including the new one.',
      hold('append', `Ready to read ${prefix}`, s => s.fc),
      view('index', `Score ${prefix} for selection`, s => s.fiq), 4800 + 550 * n,
      link(`DSA ranks #${n}`, s => s.fc, s => s.indexKeys[t], 'different')),

    chapter('Choose one shortlist',
      allFit
        ? `The shortlist has room for ${b.spec.topK} positions, so every entry qualifies for this read.`
        : `DSA picks positions ${positions} for all ${b.spec.H} heads. The skipped latents stay in the cache for later queries.`,
      hold('append', `Read ${prefix}`, s => s.C.slice(0, t).concat(s.fc)),
      view('select', allFit ? 'Every position fits' : `Select ${k} of ${n} positions`,
        (s, p) => p > .57 ? selected.map(r => s.C[r]) : null),
      link(allFit ? `Both read #${slot + 1}` : `DSA skips #${slot + 1}`,
        s => cached(s, slot), s => s.C[slot], allFit ? 'same' : 'different')),

    chapter('Rebuild keys and values',
      allFit
        ? 'The same latents open into the same dashed key and value columns in both views.'
        : 'Look for gaps in the dashed columns. DSA rebuilds keys and values only where a latent made the shortlist.',
      view('expand', `Expand ${prefix}`, null),
      view('expand', `Expand ${k === 1 ? 'position' : 'positions'} ${positions}`, null),
      link(`Same key at #${j + 1}`, key, key, 'same')),

    chapter('Score the keys',
      'Now follow the main query. Each head scores the keys it can see. The index scores have already done their job.',
      view('score', `Compare with ${n} ${n === 1 ? 'key' : 'keys'}`, s => s.fq),
      view('score', `Compare with ${k} ${k === 1 ? 'key' : 'keys'}`, s => s.fq), 4300 + 510 * n,
      link(`Same score at #${j + 1}`, score, score, 'same')),

    chapter('Turn scores into weights',
      allFit ? 'Each row represents a head. Its orange weights add up to 100% in both panels.'
        : 'Each head divides 100% among the positions it scored. DSA leaves the other positions empty.',
      view('softmax', `Share across ${prefix}`, null),
      view('softmax', allFit ? `Share across ${prefix}` : `Share across ${k} of ${n} positions`, null), 4900,
      link(sameShare ? `Same share at #${j + 1}` : `#${j + 1} gains weight`,
        weight, weight, sameShare ? 'same' : 'different')),

    chapter('Follow head 2', weights, share(dense, i), share(sparse, j), 6700,
      link(peakLabel, s => s.chips[h][i], weight, allFit ? 'same' : i === j ? 'compare' : 'different')),

    chapter('Compare the outputs',
      sameOutput
        ? allFit
          ? 'Every head mixed the same values with the same weights, so the output vectors match.'
          : 'The shortlist changed which positions contributed, but their weighted sums give the same output here.'
        : 'Each head fills one slice of the output. The shortlist changed the mix of values, so the two outputs differ.',
      view('mix', `Mix values from ${prefix}`, s => s.O[t], pause),
      view('mix', allFit ? `Mix values from ${prefix}` : `Mix values from ${k} of ${n} positions`, s => s.O[t], pause),
      link(sameOutput ? 'Outputs match' : 'Outputs differ', s => s.O[t], s => s.O[t],
        sameOutput ? 'same' : 'different')),
  ];
}
