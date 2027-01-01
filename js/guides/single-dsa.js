import { chapter, hold, link, tokenName, view } from './parts.js';
import { vanilla } from './vanilla.js';
import { fmtPct, headPhase } from '../scene.js';

// DeepSeek-V3.2 §2.1, equations 1–2. Follow the same position through
// both scans, then use a selected position to show the full read.
export function singleDsa(a, b, t = a.steps.length - 1) {
  const v = vanilla(a, t), { i, n } = v;
  const { probes, ranked, selected, w } = b.steps[t], k = selected.length;
  const write = beat => ({ ...beat, t: i });
  const pair = s => [s.fk, s.fv];
  const entry = s => [s.fc, s.fik];
  // Track the column shown in the indexer's live arithmetic. Both scans
  // end at .94, with each Vanilla score ready before its index score.
  const scan = u => Math.max(0, Math.min(t, Math.floor((u - .2) * n / .74)));
  const attention = (s, u) => {
    const r = scan(u);
    return u < .2 + .74 * (r + .62) / n ? s.K[r] : s.wl[r];
  };
  const rank = (s, u) => {
    const r = scan(u);
    return u < .19 + .75 * (r + .81) / n ? s.indexKeys[r] : s.ranks[r].score;
  };
  const positions = selected.map(r => '#' + (r + 1)).join(' and ');
  const tied = k < n && probes[ranked[k - 1]].score === probes[ranked[k]].score;
  const rule = tied ? 'Earlier positions win ties for the top two.' : 'The two highest index scores win.';
  // Of the entries DSA skips, show the one Vanilla weights most.
  const dense = a.steps[t].w[0];
  const [slot = i] = ranked.slice(k).sort((x, y) => dense[y] - dense[x]);
  const cached = s => s.C[slot];
  const scored = s => s.wl[slot];

  const j = selected.includes(i) ? i : ranked[0];
  const read = vanilla(a, t, j);
  const rebuilt = (s, u) => u < .30 + j * Math.min(.08, .4 / n) ? s.C[j] : s.K[j];
  const chips = s => s.chips.map(row => row[j]);
  const score = (s, u) => u < .1 + .83 * (selected.indexOf(j) + .68) / k ? s.K[j] : chips(s);
  const share = (s, u) => u < .61 ? s.chips[0][j] : s.amounts[j];
  const [first, second] = ranked;
  const weights = k === 1 ? 'With only one position, softmax gives it 100% in every head.'
    : w[0][first] === w[0][second] ? 'The two main scores tie in DSA’s first head, so each value gets 50%.'
      : probes[first].score > probes[second].score && w[0][first] < w[0][second]
        ? `DSA’s index ranks #${first + 1} first, but head 1 gives #${second + 1} more weight. Only the main scores enter softmax.`
        : 'Vanilla divides 100% across all positions. Each DSA head divides its own 100% across the shortlist using its main scores.';
  const mix = (s, u) => u < headPhase(b.spec.H, 0).filled ? s.V[j] : s.O[t];

  return [
    chapter('What stays in memory?',
      `Follow ${v.word}. Vanilla stores a key and value. DSA stores a compact vector called a latent and a separate key for ranking.`,
      write(view('append', 'Keep the full key and value', pair)),
      write(view('append', 'Keep the latent and index key', entry)),
      link(['k and v', 'c and kᵢ'], pair, entry, 'different')),

    chapter('Scan every position',
      `For ${tokenName(a.steps, t)}, Vanilla scores every key for attention. DSA adds two small heads’ scores for each index key to rank all positions.`,
      view('score', 'Scores for the weighted mix', attention),
      view('index', 'Scores for the shortlist', rank), 4800 + 550 * n,
      link(['attention', 'ranking'], attention, rank, 'different')),

    chapter('Who gets a full read?',
      k === n ? 'The shortlist has room for two positions. Every position so far qualifies for the main read.'
        : `${rule} DSA reads ${positions}. Vanilla gives ${tokenName(a.steps, slot)} ${fmtPct(dense[slot], 1)}. DSA skips it but keeps it cached.`,
      hold('score', `Include #${slot + 1} in the mix`, scored),
      view('select', k === n ? 'Every entry fits' : `Skip #${slot + 1} for this read`, cached),
      link(k === n ? `Both read #${slot + 1}` : `DSA skips #${slot + 1}`, scored, cached, k === n ? 'same' : 'different')),

    chapter('Find the full key',
      `Look at ${read.word}. Vanilla already has its key and value. DSA rebuilds them from the latent only at selected positions.`,
      hold('score', `Stored key at #${j + 1}`, read.key),
      view('expand', `Rebuild keys and values at ${positions}`, rebuilt),
      link(['stored', 'rebuilt'], read.key, rebuilt, 'different')),

    chapter('Score the shortlist',
      'DSA’s four main heads share the shortlist. Each scores the rebuilt keys with its own query. Vanilla uses different projections, so its scores can differ.',
      hold('score', `One score at #${j + 1}`, read.chip),
      view('score', `Four main scores at #${j + 1}`, score),
      link(['1 score', '4 scores'], read.chip, score, 'different')),

    chapter('Turn scores into weights', weights,
      view('softmax', `#${j + 1} gets ${read.percent}`, read.share),
      view('softmax', `Head 1 gives #${j + 1} ${fmtPct(w[0][j], 1)}`, share),
      link(`Share at #${j + 1}`, read.share, share, read.weight === w[0][j] ? 'same' : 'different')),

    chapter('Mix the values',
      k === n ? 'Vanilla forms one weighted sum. DSA’s four heads each mix their own value slices and stack the results into one output.'
        : `Vanilla mixes all ${n} values. Only ${positions} contribute to DSA’s output, even though its index checked all ${n} positions.`,
      view('mix', 'One weighted sum', v.mix),
      view('mix', 'Four slices of one output', mix),
      link(['1 sum', '4 sums'], v.mix, mix, 'different')),
  ];
}
