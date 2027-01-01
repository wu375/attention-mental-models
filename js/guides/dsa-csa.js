import { chapter, hold, link, tokenName, view } from './parts.js';
import { compressed, poolSummary, range } from './compressed.js';
import { fmtPct, headPhase } from '../scene.js';

// DeepSeek-V3.2 §2.1 and V4 §2.3. Replay the write that made the winning
// summary, then return to the current token for both index scans.
export function dsaCsa(a, b, t = a.steps.length - 1) {
  const { selected, ranked, probes, w } = a.steps[t], n = t + 1;
  const c = compressed(b, t), block = c.chosen[0], count = c.blocks.length;
  const { index, pending, recent, sink } = c.step;
  const positions = selected.map(i => '#' + (i + 1)).join(' and ');
  const chapters = [];

  if (block) {
    const group = range(block), size = block.parts.length;
    const write = beat => ({ ...beat, t: block.end });
    const keys = s => block.parts.map(part => s.indexKeys[part.t]);
    const pool = poolSummary(block);
    const inputs = block.id ? 'CSA combines the new pair with the previous pair.' : 'CSA pools the first pair.';
    chapters.push(chapter('What can the index choose?',
      `DSA keeps a latent and an index key for each position. ${inputs} A separate compressor makes one index key from those same inputs.`,
      write(hold('index', `Keep ${size} keys for tokens ${group}`, keys, 0)),
      write(view('compress', `Build the summary for ${group}`, pool)), 10500,
      link([`${size} keys`, '1 summary'], keys, pool, 'different')));

    // Follow the active column until its score appears in each scene.
    const tokenRank = (s, u) => {
      const i = Math.max(0, Math.min(t, Math.floor((u - .19) * n / .75)));
      return u < .19 + .75 * (i + .81) / n ? s.indexKeys[i] : s.ranks[i].score;
    };
    const groupRank = (s, u) => {
      const i = Math.max(0, Math.min(count - 1, Math.floor((u - .19) * count / .64)));
      return u < .19 + .64 * (i + .62) / count ? s.bank[i].key : s.bank[i].rank;
    };
    const tail = pending.length ? ` Token ${n} still awaits a partner in CSA.` : '';
    chapters.push(chapter('Scan the index keys',
      `For ${tokenName(a.steps, t)}, both methods add two small heads’ contributions per key. DSA ranks positions and CSA ranks completed summaries.${tail}`,
      view('index', `Rank all ${n} positions`, tokenRank),
      view('index', count === 1 ? 'Score the only summary' : `Rank ${count} summaries`, groupRank), 4800 + 550 * n,
      link([`${n} keys`, count === 1 ? '1 key' : `${count} keys`], tokenRank, groupRank, 'different')));

    const dsaTie = n > 2 && probes[ranked[1]].score === probes[ranked[2]].score;
    const csaTie = index.scores.filter(x => x === index.scores[block.id]).length > 1;
    const tie = dsaTie || csaTie ? ' Earlier entries win ties.' : '';
    const latents = s => selected.map(i => s.C[i]);
    const winner = (s, u) => u < .45 ? s.bank[block.id].key : s.bank[block.id].v;
    chapters.push(chapter('Which entries qualify?',
      `DSA picks the two positions with the highest scores, ${positions}. CSA picks the top summary, covering tokens ${group}.${tie}`,
      view('select', `Select ${positions}`, latents),
      count === 1 ? hold('index', `Keep the only summary, ${group}`, winner)
        : view('select', `Choose ${group} from ${count} summaries`, winner),
      link(['2 tokens', '1 summary'], latents, winner, 'different')));
  } else {
    const entry = s => [s.fc, s.fik];
    const key = (s, u) => u < .8 ? s.indexKeys[0] : s.ranks[0].score;
    const waiting = s => s.poolInputs[0].v;
    chapters.push(
      chapter('Store the first token',
        'DSA stores a compact latent and a separate key for ranking. CSA keeps one vector in its recent window to use as both key and value.',
        view('append', 'Store the latent and index key', entry),
        view('append', 'Fill the first window slot', c.newest),
        link(['2 vectors', '1 vector'], entry, c.newest, 'different')),
      chapter('What can the index choose?',
        'DSA ranks its only position, which fits in the top two. CSA waits for a complete pair before making its first summary and index key.',
        view('index', 'Score the first index key', key),
        view('compress', 'Wait for the second input', waiting, 0, .75),
        link(['1 key', 'no key yet'], key, waiting, 'different')),
    );
  }

  // Pick a recent position with two paths if possible, otherwise show a
  // position the window rescues when it misses DSA’s shortlist.
  const overlap = block && recent.find(item => item.t >= block.start && item.t <= block.end);
  const j = overlap?.t ?? recent.find(item => !selected.includes(item.t))?.t ?? t;
  const kept = selected.includes(j);
  const rebuilt = (s, u) => !kept || u < .3 + j * Math.min(.08, .4 / n) ? s.C[j] : s.K[j];
  const routes = s => overlap ? [s.bank[block.id].v, s.local[j].v] : s.local[j].v;
  const route = overlap ? `Token ${j + 1} also contributes through summary ${range(block)}.`
    : block ? `Summary ${range(block)} covers earlier tokens.` : 'The first token is already available.';
  chapters.push(chapter('Which tokens bypass ranking?',
    `DSA ${kept ? 'rebuilds the key and value for' : 'skips'} #${j + 1}. CSA reads up to two recent tokens without ranking them. ${route}`,
    view('expand', kept ? `Rebuild #${j + 1} from its latent` : `Leave #${j + 1} in the cache`, rebuilt),
    hold('score', overlap ? `Read #${j + 1} two ways` : `Read #${j + 1} in the window`, routes, 0),
    link([kept ? '1 route' : 'skipped', overlap ? '2 routes' : 'window'], rebuilt, routes, 'different')));

  const i = selected[0];
  const scores = (s, u) => u < .1 + .83 * .68 / selected.length ? s.K[i] : s.chips.map(row => row[i]);
  const score = (s, u) => {
    const e = s._entry(c.step.read[0]);
    return u < .17 + .68 * .62 / c.step.read.length ? e.v : e.w;
  };
  const share = (s, u) => u < .61 ? s.chips[0][i] : s.amounts[i];
  const mix = (s, u) => u < headPhase(a.spec.H, 0).filled ? s.V[i] : s.O[t];
  chapters.push(
    chapter('Score the full keys',
      `The main scores start fresh. Here DSA’s four heads score rebuilt keys. CSA’s single head scores ${block ? 'the winning summary and both window entries' : 'the first window entry'}.`,
      view('score', `Four scores for #${i + 1}`, scores),
      view('score', block ? `One score for summary ${range(block)}` : 'One score for #1', score),
      link(['4 heads', '1 head'], scores, score, 'different')),
    chapter('Where does the weight go?',
      `Each DSA head gives its selected values 100% of the weight. CSA’s softmax also includes a learned sink that takes ${fmtPct(sink.weight, 1)} and returns zero.`,
      view('softmax', `Head 1 gives #${i + 1} ${fmtPct(w[0][i], 1)}`, share),
      view('softmax', `${fmtPct(1 - sink.weight, 1)} goes to values`, c.withSink),
      link(['no sink', 'sink'], share, c.withSink, 'different')),
    chapter('Follow the values into the output',
      `DSA stacks four weighted sums from ${positions}. CSA uses each key as its own value and ${block ? 'mixes the summary with the two window entries' : 'scales the only window entry'}.`,
      view('mix', 'Fill four output slices', mix),
      view('mix', block ? 'Mix three values' : 'Scale one value', c.mix),
      link(['4 sums', '1 sum'], mix, c.mix, 'different')),
  );
  return chapters;
}
