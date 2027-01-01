import { chapter, hold, link, tokenName, view } from './parts.js';
import { vanilla } from './vanilla.js';
import { compressed, poolSummary, range } from './compressed.js';
import { fmtPct } from '../scene.js';

// DeepSeek-V4 §2.3, equations 20–27. Replay the first group, then
// split the current query's scan where it moves from summaries to tokens.
export function singleHca(a, b, t = a.steps.length - 1) {
  const c = compressed(b, t), first = c.blocks[0], count = c.blocks.length;
  const { pending, recent, read, sink, w } = c.step;
  const v = vanilla(a, t, first ? 1 : 0), { i, n } = v;
  const at = (t, beat) => ({ ...beat, t });
  const pair = vanilla(a, i, i).cached, local = compressed(b, i).newest;
  const windowStart = count ? .17 + .68 * count / read.length : 0;
  const chapters = [
    chapter('What does one token add?',
      `Follow ${v.word}. Vanilla stores a separate key and value. HCA keeps one normalized vector in the recent window and uses it for both jobs.`,
      at(i, view('append', `Store two vectors for #${i + 1}`, pair)),
      at(i, view('append', `Add #${i + 1} to the window`, local)),
      link(['key + value', 'one KV'], pair, local, 'different')),
  ];

  if (first) {
    const keys = s => first.parts.map(part => s.K[part.t]);
    const pool = poolSummary(first);
    const scores = (s, u) => c.blocks.map(({ id }) =>
      u < .17 + .68 * (id + .62) / read.length ? s.bank[id].v : s.bank[id].w);
    chapters.push(
      chapter('Three tokens make one summary',
        'Here HCA groups tokens in threes. For each cell, a softmax gives the three projected inputs their own weights. HCA then normalizes the resulting vector.',
        at(first.end, hold('score', 'Keep three separate keys', keys, 0)),
        at(first.end, view('compress', `Combine tokens ${range(first)}`, pool)), 10500,
        link(['3 keys', '1 summary'], keys, pool, 'different')),

      chapter('Read every completed group',
        `For ${tokenName(a.steps, t)}, Vanilla scores every token. HCA gives each completed group one score. Groups share no tokens and need no ranking step.`,
        view('score', `Score all ${n} positions`, v.score),
        view('score', count === 1 ? 'Score the first summary' : `Score all ${count} summaries`, scores, 0, windowStart),
        4500 + 530 * n,
        link(['#2', `group ${range(first)}`], v.score, (s, u) => scores(s, u)[0], 'different')),
    );
  } else {
    const keys = s => pending.map(j => s.K[j]);
    const inputs = s => pending.map((_, j) => s.poolInputs[j].v);
    chapters.push(chapter('When is a summary ready?',
      'Vanilla can already score each key. HCA waits for three inputs here before writing a summary. The recent window keeps each token available meanwhile.',
      hold('score', n === 1 ? 'One key ready' : 'Two keys ready', keys, 0),
      view('compress', `${n} of 3 inputs ready`, inputs, 0, .75),
      link(['keys', 'pending inputs'], keys, inputs, 'different')));
  }

  const last = c.blocks.at(-1);
  const overlap = last && recent.find(item => item.t <= last.end);
  const j = overlap?.t ?? t, position = vanilla(a, t, j);
  const routes = s => overlap ? [s.bank[last.id].v, s.local[j].v] : s.local[j].v;
  const window = overlap
    ? `HCA also scores the last two tokens individually. Token #${j + 1} appears twice, inside summary ${range(last)} and on its own. Vanilla scores it once.`
    : first ? `Tokens #${t} and #${n} are waiting for a third input. Both get individual scores in the window, outside any completed summary.`
      : 'With no summary yet, HCA scores only the recent window. Both queries visit each position using their own projections.';
  const target = first ? `Summary ${range(first)}` : 'Token 1';
  chapters.push(
    chapter('Check the recent window', window,
      first ? hold('score', `One score for #${j + 1}`, position.chip)
        : view('score', n === 1 ? 'Score one key' : 'Score both keys', position.score),
      view('score', n === 1 ? 'Score token 1' : `Score tokens ${t} and ${n}`, routes, windowStart),
      link(overlap ? ['1 route', '2 routes'] : `Both read #${j + 1}`, position.score, routes, overlap ? 'different' : 'same')),

    chapter('Divide the attention weight',
      `Vanilla shares 100% among its values. HCA includes a learned sink in the same softmax as the cache entries. It takes ${fmtPct(sink.weight, 1)} and returns zero.`,
      view('softmax', `#${i + 1} gets ${v.percent}`, v.share),
      view('softmax', `${target} gets ${fmtPct(w[0][0], 1)}`, c.withSink),
      link(first ? ['token', 'summary'] : 'Share at #1', v.share, c.share, 'compare')),

    chapter('Follow the values into the output',
      first ? `Vanilla mixes ${n} individual values. In HCA, ${v.word} contributes through summary ${range(first)}${i >= recent[0].t ? ' and the recent window' : ' alone'}.`
        : 'Vanilla mixes its own value projections. HCA reuses each window key as its value and scales it by its share of the weight.',
      view('mix', n === 1 ? 'Return the only value' : `Mix ${n} individual values`, v.mix),
      view('mix', n === 1 ? 'Scale the window value' : `Mix ${read.length} values`, c.mix),
      link('Weighted outputs', v.mix, c.mix, 'compare')),
  );
  return chapters;
}
