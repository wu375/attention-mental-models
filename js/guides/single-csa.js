import { chapter, hold, link, tokenName, view } from './parts.js';
import { vanilla } from './vanilla.js';
import { compressed, poolSummary, range } from './compressed.js';
import { fmtPct } from '../scene.js';

// DeepSeek-V4 §2.3, equations 9–19. Replay the write that made this
// query's winning summary, even when a later pair has since closed.
export function singleCsa(a, b, t = a.steps.length - 1) {
  const c = compressed(b, t), block = c.chosen[0];
  const { index, pending, recent, read, sink, w } = c.step;
  const i = block ? block.start + 1 : 0;
  const v = vanilla(a, t, i), { n } = v;
  const write = beat => ({ ...beat, t: i });
  const pair = vanilla(a, i, i).cached, local = compressed(b, i).newest;
  const chapters = [
    chapter('Follow one position',
      `Vanilla stores a separate key and value for ${v.word}. In CSA’s recent window, one normalized vector serves as both key and value.`,
      write(view('append', `Keep both vectors at #${i + 1}`, pair)),
      write(view('append', `Add #${i + 1} to the window`, local)),
      link(['key + value', 'one KV'], pair, local, 'different')),
  ];

  if (block) {
    const { id, parts, end } = block, group = range(block);
    const count = c.blocks.length;
    const keys = s => parts.map(part => s.K[part.t]);
    const summary = s => s.bank[id].v;
    const pool = poolSummary(block);
    const rank = (s, u) => u < .19 + .64 * (id + .62) / count ? s.bank[id].key : s.bank[id].rank;
    const atEnd = beat => ({ ...beat, t: end });
    const reuse = id ? `CSA reuses tokens ${block.start + 1}–${block.start + 2} with new projections alongside the next pair.`
      : 'CSA writes its first summary when the first pair is complete.';
    chapters.push(
      chapter(`Compress tokens ${group}`,
        `${reuse} Each cell gets its own weighted mix of inputs. CSA then normalizes the vector.`,
        atEnd(hold('score', `Keep ${parts.length} individual keys`, keys, 0)),
        atEnd(view('compress', `Make one summary for ${group}`, pool)), 10500,
        link([`${parts.length} keys`, '1 summary'], keys, pool, 'different')),

      chapter('Which scores decide what to read?',
        `For ${tokenName(a.steps, t)}, Vanilla scores each key directly. CSA uses two small queries to rank completed summaries by their separate index keys.`,
        view('score', `Score all ${n} positions`, v.score),
        view('index', count === 1 ? 'Score the only index key' : `Rank ${count} summaries`, rank), 4500 + 530 * n,
        link(['attention', 'ranking'], v.score, rank, 'different')),
    );

    if (count > 1) {
      const scores = s => parts.map(part => s.wl[part.t]);
      const tied = index.scores.filter(score => score === index.scores[id]).length > 1;
      const reason = tied ? 'The top scores tie, so CSA chooses the earliest winner' : 'CSA chooses the highest scorer';
      chapters.push(chapter('Which summary wins?',
        `${reason}, tokens ${group}. The other summaries stay cached for later queries.`,
        hold('score', `Separate scores for ${group}`, scores),
        view('select', `Choose ${group} from ${count} summaries`, summary),
        link([`${parts.length} scores`, '1 winner'], scores, summary, 'different')));
    }
  } else {
    const waiting = s => s.poolInputs[0].v;
    chapters.push(chapter('What if the pair is incomplete?',
      'Vanilla can already read the first key. CSA holds the first input for compression and waits for a second token before writing a summary.',
      hold('score', 'One key ready to score', v.key, 0),
      view('compress', 'One of two inputs ready', waiting, 0, .75),
      link(['key', 'pending input'], v.key, waiting, 'different')));
  }

  const overlap = block && recent.find(item => item.t <= block.end);
  const j = overlap?.t ?? t, position = vanilla(a, t, j);
  const routes = s => overlap ? [s.bank[block.id].v, s.local[j].v] : s.local[j].v;
  const window = n === 1 ? 'Only token 1 is available. Both queries score it directly.'
    : `The last two tokens bypass ranking. ${overlap
      ? `Token ${j + 1} enters twice, on its own and inside summary ${range(block)}.`
      : `CSA’s main query scores tokens ${t} and ${n} alongside summary ${range(block)}.`}`;
  const share = fmtPct(w[0][0], 1);
  const target = block ? `Summary ${range(block)}` : 'Token 1';
  chapters.push(
    chapter('Score the recent window',
      pending.length && block ? `${window} Token ${n} still awaits a partner.` : window,
      hold('score', `One score for #${j + 1}`, position.chip),
      view('score', block ? 'Score one summary and two tokens' : 'Score the window alone', routes),
      link(overlap ? ['1 route', '2 routes'] : `Both read #${j + 1}`, position.chip, routes, overlap ? 'different' : 'same')),

    chapter('Where does the weight go?',
      `Vanilla divides 100% among its values. CSA’s softmax includes a learned sink that takes ${fmtPct(sink.weight, 1)} and contributes zero to the output.`,
      view('softmax', `#${i + 1} gets ${v.percent}`, v.share),
      view('softmax', `${target} gets ${share}`, c.withSink),
      link(block ? ['token', 'summary'] : 'Share at #1', v.share, c.share, 'different')),

    chapter('Follow the values into the output',
      block ? `Vanilla mixes all ${n} values individually. In CSA, ${v.word} contributes through summary ${range(block)}${i >= recent[0].t ? ' and the recent window' : ''}.`
        : 'Vanilla returns its only value. CSA uses a different value projection and scales the result by the weight left after the sink.',
      view('mix', n === 1 ? 'Return the value' : `Mix ${n} individual values`, v.mix),
      view('mix', block ? `Mix ${read.length} values` : 'Scale the window value', c.mix),
      link('Weighted outputs', v.mix, c.mix, 'compare')),
  );
  return chapters;
}
