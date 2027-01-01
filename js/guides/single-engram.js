import { chapter, hold, link, number, tokenName, view } from './parts.js';
import { vanilla } from './vanilla.js';
import { fmtPct } from '../scene.js';
import { earlierPhrase } from './engram.js';

// Cheng et al., equations 1–4. The Engram scene stops at the residual
// before attention and omits the paper's short causal convolution.
export function singleEngram(a, b, t = a.steps.length - 1) {
  const e = b.steps[t], { i: prior, size } = earlierPhrase(b.steps, t);
  const i = size ? prior : t;
  const v = vanilla(a, t, i);
  const repeat = size
    ? `The ${size === 3 ? 'triple' : 'pair'} ending at #${i + 1} repeats. Engram selects ${size === 3 ? 'all four' : 'the first two'} rows again. Vanilla keeps separate entries for #${i + 1} and #${t + 1}.`
    : 'Engram copies two numbers from each fixed table. Try “the cat sat then the cat sat” to see the same four rows selected twice.';
  const pass = size === 3
    ? `Gate #${i + 1} ${fmtPct(b.steps[i].gate, 1)} → #${t + 1} ${fmtPct(e.gate, 1)}`
    : `Pass ${fmtPct(e.gate, 1)} of v`;
  const query = s => s.fq;
  const context = (s, u) => u < .20 ? s.tokens[t] : s.h;
  const id = s => s.numbers[2].g;
  const row = (s, u) => u < .22 ? s.guideRows[0].name : s.heads[0].mark;
  const value = (s, u) => u < .32 ? s.heads[0].mark : u < .81 ? s.e : s.v;
  const match = (s, u) => u < .22 ? s.k : u < .54 ? s.sweep : s.score;
  const gate = (s, u) => u < .65 ? s.score : s.gauge;
  const residual = (s, u) => u < .48 ? s.gated : u < .97 ? s.result : s.O[t];

  return [
    chapter('Where does Engram fit?',
      `Follow ${tokenName(a.steps, t)}. Vanilla makes a query for attention. Engram adds a lookup before attention, using the token ID and its context h.`,
      view('project', 'Make the query q', query),
      view('project', 'Separate the ID and context h', (s, u) => u < .34 ? context(s, u) : [id(s), s.h]),
      link(['query q', 'context h'], query, context, 'different')),

    chapter('Build two short phrases',
      'Vanilla caches a key and value for each position. Engram pairs the current ID with the previous one, then adds one older ID to form a triple.',
      view('append', `Store the pair at #${t + 1}`, vanilla(a, t, t).cached),
      view('append', t < 2 ? 'Pad missing IDs with zeros' : 'Use the last 2 and 3 IDs',
        (s, u) => u < .6 ? id(s) : s.numbers.map(item => item.g)),
      link(['key', 'token ID'], s => s.fk, id, 'different')),

    chapter('How does a phrase find a row?',
      `Engram hashes each phrase twice. The pair gives ${e.pair}. Dividing by ${b.spec.tableSizes[0]} leaves remainder ${e.addresses[0]}, the first table’s row number.`,
      hold('score', `Keep the key at #${i + 1}`, v.key, 0),
      view('hash', `Rows ${e.addresses.join(', ')}`, (s, u) => u < .85 ? row(s, u) : s.heads.map(head => head.mark)), 8000,
      link(['position', 'hash row'], v.key, row, 'different')),

    chapter('Where does the value come from?', repeat,
      hold('score', `Cached value at #${i + 1}`, v.value, 0),
      view('read', 'Project the joined rows into k, v', value), 7400,
      link(['cached', 'from rows'], v.value, value, 'different')),

    chapter('What does context match?',
      'Vanilla scores every cached key against q. Engram compares h with just the retrieved key, normalizing both vectors before the scaled dot product.',
      view('score', `Score at #${i + 1} = ${number(a.steps[t].scores[0][i], 2)}`, v.score),
      view('gate', `Match = ${number(e.score, 2)}`, match, 0, .59), 5400 + 450 * v.n,
      link(['q with k', 'h with k'], v.score, match, 'different')),

    chapter('A share or a gate?',
      'Vanilla’s softmax divides 100% among the cached values. Engram applies a sigmoid to one match. That gate scales every component of the retrieved value.',
      view('softmax', `#${i + 1} gets ${v.percent}`, v.share),
      view('gate', pass, gate, .59),
      link(['softmax', 'sigmoid'], v.share, gate, 'different')),

    chapter('What reaches attention?',
      'Vanilla finishes attention by summing weighted values. Here Engram adds the gated value to h. The model still runs attention on the updated state.',
      view('mix', v.n === 1 ? 'Return the only value' : `Mix ${v.n} cached values`, v.mix),
      view('mix', 'Add h + αv before attention', residual),
      link(['mix', 'h + αv'], v.mix, residual, 'different')),
  ];
}
