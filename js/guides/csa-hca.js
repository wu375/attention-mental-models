import { chapter, hold, view, link } from './parts.js';
import { fmtPct } from '../scene.js';

// DeepSeek-V4 §2.3, equations 9–27. The demo writes every 2 or 3 tokens
// and picks one CSA summary. Only complete groups appear in the read.
export function csaHca(a, b, t = a.steps.length - 1) {
  const c = a.steps[t], h = b.steps[t];
  const n = c.blocks.length;
  const range = block => `${block.start + 1}–${block.end + 1}`;
  const summaries = step => step.read.filter(item => item.id != null);
  const ranges = step => summaries(step).map(range).join(', ');
  const recent = c.recent.map(item => item.t + 1).join(' and ');
  const window = t ? `tokens ${recent}` : 'token 1';
  const append = () => view('append', `Keep ${window}`, (s, p) =>
    p < .86 ? s.fk : s.steps[t].recent.map(item => s.local[item.t].v));

  const compress = ({ steps, spec }) => {
    const { write, pending } = steps[t];
    if (!write) return view('compress', `Next group has ${pending.length} of ${spec.stride} tokens`,
      (s, p) => p > .28 && p < .8 ? s.poolLabel : null);
    const reuse = write.parts.filter(part => part.previous);
    const label = reuse.length ? `Reuse ${reuse[0].t + 1}–${reuse.at(-1).t + 1} to form ${range(write)}`
      : `Combine tokens ${range(write)}`;
    return view('compress', label, (s, p) => p > .94 ? s.bank[write.id].v : null);
  };
  const all = () => hold('compress', h.blocks.length ? `Use every summary (${ranges(h)})` : 'Window only',
    s => h.blocks.length ? h.blocks.map(block => s.bank[block.id].v) : s.windowBox);
  const score = step => view('score', ranges(step) ? `${ranges(step)} plus ${window}` : `Score ${window}`, s => s.fq);
  const sink = step => view('softmax', `${fmtPct(step.sink.weight)} goes to the sink`,
    (s, p) => p >= .6 ? s.sink : null);
  const mix = step => view('mix', step.read.length === 1 ? 'Use one value' : `Mix ${step.read.length} values`,
    (s, p) => p > .85 ? s.O[t] : null);

  // Follow this token into a summary if the group closes. Otherwise its
  // window slot is still visible when the compressor closes.
  const newest = (s, u) => u < .86 ? s.fk : s.local[t].v;
  const group = ({ write, pending }) => (s, u) => {
    if (!write) return u < .88 ? s.poolInputs[pending.length - 1].v : s.local[t].v;
    if (u < .36) return s.poolInputs[write.parts.length - 1].v;
    return u < .90 ? s.pooled : s.bank[write.id].v;
  };
  const groupLabel = c.write && h.write ? `Both compress #${t + 1}`
    : c.write ? 'Only CSA writes' : h.write ? 'Only HCA writes' : 'Both groups wait';
  // The last score in both scans belongs to the same uncompressed token.
  const localScore = (s, u) => u < .85 ? s.local[t].v : s.local[t].w;
  const sinkShare = s => s.sinkWeight;
  const sameSink = c.sink.weight === h.sink.weight;
  const sameOutput = c.o.every((x, i) => Math.abs(x - h.o[i]) < 1e-10);
  const output = (s, u) => {
    if (u > .85) return s.O[t];
    const first = s._entry(s.steps[t].read[0]);
    return u < .36 ? first.v : first.flyer;
  };

  const chapters = [
    chapter('Keep the same recent window',
      'Both methods keep up to two tokens here, including the current one. Each gets its own key and value in a single vector.',
      append(), append(),
      link(`Same KV at #${t + 1}`, newest, newest, 'same')),

    chapter('Which groups are complete?',
      'Here CSA writes every two tokens and reuses the previous pair when available. HCA uses groups of three with no overlap.',
      compress(a), compress(b), c.write || h.write ? 10500 : 5200,
      link(groupLabel, group(c), group(h), !!c.write !== !!h.write ? 'different' : 'compare')),
  ];

  if (n) {
    chapters.push(chapter('Check the index keys',
      'Two small queries score each index key so CSA can pick one summary here. HCA reads every summary without ranking them.',
      view('index', n === 1 ? 'Score the only index key' : `Rank ${n} summaries`, null),
      all(), 4500 + 800 * n,
      link('Only CSA ranks', s => s.bank[0].key,
        s => h.blocks.length ? s.bank[0].v : s.local[0].v, 'different')));
  }
  if (n > 1) {
    const tied = c.index.scores.filter(x => x === c.index.scores[c.index.selected[0]]).length > 1;
    chapters.push(chapter('Which summaries qualify?',
      tied
        ? `CSA breaks a tie by choosing the earliest top scorer, tokens ${ranges(c)}. The other summaries stay cached.`
        : `CSA picks the summary of tokens ${ranges(c)} for this query. The dimmed summaries stay available for later queries.`,
      view('select', `Choose ${ranges(c)} from ${n} summaries`, (s, p) => p > .57 ? s.bank[c.index.selected[0]].v : null),
      all(),
      link(`CSA 1/${n}, HCA ${h.blocks.length}/${h.blocks.length}`,
        s => s.bank[c.index.selected[0]].v, s => h.blocks.map(block => s.bank[block.id].v), 'different')));
  }

  // A token can reach the output through a summary and through the window.
  const overlap = step => step.recent.find(item => summaries(step).some(block =>
    block.start <= item.t && item.t <= block.end));
  const hToken = overlap(h), shared = hToken || overlap(c);
  const example = shared ? `${hToken ? 'HCA' : 'CSA'} reads token ${shared.t + 1} both ways.` : '';
  chapters.push(
    chapter('Follow the main query',
      !n ? 'Neither group is complete. Each query can score only the first token in the window.'
        : `The query scores each summary it can read and each token in the window. ${example}`.trim(),
      score(c), score(h), 4400 + 620 * Math.max(c.read.length, h.read.length),
      link(`Same score at #${t + 1}`, localScore, localScore, 'same')),

    chapter('How much weight reaches the values?',
      'One softmax shares the weight across the scored entries and a learned sink. The sink takes a share and returns zero.',
      sink(c), sink(h),
      link(sameSink ? 'Same sink share' : 'Sink shares', sinkShare, sinkShare, sameSink ? 'same' : 'compare')),

    chapter('Trace the values to the output',
      n ? 'Each key the main query scored now supplies a value. Follow the orange curves into the weighted sum.'
        : 'Both methods use the same single value with the same weight. Their first outputs match.',
      mix(c), mix(h),
      link(sameOutput ? 'Outputs match' : 'Outputs differ', output, output, sameOutput ? 'same' : 'different')),
  );
  return chapters;
}
