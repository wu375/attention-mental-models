// The scripts are pure functions of the model steps. Exercise every possible
// selected prefix, including ties, unfinished groups and a single token.
import assert from 'node:assert/strict';
import { compute, makeWeights, variant } from '../js/model.js';
import { BEAT_ORDER, locate } from '../js/timeline.js';
import { chapterStop, resultTime } from '../js/guide-player.js';
import { dot } from '../js/math.js';
import { fmtPct } from '../js/scene.js';
import { number } from '../js/guides/parts.js';
import { guides, guideFor, partners, guideTimeline } from '../js/guides/index.js';

const expected = ['mla,dsa', 'mamba2,gdn', 'csa,hca', 'single,loop', 'gdn,titans',
  'mha,mqa', 'mqa,mla', 'lstm,ntm', 'cmm,pctm', 'engram,titans',
  'single,mha', 'single,linear', 'single,mamba2', 'single,gdn', 'single,dsa',
  'single,csa', 'single,hca', 'single,engram', 'mha,mla', 'dsa,csa'];
assert.deepEqual(guides.map(g => g.ids.join(',')).sort(), expected.sort());
assert.equal(guideFor('mla', 'mla'), undefined);
assert.equal(guideFor('mla', 'loop'), undefined);
assert.deepEqual(partners('trellis'), []);
assert.equal(partners('single').length, 9);

assert.equal(guideFor('gdn', 'mamba2').defaultToken('the cat sat on the mat'.split(' ')), 4);
assert.equal(guideFor('single', 'gdn').defaultToken('the cat sat on the mat'.split(' ')), 4);
const phraseToken = guideFor('titans', 'engram').defaultToken;
assert.equal(guideFor('single', 'engram').defaultToken, phraseToken);
assert.equal(phraseToken('one two three'.split(' ')), 2);
assert.equal(phraseToken('the cat sat then the cat sat again'.split(' ')), 6);
assert.equal(phraseToken('a b c b c d'.split(' ')), 4);
assert.equal(phraseToken('a café then a cafe again'.split(' ')), 4);
assert.equal(number(-1e-7), '−1.0e−7');
assert.equal(number(0), '0.000');

function scenes(ids, sentence) {
  const words = sentence.split(' ');
  return ids.map(id => {
    const spec = variant(id);
    assert.equal(spec.id, id);
    return { spec, steps: compute(words, spec, makeWeights(spec)), T: words.length };
  });
}

const example = 'the cat sat on the mat';

// A linked summary must point back to every contributing position,
// including the previous pair reused by the CSA compressor.
for (const id of ['csa', 'hca']) {
  const pair = scenes(['single', id], example);
  const group = pair[1].steps.at(-1).read[0];
  const { segs } = guideTimeline(guideFor('single', id), pair, 5);
  const { connection, views } = segs.find(s => s.views[1].beat === 'compress');
  const K = pair[0].steps.map((_, i) => i);
  const bank = [0, 1, 2].map(v => ({ v }));
  assert.equal(views[1].t, group.end);
  assert.deepEqual(connection.pick[0]({ K }, views[0].to), group.parts.map(p => p.t));
  assert.equal(connection.pick[1]({ bank }, views[1].to), group.id);
}

// Rebuild the displayed contribution of the second word directly from
// the prefix. Only the linear attention weights are normalized here.
for (const id of ['linear', 'mamba2']) {
  const pair = scenes(['single', id], example);
  const steps = pair[1].steps;
  const q = steps.at(-1).q;
  const { segs } = guideTimeline(guideFor('single', id), pair, steps.length - 1);
  assert.equal(segs[0].views[0].t, 1);
  assert.equal(segs[0].views[1].t, 1);
  const labels = segs.map(s => s.views[1].label).join(' ');
  if (id === 'linear') {
    const weights = steps.map(s => dot(s.k, q));
    const total = weights.reduce((a, b) => a + b);
    assert.ok(labels.includes(fmtPct(weights[1] / total, 1)));
  } else {
    let coefficient = steps[1].dt;
    for (const step of steps.slice(2)) coefficient *= step.a;
    assert.ok(labels.includes(fmtPct(coefficient / steps[1].dt, 1)));
    assert.ok(labels.includes(number(coefficient * dot(steps[1].k, q))));
  }
}

let checks = 0;
for (const guide of guides) {
  const [a, b] = guide.ids;
  assert.equal(guideFor(a, b), guide);
  assert.equal(guideFor(b, a), guide);
  assert.ok(partners(a).includes(b) && partners(b).includes(a));
  for (const sentence of ['one', 'a b', 'the cat sat on the mat', 'go go go go go go go go go go',
    'a dog ran across the road to find its toy', 'the cat sat then the cat sat']) {
    const pair = scenes(guide.ids, sentence);
    for (let t = 0; t < pair[0].T; t++) {
      const tl = guideTimeline(guide, pair, t);
      const flipped = guideTimeline(guide, [...pair].reverse(), t);
      assert.equal(tl.total, flipped.total);
      assert.ok(tl.segs.length >= 4);
      assert.equal(locate(tl, tl.total).p, 1);
      for (const [i, s] of tl.segs.entries()) {
        const r = flipped.segs[i];
        assert.equal(r.caption, s.caption);
        assert.equal(r.title, s.title);
        assert.equal(locate(tl, s.start).seg, s);
        assert.equal(s.t, t);
        const stop = resultTime(s);
        assert.equal(locate(tl, stop).seg, s);
        assert.equal(chapterStop(tl, s.start, 1), stop);
        assert.equal(chapterStop(tl, stop, -1), i ? resultTime(tl.segs[i - 1]) : 0);
        assert.equal(chapterStop(tl, stop, 1), i + 1 < tl.segs.length ? resultTime(tl.segs[i + 1]) : tl.total);
        assert.ok(s.dur > 0 && s.title && s.caption);
        assert.doesNotMatch(s.title + s.caption, /undefined|NaN|Infinity/);
        const { label, kind, pick } = s.connection;
        assert.ok(label && label.length <= 23, label);
        assert.doesNotMatch(label, /undefined|NaN|Infinity/);
        assert.ok(['same', 'compare', 'different'].includes(kind), kind);
        assert.equal(r.connection.label, label.split(' vs. ').reverse().join(' vs. '));
        assert.equal(r.connection.kind, kind);
        assert.equal(pick.length, 2);
        assert.equal(s.views.length, 2);
        for (const [j, v] of s.views.entries()) {
          assert.equal(typeof pick[j], 'function');
          assert.equal(typeof r.connection.pick[1 - j], 'function');
          assert.ok(v.label && BEAT_ORDER.includes(v.beat), a + ' / ' + b + ' ' + v.beat);
          assert.doesNotMatch(v.label, /undefined|NaN|Infinity/);
          assert.ok(v.from >= 0 && v.from <= v.to && v.to <= 1);
          assert.ok((v.t ?? t) >= 0 && (v.t ?? t) <= t);
          for (const key of ['beat', 'label', 'from', 'to', 't']) assert.equal(r.views[1-j][key], v[key]);
        }
        checks++;
      }
    }
  }
}
console.log(checks + ' guided chapters checked in both panel orders.');
