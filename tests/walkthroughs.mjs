// Exercise the actual SVG scene and timeline code in Node without a browser
// dependency. This checks state and seeking. Inspect layout in a browser too.
import assert from 'node:assert/strict';
import { compute, makeWeights, memoryAt, variant } from '../js/model.js';
import { BEAT_ORDER, firstAndLastTimeline } from '../js/timeline.js';
import { MemoryChart } from '../js/chart.js';
import { fmtPct, Scene } from '../js/scene.js';
import { guides, guideTimeline } from '../js/guides/index.js';
import { StateScene } from '../js/state-scene.js';
import { NeuronScene } from '../js/neuron-scene.js';
import { CellScene } from '../js/cell-scene.js';
import { TapeScene } from '../js/tape-scene.js';
import { LoopScene } from '../js/loop-scene.js';
import { DsaScene } from '../js/dsa-scene.js';
import { CompressedScene } from '../js/compressed-scene.js';
import { EngramScene } from '../js/engram-scene.js';

// The small subset of SVG used by these scenes. No layout or CSS simulation.
class Element {
  constructor(tag) { this.tag = tag; }
  children = [];
  attrs = {};
  style = {};
  events = {};
  classList = {
    add: name => this.classList.toggle(name, true),
    remove: name => this.classList.toggle(name, false),
    contains: name => (this.attrs.class ?? '').split(' ').includes(name),
    toggle: (name, on) => {
      const names = new Set((this.attrs.class ?? '').split(' ').filter(Boolean));
      if (on) names.add(name);
      else names.delete(name);
      this.attrs.class = [...names].join(' ');
    },
  };
  // WriteGuide looks up its title, diagram and other slots in an HTML fragment.
  querySelector(selector) {
    const name = selector.slice(1);
    if (!this.innerHTML?.includes('class="' + name + '"')) return null;
    const child = new Element(name === 'wg-diagram' ? 'svg' : 'div');
    this.appendChild(child);
    return child;
  }
  appendChild(child) { child.parentNode = this; this.children.push(child); }
  replaceChildren() { this.children = []; }
  set textContent(text) { this.text = String(text); this.replaceChildren(); }
  get textContent() { return this.text ?? ''; }
  addEventListener(type, f) { this.events[type] = f; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  removeAttribute(k) { delete this.attrs[k]; }
}
globalThis.document = { createElementNS: (_, tag) => new Element(tag) };

function visible(node, values) {
  if (node.tag === 'defs' || node.style.display === 'none' || +node.style.opacity === 0) return;
  const style = { ...node.style };
  if (+style.opacity === 1) delete style.opacity;
  if (style.display === '') delete style.display;
  values.push([node.tag, node.textContent, node.attrs, style]);
  node.events.mousemove?.({ clientX: 10, clientY: 10 });
  for (const child of node.children) visible(child, values);
}

const words = 'the cat sat on the mat and then sat down'.split(' ');
const scenes = { loop: LoopScene, dsa: DsaScene, csa: CompressedScene, hca: CompressedScene, engram: EngramScene };
const bad = /NaN|Infinity|undefined/;
// A small contribution and a masked position should never look identical.
assert.deepEqual([0, .0009, .9991, 1].map(w => fmtPct(w)), ['0%', '<1%', '>99%', '100%']);
assert.equal(fmtPct(.0001, 1), '<0.1%');
assert.equal(fmtPct(.9999, 1), '>99.9%');
let frames = 0;
for (const width of [760, 1200]) {
  let scene;
  for (const [id, Scene] of Object.entries(scenes)) {
    const spec = variant(id);
    // Like the app, reuse the same CompressedScene when switching to HCA.
    if (scene?.constructor !== Scene) scene = new Scene(new Element('svg'), {
      width, onHover: info => assert.doesNotMatch(JSON.stringify(info), bad),
    });
    for (const n of [1, 2, 6, 10]) {
      const tl = scene.load(compute(words.slice(0, n), spec, makeWeights(spec)), spec);
      const compact = firstAndLastTimeline(tl);
      assert.equal(compact.segs.some(s => s.id === 'skip'), n > 2);
      assert.deepEqual(scene.beats, BEAT_ORDER.filter(b => scene.beats.includes(b)));
      const sample = seg => {
        const result = seg ? scene.draw(seg.start + .68 * seg.dur) : scene.drawOverview();
        assert.equal(typeof result.caption, 'string');
        const values = [];
        visible(scene.world, values);
        const snapshot = JSON.stringify(values);
        assert.doesNotMatch(snapshot, bad);
        assert.ok(Number.isFinite(scene.memN));
        frames++;
        return snapshot;
      };
      const beats = [null, ...tl.segs.filter(s => s.t === n - 1 || s.t === 0)];
      const snapshots = beats.map(sample);
      for (let i = beats.length - 1; i >= 0; i--) {
        const beat = beats[i]?.id ?? 'overview';
        assert.ok(sample(beats[i]) === snapshots[i], `${id} replay at ${beat}, ${n} tokens, width ${width}`);
      }
      scene.draw(tl.total);
      assert.equal(scene.memN, n);
      // Hover a past output, then restore the current read when leaving it.
      if (n > 1) {
        const mix = tl.segs.find(s => s.id === 'mix' && s.t === n - 1);
        scene.redraw = () => scene.draw(mix.end - 1);
        scene.redraw();
        const output = scene.O[0].g;
        output.events.mouseenter({ clientX: 10, clientY: 10 });
        assert.equal(scene.inspecting, 0, id);
        if (id === 'engram') assert.equal(scene.displayToken, 0);
        output.events.mouseleave();
        assert.equal(scene.inspecting, null);
        assert.equal(scene.hoverCol, null);
        if (id === 'engram') assert.equal(scene.displayToken, n - 1);
      }
    }
    const chart = new MemoryChart(new Element('svg'));
    chart.set([spec], 10);
    for (let i = 0; i <= 10; i++) {
      chart.progress([i]);
      const mark = chart.marks[0];
      assert.equal(+mark.dot.attrs.cy, chart.Y(memoryAt(spec, i)));
      assert.equal(mark.solid.attrs.d.split('L').length, i + 1);
    }
  }
}
console.log(frames + ' SVG frames checked for hover, replay and finite values at both stage widths.');

// Resolve the actual pins in every scene. Sampling backwards also catches
// selectors that accidentally depend on the previous chapter having run.
const classes = { ...scenes, linear: StateScene, mamba2: StateScene, gdn: StateScene, titans: StateScene,
  lstm: CellScene, ntm: TapeScene, cmm: NeuronScene, pctm: NeuronScene };
let pins = 0;
for (const guide of guides) {
  const pair = guide.ids.map(id => {
    const spec = variant(id);
    const Ctor = classes[id] ?? Scene;
    const sc = new Ctor(new Element('svg'), { width: 760 });
    sc.load(compute(words, spec, makeWeights(spec)), spec);
    return sc;
  });
  for (const t of words.keys()) {
    const tl = guideTimeline(guide, pair, t);
    for (const seg of tl.segs.reverse()) {
      seg.views.forEach((v, i) => {
        const sc = pair[i];
        const context = sc.spec.id + ', token ' + (t + 1) + ', ' + seg.title;
        // During the handoff to the bank the guide needs a visible endpoint
        // on either side of the midpoint of the crossfade.
        const token = v.t ?? t;
        if (v.beat === 'compress' && v.from < .9 && v.to >= .94 && sc.steps[token].write) {
          for (const u of [.90, .915, .92, .94]) {
            sc.drawBeat(v.beat, token, u);
            const pin = seg.connection.pick[i](sc, u);
            assert.ok(+pin.g.style.opacity >= .49, context + ' at ' + u);
          }
        }
        sc.drawBeat(v.beat, token, v.to);
        const targets = [seg.connection.pick[i](sc, v.to)].flat();
        assert.ok(targets.length, context);
        for (const target of targets) {
          let node = target?.bg ?? target?.g ?? target;
          while (node && node !== sc.world) {
            assert.notEqual(node.style.display, 'none', context);
            assert.notEqual(+node.style.opacity, 0, context);
            node = node.parentNode;
          }
          assert.equal(node, sc.world, context);
          pins++;
        }
      });
    }
  }
}
console.log(pins + ' comparison pins resolved on their own scene at chapter results.');
