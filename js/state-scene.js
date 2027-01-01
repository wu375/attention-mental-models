// Fixed-size memory: linear attention, Mamba-2, Gated DeltaNet and Titans, on the
// attention layout. Tokens, outputs, cameras and the query/key/value split are the
// same; the growing cache is replaced by one memory box that never grows:
//
//   output   o_0 o_1 …                     the read result flies up to its column
//   ┌ state ──────┐
//   │  S (grid)   │ v  ← value comes in on the right, the read result leaves there
//   │  or network │
//   └─────────────┘
//      k / q            ← key (to write) and query (to read) come in from below
//   tokens   x_0 x_1 …
//
// A grid is a d_v × d_k matrix: writing v kᵀ fills the cells where the value's row and
// the key's column meet; reading S q weighs each column by the query. Titans swaps the
// grid for a small network (key cells in, hidden layer, output cells out); each line
// is a weight.

import { Scene } from './scene.js';
import { WriteGuide } from './write-guide.js';
import { WriteMotion, weightsDuringUpdate, linearWrite, productProgress } from './write-motion.js';
import { el, Vec, Grid, Net, vecHeight, setCellSize, lerpCam } from './svg.js';
import { span, buildTimeline } from './timeline.js';
import { clamp, lerp, lerpArr, lerpMat, maxAbs } from './math.js';
import { stateSize } from './model.js';

const DIM = 0.22;
const MS = { intro: 4800, focus: 2400, project: 3800, decay: 6000, predict: 6000, loss: 7000, gradient: 8500, append: 10000, recheck: 8500, mix: 4200, outro: 6000 };
const pace = (t) => (t < 2 ? 1 : 0.7); // explain again once the memory is nonempty
const f2 = (x) => x.toFixed(2);

// ---------- captions ----------

const FIRST = {
  linear: {
    project: 'A query, key and value, as before; the key and query are made positive',
    append: 'Each value–key pair makes one cell; the completed product is added to the memory',
    mix: 'The query reads the grid directly, without looking back at any token',
    outro: 'A fixed-size memory: S sums value–key products; z sums keys for normalization',
  },
  mamba2: {
    intro: 'A cache appends token records; Mamba-2 updates one fixed-size context summary',
    focus: 'Each token controls how much old context to retain and what new information to add',
    project: 'B directs the write, x supplies its values, and C reads the memory',
    decay: 'One token-dependent factor scales every cell in this head toward zero',
    append: 'Add the new value–key product to the retained context, scaled by Δ',
    mix: 'C combines the updated state’s columns to read context, without scanning past tokens',
    outro: 'Retain, then add: the numbers change while the memory size stays fixed',
  },
  gdn: {
    intro: 'Mamba-2 adds a new write; Gated DeltaNet first checks what its memory already predicts',
    focus: 'The same fixed-size grid holds context; each token can correct what it stores',
    project: 'The key asks for a value; the actual value supplies the target; the query reads context',
    decay: 'First retain a fraction of all context; then compute the prediction from that retained state',
    predict: 'Compare the retained memory’s prediction with this token’s value to find the error',
    append: 'Scale the error by β, then write the correction along this key',
    mix: 'The query reads the corrected memory; similar keys can also be affected by the write',
    outro: 'Retain, predict, correct: write the mismatch instead of adding the full value again',
  },
  titans: {
    intro: 'Caches append pairs; linear attention adds products; Titans learns a network’s weights',
    focus: 'Each token supplies a training example for the memory network',
    project: 'The key is the input, the value is the learning target, and the query reads memory',
    predict: 'The key asks the network to predict its paired value using the current memory weights',
    loss: 'The token’s own value supplies the target: squared prediction error is the self-supervised loss',
    gradient: 'Trace the error back through the network to find how each weight affects the loss',
    append: 'Store context by changing network weights, rather than appending this key–value pair',
    recheck: 'Try the same key with the new weights to see how the stored memory has changed',
    mix: 'The query retrieves context by passing through the updated memory network',
    outro: 'The same network holds the growing context: its weights change, its size stays fixed',
  },
};
const LATER = {
  project: 'Query, key, value',
  decay: 'Weaken earlier writes',
  predict: 'Predict the value, find the error',
  append: 'Write into the state',
  mix: 'Read with the query',
};
const LATER_KIND = {
  linear: { append: 'Add the value-key product' },
  mamba2: { project: 'B: write key. x: value. C: read query.', decay: 'Retain part of the old context', append: 'Add new context to the retained state', mix: 'Read context with C' },
  gdn: { project: 'Key, target value, read query', decay: 'Retain context before predicting', predict: 'Find what the retained memory gets wrong', append: 'Write the gated correction', mix: 'Read the corrected context' },
  titans: {
    project: 'Key: input. Value: learning target. Query: read.',
    predict: 'Predict the value using the current memory weights',
    loss: 'Measure squared error against this token’s value',
    gradient: 'Find how the memory weights affect the error',
    append: 'Encode this token’s context by updating the weights',
    recheck: 'Check what the updated weights predict for the same key',
    mix: 'Read the learned context with the query',
  },
};

export class StateScene extends Scene {
  load(steps, spec) {
    // one scene is reused for every fixed-size method: drop the last method's memory
    this.net = this.grid = this.over = this.zrow = this.rows = null;
    this.steps = steps;
    this.spec = spec;
    const kind = (this.kind = spec.kind);
    this.multi = false;
    this.mla = false;
    this.gated = kind === 'mamba2' || kind === 'gdn';
    this.delta = kind === 'gdn' || kind === 'titans';
    this.beats = ['focus', 'project', ...(this.gated ? ['decay'] : []), ...(this.delta ? ['predict'] : []), ...(kind === 'titans' ? ['loss', 'gradient'] : []), 'append', ...(this.delta ? ['recheck'] : []), 'mix'];
    this.BI = Object.fromEntries(this.beats.map((b, i) => [b, i]));
    this.LAST = this.beats.length - 1;
    // vectors and outputs never stack in columns here; these keep Scene's helpers working
    this.K = [];
    this.V = [];
    this.C = [];

    setCellSize(16);
    this.cell = 16;
    const d = (this.d = spec.H * spec.dh);
    this.hx = vecHeight(d);
    this.ho = this.hx;
    this.splitH = this.hx;
    // the vanilla rows (output, split, tokens), so both families line up side by side
    const Y = { out: 20, split: 600, tok: 740, word: 878 };
    this.Y = Y;

    this.world.replaceChildren();
    this.world.setAttribute('class', '');
    const T = steps.length;
    this.pitch = clamp((this.W - 220 - (this.W < 1200 ? 50 : 0)) / Math.max(T, 1), this.W < 1200 ? 60 : 84, 130);
    this.x0 = this.W / 2 - ((T - 1) * this.pitch) / 2 - this.cell / 2;

    // Center the memory beside a narrower explanation column on the right.
    //   kSlot: where the key or query lands;  outSlot: where a guess or read result appears
    //   vSlot: where a value lands to be written;  tSlot: where the real value waits beside a guess
    const A = this.hx;
    this.guideWidth = this.W < 1000 ? 340 : 460;
    this.guideX = this.W - this.guideWidth - 40;
    this.gx = this.guideX - A - 18 - 74;
    this.gy = 337;
    const zrow = kind === 'linear';
    this.outFlat = kind === 'titans';
    if (this.outFlat) {
      // network: input cells at the bottom of the box, output cells at the top
      const y0 = this.gy - 18;
      this.rows = { output: 14, hidden: 86, input: 158 };
      this.boxR = { x0: this.gx - 18, y0, x1: this.gx + A + 18, y1: y0 + 188 };
      this.kSlot = { x: this.gx, y: y0 + this.rows.input };
      this.outSlot = { x: this.gx, y: y0 + this.rows.output };
      this.tSlot = { x: this.gx, y: this.outSlot.y - 64 }; // target above prediction, clear of the guide
    } else {
      // grid: key below, value and read result on the right
      this.boxR = { x0: this.gx - 18, y0: this.gy - 18 - (zrow ? 28 : 0), x1: this.gx + A + 18, y1: this.gy + A + 18 };
      this.kSlot = { x: this.gx, y: this.boxR.y1 + 14 };
      this.outSlot = { x: this.boxR.x1 + 14, y: this.gy };
      this.tSlot = { x: this.boxR.x1 + 44, y: this.gy };
    }
    this.vSlot = this.outSlot;

    const L = (cls) => el('g', { class: cls }, this.world);
    const titleLayer = L('title');
    const posterLayer = L('poster');
    const boxLayer = L('box-layer');
    const memLayer = L('mem-layer');
    this.memLayer = memLayer;
    const outLayer = L('outputs');
    this.outputLabel = el('text', { x: this.colX(0) - 28, y: Y.out + this.ho / 2 + 4, 'text-anchor': 'end', class: 'row-label' }, outLayer);
    this.outputLabel.textContent = 'output';
    const tokLayer = L('tokens');
    const floatLayer = L('floaters');

    this.title = titleLayer;
    const tt = el('text', { x: this.W / 2, y: Y.tok - 120, 'text-anchor': 'middle', class: 'title-main' }, titleLayer);
    tt.textContent = spec.name;
    const ts = el('text', { x: this.W / 2, y: Y.tok - 84, 'text-anchor': 'middle', class: 'title-sub' }, titleLayer);
    ts.textContent = spec.sub;

    const hover = (node, info) => {
      node.addEventListener('mouseenter', (e) => this._hover(info, e));
      node.addEventListener('mousemove', (e) => this._hover(info, e, true));
      node.addEventListener('mouseleave', () => this._unhover(info));
    };

    // box, with its name and size above it (the size never changes)
    const { x0, y0, x1, y1 } = this.boxR;
    this.boxG = boxLayer;
    const boxRect = el('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: 14, class: 'cache-box' }, boxLayer);
    this.boxLabel = el('text', { x: x0 + 12, y: y0 - 12, class: 'row-label box-name' }, boxLayer);
    this.boxLabel.textContent = kind === 'titans' || kind === 'linear' ? 'memory' : 'state';
    this.rateLabel = el('tspan', { class: 'box-rate', dx: 12 }, this.boxLabel);
    this.rateLabel.textContent = '(fixed size)';
    hover(boxRect, { kind: 'box' });
    hover(this.boxLabel, { kind: 'box' });
    // per-beat notes: how much the state keeps (left of the box), how strongly it is
    // written or how a read is scaled (beside the value)
    const mid = (y0 + y1) / 2 + 5;
    this.keepNote = el('text', { x: x0, y: y0 - 40, class: 'mem-note' }, boxLayer);
    this.writeNote = this.outFlat
      ? el('text', { x: x1 + 14, y: mid, class: 'mem-note' }, boxLayer)
      : el('text', { x: this.outSlot.x, y: this.gy + A + 26, class: 'mem-note' }, boxLayer);

    // color ranges from the data, so each memory uses the full ramp
    const top = (key) => Math.max(1e-6, ...steps.flatMap((s) => s[key].map(Math.abs)));
    const range = { q: top('q'), k: top('k'), v: top('v'), o: top('o') };

    if (kind === 'titans') {
      this.net = new Net(memLayer, { d, hidden: spec.hidden, rows: this.rows });
      this.net.pos(this.gx, this.boxR.y0);
      this.net.wRange = 0.8 * Math.max(...steps.flatMap((s) => [...s.W0, ...s.W].map(maxAbs)));
      this.net.range = Math.max(1e-6, ...steps.flatMap((s) => [...s.h, ...s.hq].map(Math.abs)));
      hover(this.net.g, { kind: 'net' });
    } else {
      const gr = 0.6 * Math.max(...steps.flatMap((s) => [maxAbs(s.S), maxAbs(s.dS)]));
      this.grid = new Grid(memLayer, d, d);
      this.grid.pos(this.gx, this.gy);
      this.grid.range = gr;
      hover(this.grid.g, { kind: 'S' });
      this.over = new Grid(memLayer, d, d);
      this.over.pos(this.gx, this.gy);
      this.over.range = gr;
      this.over.g.style.pointerEvents = 'none';
      if (zrow) {
        this.zrow = new Grid(memLayer, 1, d);
        this.zrow.pos(this.gx, this.gy - 28);
        this.zrow.range = Math.max(...steps.map((s) => maxAbs([s.z])));
        hover(this.zrow.g, { kind: 'z' });
        for (const [symbol, caption, y, info] of [
          ['S', 'context memory', this.gy + A / 2, 'S'],
          ['z', 'sum of keys', this.gy - 14, 'z'],
        ]) {
          const label = el('text', { x: this.gx - 30, y, 'text-anchor': 'end', class: 'memory-part-label' }, memLayer);
          label.textContent = symbol;
          const detail = el('tspan', { x: this.gx - 30, dy: 19, class: 'memory-part-detail' }, label);
          detail.textContent = caption;
          hover(label, { kind: info });
        }
      }
    }

    this.tokens = steps.map((s, i) => {
      const v = new Vec(tokLayer, { d, role: 'x' });
      v.set(s.x);
      const w = el('text', { x: this.cell / 2, y: Y.word - Y.tok, 'text-anchor': 'middle', class: 'word' }, v.g);
      w.textContent = s.word;
      v.g.style.cursor = 'pointer';
      v.g.addEventListener('click', () => this.onPick(i));
      hover(v.g, { kind: 'x', i });
      return v;
    });
    this.O = steps.map((s, i) => {
      const v = new Vec(outLayer, { d, role: 'o' });
      v.range = range.o;
      v.set(s.o);
      v.pos(this.colX(i), Y.out);
      v.flag('cached', true);
      hover(v.g, { kind: 'so', i });
      return v;
    });

    // the current token's projections, then the vectors the memory works with
    const vec = (role, r, kindName) => {
      const v = new Vec(floatLayer, { d, role, keepLabel: ['q', 'k', 'v'].includes(role) });
      v.range = r;
      hover(v.g, { kind: kindName });
      return v;
    };
    this.fq = vec('q', range.q, 'q');
    this.fk = vec('k', range.k, 'k');
    this.fv = vec('v', range.v, 'v');
    this.split = [this.fq, this.fk, this.fv];
    this.splitKeys = ['q', 'k', 'v'];
    this.splitOff = [-34, 0, 34];
    this.morph = true;
    this.xcopies = [];
    this.pred = vec('v', range.v, 'pred');
    this.pred.flag('ghost', true);
    this.err = vec('v', range.v, 'err');
    this.pred.letter.textContent = ''; // a guess and an error, not values: no letter
    this.err.letter.textContent = '';
    this.out = vec('o', range.o, 'out');
    this.out.flag('cached', true);

    this.guide = new WriteGuide(L('write-guide-layer'), {
      x: this.guideX, y: kind === 'titans' ? 275 : 175, width: this.guideWidth, d, kind,
    });
    // The grid prediction and target occupy two columns. Leave a real gutter
    // after the target outline before the explanation begins (also in compare).
    const motionX = kind === 'gdn' ? this.tSlot.x + this.cell + 5 + 28 : this.boxR.x1 + 60;
    this.motion = new WriteMotion(L('write-motion-layer'), {
      x: motionX, y: 160, width: this.W - motionX - 40, d, kind,
      memory: { x: this.gx, y: this.gy, range: this.grid?.range },
      // Stable scales across the sentence: smaller errors and steps look smaller.
      scales: {
        read: kind === 'linear' ? Math.max(1e-6, ...steps.flatMap(s => [...s.o, ...s.o.map(v => v * s.den)]).map(Math.abs)) : 1,
        match: 1.12 * Math.max(.1, ...steps.flatMap(s => [...s.v, ...(s.pred ?? []), ...(s.predAfter ?? [])]).map(Math.abs)),
        error: Math.max(.1, ...steps.flatMap(s => s.err ?? []).map(Math.abs)),
        update: Math.max(1e-6, ...steps.flatMap(s => s.weightFocus?.parts ?? []).map(Math.abs)),
      },
    });
    this.motion.g.addEventListener('mouseenter', e => { if (this.canInspect()) this._hover({ kind: 'write-rule' }, e); });
    this.motion.g.addEventListener('mouseleave', () => this._unhover({ kind: 'write-rule' }));
    this._buildPoster(posterLayer, spec);
    this.flowOut = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, posterLayer);
    if (kind === 'mamba2') [...this.split, ...this.trails].forEach((v, j) => (v.letter.textContent = 'CBx'[j % 3]));

    const list = [{ id: 'intro', t: 0, dur: MS.intro }];
    steps.forEach((_, t) => this.beats.forEach((id) => {
      if (id === 'decay' && t === 0) return; // zero cannot visibly decay
      const duration = id === 'append' && (kind === 'linear' || kind === 'gdn') ? 16000 : kind === 'linear' && id === 'mix' ? 10000 : this.gated && id === 'decay' ? 8500 : MS[id];
      list.push({ id, t, dur: duration * pace(t) });
    }));
    list.push({ id: 'outro', t: T - 1, dur: MS.outro });
    this.tl = buildTimeline(list);
    return this.tl;
  }

  caption(id, t) {
    if (id === 'intro') return FIRST[this.kind].intro ?? 'A sequence of token vectors';
    if (id === 'focus') return t === 0 ? FIRST[this.kind].focus ?? 'Tokens are processed one at a time' : `Next: “${this.steps[t].word}”`;
    if (id === 'outro') return FIRST[this.kind].outro;
    if (id === 'recheck' && this.kind === 'gdn') return 'Read the same key again: the correction closes part of the prediction gap';
    if (t < 2) return FIRST[this.kind][id];
    return LATER_KIND[this.kind]?.[id] ?? LATER[id];
  }

  drawBeat(id, t, p, matchRange) {
    const result = super.drawBeat(id, t, p);
    this.guide.show(false);
    const on = this.beats.includes(id) && (['decay', 'predict', 'loss', 'gradient', 'append', 'recheck'].includes(id) || this.kind === 'linear' && id === 'mix');
    this.motion.show(on);
    if (on) this.motion.draw(this.steps[t], id, p, matchRange);
    if (this.kind === 'linear' && id === 'append') result.caption = p < .60 ? 'Each value component multiplies every key component to build a matrix' : p < .80 ? 'Add the completed matrix to S, the context memory' : 'Add the key to z, the sum of keys';
    if (this.kind === 'linear' && id === 'mix') result.caption = p < .46 ? 'The query reads a weighted sum from S' : p < .62 ? 'The query reads the total weight from z' : 'Divide to obtain a weighted average';
    if (this.kind === 'gdn' && id === 'append') result.caption = p < .32 ? 'The same β scales every error component: smaller errors make smaller corrections' : productProgress(this.kind, p) < .68 ? 'Each correction component multiplies the key to form a matrix write' : 'Add the correction to the retained memory, without appending another token record';
    return result;
  }

  // ---------- state ----------

  _done(id, b) {
    return this.BI[id] != null && b >= this.BI[id];
  }

  // the memory as it is after beat b of token t
  _memory(t, b) {
    const s = this.steps[t];
    if (this.net) {
      this.net.focus(null);
      this.net.setWeights(this._done('append', b) ? s.W : s.W0);
      this.net.setHidden(this._done('predict', b) && !this._done('append', b) ? s.h : null);
      this.net.layer(0, 0.7);
      this.net.layer(1, 0.7);
      this.net.pulse(0, 0);
      this.net.pulse(1, 0);
      return;
    }
    this.grid.set(this._done('append', b) ? s.S : this._done('decay', b) ? s.Sd : s.S0);
    this.grid.columns(null);
    this.grid.flash(0);
    this.over.show(false);
    this.zrow?.set([this._done('append', b) ? s.z : s.z0]);
    this.zrow?.flash(0);
  }

  renderState(t, b) {
    const s = this.steps[t];
    const Y = this.Y;
    const intro = b === -1;
    this.poster.style.display = 'none';
    this.flowOut.style.display = 'none';
    this.camera.set(this.camFor(t, b));
    this.title.style.opacity = intro ? 1 : 0;

    this.tokens.forEach((v, i) => {
      v.pos(this.colX(i), Y.tok);
      v.fade(intro ? 1 : i > t ? DIM : 1);
      v.flag('current', !intro && i === t);
    });
    this.outputLabel.style.opacity = t > 0 || b >= this.BI.mix ? 1 : 0;
    this.O.forEach((v, i) => {
      v.show(i < t || (i === t && b >= this.BI.mix));
      v.fade(1);
      v.flag('current', i === t && b >= this.BI.mix);
    });
    for (const g of [this.boxG, this.memLayer]) g.style.opacity = intro ? 0 : 1;
    this._memory(t, b);
    this.memN = this._done('append', b) ? t + 1 : t;
    this.keepNote.style.opacity = 0;
    this.writeNote.style.opacity = 0;

    // projections wait at the split until the memory uses them
    const used = this.BI.predict ?? this.BI.append;
    const waiting = !intro && b >= this.BI.project;
    this.split.forEach((f, j) => {
      f.set(s[this.splitKeys[j]]);
      f.tint(1);
      f.fade(1);
      f.turn(0);
      const sp = this._splitPos(t, j);
      f.pos(sp.x, sp.y);
    });
    this.fq.show(waiting && b < this.BI.mix);
    this.fk.show(waiting && b < used);
    this.fv.show(waiting && b < used);
    // after predicting: the key sits under the memory, the error beside it
    const predicted = this._done('predict', b) && !this._done('append', b);
    if (predicted) {
      this.fk.show(true);
      this._flat(this.fk, this.kSlot);
    }
    this.err.set(s.err ?? null);
    this._place(this.err, this.outSlot, this.outFlat);
    this.err.fade(1);
    this.pred.show(false);
    this.err.show(predicted && (this.kind !== 'titans' || this._done('loss', b)));
    if (this.kind === 'titans' && predicted && !this._done('loss', b)) {
      this.pred.set(s.pred);
      this._place(this.pred, this.outSlot, true);
      this.pred.show(true);
      this.pred.fade(1);
      this._place(this.fv, this.tSlot, true);
      this.fv.show(true);
    }
    if (this._done('recheck', b) && !this._done('mix', b)) {
      this.pred.set(s.predAfter); this.pred.show(true); this.pred.fade(1);
      this._place(this.pred, this.outSlot, this.outFlat);
      this.fv.show(true); this._place(this.fv, this.tSlot, this.outFlat);
    }
    this.out.show(false);
    this.out.turn(0);
  }

  _flat(v, slot, e = 1) {
    v.turn(-90 * e);
    v.pos(slot.x, slot.y);
  }

  _place(v, slot, flat) {
    v.turn(flat ? -90 : 0);
    v.pos(slot.x, slot.y);
  }

  // a vector flying from its split position to a slot, turning flat on the way if asked
  _fly(v, t, j, slot, e, flat) {
    const sp = this._splitPos(t, j);
    v.show(true);
    v.turn(flat ? -90 * e : 0);
    v.pos(lerp(sp.x, slot.x, e), lerp(sp.y, slot.y, e));
  }

  // the camera eases back from the close-up during the first beat after the split
  _settleCam(t, id, p) {
    const previous = this.beats[this.BI[id] - 1];
    if (previous === 'project' || (t === 0 && previous === 'decay')) this.camera.set(lerpCam(this.camFocus(t), this.camOverview(), span(p, 0, .20)));
  }

  _colWeights(q) {
    const m = Math.max(...q.map(Math.abs));
    return q.map((x) => 0.2 + 0.8 * (Math.abs(x) / m));
  }

  // ---------- beats ----------

  apply_focus(t, p) {
    super.apply_focus(t, p);
    if (t === 0) for (const g of [this.boxG, this.memLayer]) g.style.opacity = span(p, 0.3, 0.8);
  }

  _closeRead() {}

  apply_decay(t, p) {
    const s = this.steps[t];
    this._settleCam(t, 'decay', p);
    const e = span(p, .25, .72);
    this.grid.set(lerpMat(s.S0, s.Sd, e));
    this.keepNote.textContent = `retain ${Math.round(s.a * 100)}%`;
    this.keepNote.style.opacity = span(p, 0.12, 0.3) * (1 - span(p, 0.88, 1));
  }

  apply_predict(t, p) {
    const s = this.steps[t];
    this._settleCam(t, 'predict', p);
    this._fly(this.fk, t, 1, this.kSlot, span(p, 0.05, 0.32), true);
    // ask the memory: what do you hold for this key?
    const ask = span(p, 0.32, 0.46);
    const back = 1 - span(p, 0.84, 0.98);
    if (this.net) {
      this.net.layer(0, 0.7 + 0.3 * span(p, 0.32, 0.4) * back);
      this.net.setHidden(p > 0.4 ? s.h : null);
      this.net.layer(1, 0.7 + 0.3 * span(p, 0.42, 0.5) * back);
    } else {
      const w = this._colWeights(s.k);
      this.grid.columns(w.map((x) => lerp(1, x, ask * back)));
    }
    this.pred.set(s.pred);
    this.pred.show(p > 0.45);
    this._place(this.pred, this.outSlot, this.outFlat);
    // the real value arrives beside the guess; the two become the error
    const meet = this.net ? 0 : span(p, 0.74, 0.88);
    this.pred.fade(span(p, 0.45, 0.58) * (1 - meet));
    this._fly(this.fv, t, 2, this.tSlot, span(p, 0.55, 0.72), this.outFlat);
    if (meet > 0) this.fv.pos(lerp(this.tSlot.x, this.outSlot.x, meet), lerp(this.tSlot.y, this.outSlot.y, meet));
    this.fv.fade(1 - meet);
    this.err.show(meet > 0);
    this._place(this.err, this.outSlot, this.outFlat);
    this.err.fade(meet);
  }

  apply_loss(t, p) {
    const s = this.steps[t];
    const meet = span(p, 0.5, 0.85);
    this.pred.set(s.pred);
    this.pred.show(true);
    this._place(this.pred, this.outSlot, true);
    this.pred.fade(1 - meet);
    this.fv.show(true);
    this.fv.turn(-90);
    this.fv.pos(this.tSlot.x, lerp(this.tSlot.y, this.outSlot.y, meet));
    this.fv.fade(1 - meet);
    this.err.show(meet > 0);
    this._place(this.err, this.outSlot, true);
    this.err.fade(meet);
  }

  apply_gradient(t, p) {
    const s = this.steps[t];
    this.net.setHidden(s.h);
    this.net.trace(1, span(p, .12, .40), s.grad[1]);
    this.net.trace(0, span(p, .42, .76), s.grad[0]);
    if (p > .76) this.net.focus(s.weightFocus);
  }

  apply_append(t, p) {
    const s = this.steps[t];
    this._settleCam(t, 'append', p);
    p = productProgress(this.kind, p);
    if (!this.delta) {
      this._fly(this.fk, t, 1, this.kSlot, span(p, 0.05, 0.35), true);
      this._fly(this.fv, t, 2, this.vSlot, span(p, 0.1, 0.4), false);
    }
    const linear = this.kind === 'linear', timing = linearWrite(p);
    const leave = 1 - (linear ? span(p, .56, .60) : span(p, .58, .68));
    const incoming = this.delta ? this.err : this.fv;
    this.fk.fade(leave);
    incoming.fade(leave);
    this.memN = t + (this.net ? span(p, .60, .78) : linear ? timing.addZ : span(p, .86, .97));

    if (this.net) {
      this.net.setWeights(weightsDuringUpdate(s, p));
      this.net.focus(p < .85 ? s.weightFocus : null);
      this.net.setHidden(null);
      this.writeNote.textContent = '';
    } else {
      this.over.show(false); // the magnified product flies into this very grid
      this.grid.set(lerpMat(s.Sd, s.S, linear ? timing.addS : span(p, .86, .97)));
      this.zrow?.set([lerpArr(s.z0, s.z, timing.addZ)]);
      if (linear) {
        this.grid.flash(span(p, .68, .70) * (1 - span(p, .78, .80)));
        this.zrow.flash(span(p, .88, .90) * (1 - span(p, .96, .99)));
      }
      this.writeNote.textContent = '';
    }
    this.writeNote.style.opacity = span(p, 0.3, 0.45) * leave;
  }

  // Diagnostic forward pass through the updated memory; this does not train it.
  apply_recheck(t, p) {
    const s = this.steps[t];
    this._fly(this.fk, t, 1, this.kSlot, span(p, .02, .20), true); this.fk.fade(span(p, 0, .08));
    this.fv.show(true); this.fv.fade(1); this._place(this.fv, this.tSlot, this.outFlat);
    this.pred.show(true); this.pred.fade(1); this._place(this.pred, this.outSlot, this.outFlat);
    this.pred.set(lerpArr(s.pred, s.predAfter, span(p, .42, .76)));
    this.err.show(false);
    if (this.net) {
      this.net.layer(0, .7 + .3 * span(p, .10, .25));
      this.net.setHidden(p > .25 ? s.hAfter : null);
      this.net.layer(1, .7 + .3 * span(p, .25, .40));
    } else {
      const w = this._colWeights(s.k);
      const e = span(p, .10, .30) * (1 - span(p, .76, .92));
      this.grid.columns(w.map(x => lerp(1, x, e)));
    }
  }

  apply_mix(t, p) {
    const s = this.steps[t];
    this.pred.fade(1 - span(p, 0, .15));
    this.fv.fade(1 - span(p, 0, .15));
    this._fly(this.fq, t, 0, this.kSlot, span(p, 0.02, 0.3), true);
    const linear = this.kind === 'linear';
    const done = linear ? span(p, .76, .84) : span(p, 0.62, 0.76);
    this.fq.fade(1 - done);
    if (this.net) {
      const off = 1 - span(p, 0.7, 0.85);
      this.net.layer(0, 0.7 + 0.3 * span(p, 0.3, 0.38) * off);
      this.net.setHidden(p > 0.38 && p < 0.85 ? s.hq : null);
      this.net.layer(1, 0.7 + 0.3 * span(p, 0.4, 0.48) * off);
    } else {
      const w = this._colWeights(s.q);
      this.grid.columns(w.map((x) => lerp(1, x, span(p, 0.3, 0.42) * (1 - span(p, 0.72, 0.86)))));
    }
    if (linear) {
      this.grid.flash(span(p, .30, .34) * (1 - span(p, .44, .46)));
      this.zrow.flash(span(p, .46, .50) * (1 - span(p, .60, .62)));
    }
    // the result appears beside the memory, then flies up to this token's output
    const fly = linear ? span(p, .78, .95) : span(p, 0.66, 0.92);
    const o = this.O[t];
    this.out.set(s.o);
    this.out.show(p > (linear ? .62 : .44) && p < 0.97);
    this.out.fade(linear ? span(p, .62, .76) : span(p, 0.44, 0.56));
    this.out.turn(this.outFlat ? -90 * (1 - fly) : 0);
    this.out.pos(lerp(this.outSlot.x, o.x, fly), lerp(this.outSlot.y, o.y, fly));
    o.show(p >= 0.97);
    this.outputLabel.style.opacity = t > 0 ? 1 : span(p, .80, .97);
    o.flag('current', p >= 0.97);
  }

  applyOutro(p) {
    const T = this.T;
    this.O[T - 1].flag('current', p < 0.05);
    this.tokens[T - 1].flag('current', p < 0.05);
    const c = this.camOverview();
    this.camera.set(lerpCam(c, { ...c, s: c.s * 0.95 }, span(p, 0.2, 1)));
  }

  // ---------- overview ----------

  spread() {
    return 0;
  }

  // next to an attention method, show the token it shows; alone, an early one, so the
  // key and value do not travel far to the memory
  posterToken(also = []) {
    const att = also.find((sc) => !(sc instanceof StateScene));
    return att ? att.posterToken([this]) : Math.min(2, this.T - 1);
  }

  drawOverview(t = this.posterToken(), cam = null) {
    const s = this.steps[t];
    const Y = this.Y;
    this.inspecting = null;
    this.renderState(t, this.BI.append);
    this.cur = { id: 'overview', t };
    this.camera.set(cam ?? this.camPoster());
    this.poster.style.display = '';
    this.motion.show(false);
    this.guide.show(true);
    this.guide.g.style.opacity = 1;
    this.guide.set(s);

    // the read: query under the memory, the result beside it, on its way up
    this.fq.show(true);
    this._flat(this.fq, this.kSlot);
    if (this.net) {
      this.net.setHidden(s.hq);
      this.net.layer(0, 1);
      this.net.layer(1, 1);
    } else this.grid.columns(this._colWeights(s.q));
    this.out.set(s.o);
    this.out.show(true);
    this.out.fade(1);
    this._place(this.out, this.outSlot, this.outFlat);
    const o = this.O[t];
    o.show(true);
    this.outputLabel.style.opacity = 1;
    o.flag('current', true);
    this.flowOut.style.display = '';
    // leave from the result's right side, clear of the box's label, when the output is to the right
    const ob = this.out.box;
    const end = { x: o.x + this.cell / 2, y: Y.out + this.ho + 8 };
    const side = { x: this.outSlot.x + ob.w + 8, y: this.outSlot.y + Math.min(ob.h, 40) / 2 };
    // Route beside the centered memory, clear of its name and the bubble.
    this.flowOut.setAttribute('d', `M${side.x} ${side.y} H${this.guideX - 24} V${end.y + 24} H${end.x} V${end.y}`);
    if (this.gated) {
      this.keepNote.textContent = `retain ${Math.round(s.a * 100)}%`;
      this.keepNote.style.opacity = 1;
    }
    if (this.kind === 'linear') {
      this.writeNote.textContent = '';
      this.writeNote.style.opacity = 1;
    }

    // where the projections came from, and where the key and value went
    const tok = this.tokens[t];
    const mid = (v) => v.x + this.cell / 2;
    this.trails.forEach((v, j) => {
      // Keep the overview projections clear of the tall explanation column.
      const sp = { x: Math.min(this.colX(t), this.guideX - 100) + this.splitOff[j], y: Y.split };
      v.range = this.split[j].range;
      v.set(s[this.splitKeys[j]]);
      v.pos(sp.x, sp.y);
      v.fade(0.4);
      this._flow(this.flowUp[j], { x: mid(tok), y: Y.tok - 8 }, { x: sp.x + this.cell / 2, y: sp.y + v.h + 7 });
    });
    const start = (j) => ({ x: mid(this.trails[j]), y: this.trails[j].y - 8 });
    const bottom = this.kSlot.y + this.cell + 8;
    const destinations = [
      { x: this.kSlot.x + this.hx / 2, y: bottom },
      { x: this.boxR.x1 - 10, y: this.boxR.y1 + 2 },
      { x: this.boxR.x1 + 2, y: this.boxR.y1 - 12 },
    ];
    destinations.forEach((end, j) => {
      const a = start(j);
      const lane = Y.split - 12 - j * 5;
      this.flowTo[j].setAttribute('d', `M${a.x} ${a.y} C${a.x} ${lane} ${end.x} ${lane} ${end.x} ${end.y}`);
    });
    return { caption: '', captionOpacity: 0 };
  }

  // ---------- hover ----------

  describe({ kind, i }) {
    const t = this.cur?.t ?? 0;
    const s = this.steps[t];
    const esc = (x) => x.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
    const word = (j) => `“${esc(this.steps[j].word)}”`;
    const K = this.kind;
    const unit = ', after SiLU, scaled to length 1';
    const proj = {
      linear: {
        q: ['Query', 'q = φ(W<sub>q</sub> x), with φ(x) = elu(x) + 1 so every number is positive.'],
        k: ['Key', 'k = φ(W<sub>k</sub> x), with φ(x) = elu(x) + 1 so every number is positive.'],
        v: ['Value', 'v = W<sub>v</sub> x.'],
      },
      mamba2: {
        q: ['C', 'C = SiLU(W<sub>C</sub> x). It reads the state, as a query does.'],
        k: ['B', 'B = SiLU(W<sub>B</sub> x). It says where in the state x is written, as a key does.'],
        v: ['x', 'x = SiLU(W<sub>x</sub> x<sub>token</sub>). It is what gets written, as a value is.'],
      },
      gdn: {
        q: ['Query', `q = W<sub>q</sub> x${unit}.`],
        k: ['Key', `k = W<sub>k</sub> x${unit}.`],
        v: ['Value', 'v = SiLU(W<sub>v</sub> x).'],
      },
      titans: {
        q: ['Query', `q = W<sub>Q</sub> x${unit}.`],
        k: ['Key', `k = W<sub>K</sub> x${unit}.`],
        v: ['Value', 'v = SiLU(W<sub>V</sub> x).'],
      },
    }[K];
    switch (kind) {
      case 'write-rule':
        this.guide.set(s);
        return { title: 'The write rule', html: `${this.guide.intro.textContent}<br>${this.guide.rule.textContent}<br>${this.guide.equations.innerHTML}<br>${this.guide.detail.textContent}<br>${this.guide.read.textContent}` };
      case 'x':
        return { title: `Token vector of ${word(i)}`, html: 'The input to this layer: the embedding of the word.' };
      case 'box': {
        const size = stateSize(this.spec);
        const html =
          K === 'titans'
            ? `${size / 2} weights, each with a momentum number, changed in place by learning. Tokens are not kept; they only shape the weights.`
            : `Each token is blended into the same ${this.d} × ${this.d} grid${K === 'linear' ? ', plus a 6-number sum of keys' : ''}. Tokens are not kept one by one.`;
        return {
          title: `${K === 'titans' || K === 'linear' ? 'Memory' : 'State'}: fixed size, ${size} numbers`,
          html: `${html} ${size} numbers whether the text is 10 tokens long or a million.`,
          chart: true,
        };
      }
      case 'q':
      case 'k':
      case 'v': {
        const [name, html] = proj[kind];
        return { title: `${name} vector of ${word(t)}`, html: `${html}${K === 'linear' ? '' : ' Short convolutions before this are left out.'}` };
      }
      case 'S': {
        const html = {
          linear: `S = Σ v k<sup>T</sup> over every token so far: ${this.d} × ${this.d} numbers, whatever the length (Katharopoulos et al. 2020, eq. 18).`,
          mamba2: `h ← a h + Δ x B<sup>T</sup>, with a = exp(−Δ λ), λ > 0 and the step Δ = softplus(…) chosen by each token (Dao & Gu 2024). Real models keep 64 to 256 state numbers for each of 64 head numbers, per head.`,
          gdn: `S ← α S, then S ← S + β (v − S k) k<sup>T</sup> (Yang et al. 2024, eq. 10). The second step is one gradient step on ‖S k − v‖²: the state learns to return this value for this key. TTT-Linear (Sun et al. 2024), updated after every token and without its layer norm, is the same delta rule.`,
        }[K];
        return { title: K === 'linear' ? 'Memory S' : K === 'mamba2' ? 'State h' : 'State S', html };
      }
      case 'z':
        return {
          title: 'Normalizer z',
          html: 'z = Σ k, the sum of feature-mapped keys so far. A read divides by z<sup>T</sup>q, so the past is averaged rather than summed, as softmax does.',
        };
      case 'net':
        return {
          title: 'Memory network',
          html: `This is the neural memory component of Titans; its hybrid architectures also include attention. M(k) = W<sub>2</sub> SiLU(W<sub>1</sub> k), ${this.d} → ${this.spec.hidden} → ${this.d} numbers; each line is one weight. With one momentum number per weight, that is ${stateSize(this.spec)} numbers in all. It is trained while reading, on ‖M(k) − v‖²: momentum m ← η m − θ ∇, then W ← (1 − α) W + m (Behrouz et al. 2024, eqs. 12-14). For ${word(t)}: η = ${f2(s.eta)}, θ = ${f2(s.theta)}, α = ${f2(s.alpha)}. Titans builds on TTT (Sun et al. 2024), which trains a memory network the same way but without momentum or forgetting.`,
        };
      case 'pred':
        return {
          title: `What the memory returns for the key of ${word(t)}`,
          html: K === 'titans' ? 'M(k): the network run on the key, before learning from this token.' : 'S k, using the faded state.',
        };
      case 'err':
        return K === 'titans'
          ? { title: `Prediction residual for ${word(t)}`, html: 'The residual e = v − M(k), comparing the prediction with the value target from the same token. Self-supervision minimizes ℓ = ‖e‖²; the gradient of this squared-error loss supplies the new learning signal.' }
          : { title: `Error for ${word(t)}`, html: `v − S k: what the state gets wrong for this key. Only this is written, at strength β = ${f2(s.beta)}.` };
      case 'out':
        return {
          title: `Read result for ${word(t)}`,
          html: { linear: 'S q / (z<sup>T</sup>q), where q and k have already passed through the feature map.', mamba2: 'h C (the skip D x and the gate are left out).', gdn: 'S q (the output norm and gate are left out).', titans: 'M(q): the query run through the network, without learning.' }[K],
        };
      case 'so':
        return { title: `Output for ${word(i)}`, html: `What the query of ${word(i)} read from the memory, right after ${word(i)} was written into it.` };
    }
    return { title: '' };
  }
}
