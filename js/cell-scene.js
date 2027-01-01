// LSTM on the shared layout. Tokens, outputs and cameras are the same; the split makes
// four gates instead of q, k, v, and the memory is one vector, the cell c:
//
//   output   h_0 h_1 …
//   ┌ cell ────────────────────────────┐
//   │   f · i g      c        o   h     │   forget, write, then read through the output gate
//   └──────────────────────────────────┘
//            f  i  g  o          from [x; previous h]
//   tokens   x_0 x_1 …
//
// Unlike Mamba-2's one retention factor, the forget gate keeps a different fraction of
// every number in the cell.

import { Scene } from './scene.js';
import { el, Vec, vecHeight, setCellSize, lerpCam } from './svg.js';
import { span, buildTimeline } from './timeline.js';
import { clamp, lerp, lerpArr } from './math.js';
import { stateSize } from './model.js';

const DIM = 0.22;
const MS = { intro: 4800, focus: 2400, project: 4600, decay: 6000, append: 6500, mix: 6000, outro: 5000 };
const pace = (t) => (t < 2 ? 1 : 0.6);
const pct = (x) => `${Math.round(x * 100)}%`;
const f2 = (x) => x.toFixed(2).replace('-', '−');

const FIRST = {
  intro: 'An LSTM keeps one vector, the cell; gates decide what it forgets, writes and shows',
  focus: 'Each token, together with the previous output, controls the gates',
  project: 'Four gates from x and the previous output h: forget, input, candidate, output',
  decay: 'The forget gate keeps a different fraction of each number in the cell',
  append: 'The input gate scales the candidate; the result is added to the cell',
  mix: 'The output gate shows part of the squashed cell: that is h, the output',
  outro: 'Fixed size: one cell and one output vector, however long the text',
};
const LATER = { project: 'Four gates from x and h', decay: 'Forget, number by number', append: 'Write the gated candidate', mix: 'Read through the output gate' };

export class CellScene extends Scene {
  load(steps, spec) {
    this.steps = steps;
    this.spec = spec;
    this.kind = spec.kind;
    this.multi = false;
    this.mla = false;
    this.beats = ['focus', 'project', 'decay', 'append', 'mix'];
    this.BI = Object.fromEntries(this.beats.map((b, i) => [b, i]));
    this.LAST = this.beats.length - 1;
    this.K = [];
    this.V = [];
    this.C = [];
    setCellSize(16);
    this.cell = 16;
    const d = (this.d = spec.H * spec.dh);
    this.hx = vecHeight(d);
    this.ho = this.hx;
    this.splitH = this.hx;
    const Y = (this.Y = { out: 20, split: 600, tok: 740, word: 878 });
    this.world.replaceChildren();
    this.world.setAttribute('class', '');
    const T = steps.length;
    const wide = this.W >= 1000;
    this.pitch = clamp((this.W - 220 - (wide ? 0 : 50)) / Math.max(T, 1), wide ? 84 : 60, 130);
    this.x0 = this.W / 2 - ((T - 1) * this.pitch) / 2 - this.cell / 2;
    const cx = wide ? this.W / 2 - 110 : this.W / 2;
    const MY = (this.MY = 320);
    const P = (this.P = {});
    P.c = { x: cx - 20, y: MY };
    P.f = { x: P.c.x - 48, y: MY };
    P.i = { x: P.c.x - 136, y: MY };
    P.g = { x: P.c.x - 96, y: MY };
    P.o = { x: P.c.x + 72, y: MY };
    P.h = { x: P.c.x + 140, y: MY };
    this.boxR = { x0: P.i.x - 26, y0: MY - 50, x1: P.h.x + 42, y1: MY + this.hx + 46 };

    const L = (cls) => el('g', { class: cls }, this.world);
    const titleLayer = L('title');
    const posterLayer = L('poster');
    const boxLayer = L('box-layer');
    const memLayer = L('mem-layer');
    const outLayer = L('outputs');
    const tokLayer = L('tokens');
    const floatLayer = L('floaters');
    this.boxG = boxLayer;
    this.memLayer = memLayer;
    const hover = (node, info) => {
      node.addEventListener('mouseenter', (e) => this._hover(info, e));
      node.addEventListener('mousemove', (e) => this._hover(info, e, true));
      node.addEventListener('mouseleave', () => this._unhover(info));
    };
    const text = (parent, x, y, str, cls = 'row-label', anchor = 'start') => {
      const n = el('text', { x, y, 'text-anchor': anchor, class: cls }, parent);
      n.textContent = str;
      return n;
    };
    this.title = titleLayer;
    text(titleLayer, this.W / 2, Y.tok - 120, spec.name, 'title-main', 'middle');
    text(titleLayer, this.W / 2, Y.tok - 84, spec.sub, 'title-sub', 'middle');

    const { x0, y0, x1, y1 } = this.boxR;
    const boxRect = el('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: 14, class: 'cache-box' }, boxLayer);
    this.boxLabel = text(boxLayer, x0 + 12, y0 - 12, 'memory', 'row-label box-name');
    el('tspan', { class: 'box-rate', dx: 12 }, this.boxLabel).textContent = '(fixed size)';
    hover(boxRect, { kind: 'box' });
    hover(this.boxLabel, { kind: 'box' });
    this.note = text(boxLayer, P.c.x + 8, y1 - 12, '', 'mem-note', 'middle');
    this.sym = text(memLayer, 0, 0, '', 'wg-symbol', 'middle');

    const top = (f) => Math.max(1e-6, ...steps.flatMap((s) => f(s).map(Math.abs)));
    const R = { c: top((s) => [...s.c, ...s.c0, ...s.cf, ...s.ig]), h: top((s) => [...s.h, ...s.h0, ...s.tc]), gate: 1 };
    const vec = (layer, role, range, info, letter) => {
      const v = new Vec(layer, { d, role, keepLabel: true });
      v.range = range;
      if (letter != null) v.letter.textContent = letter;
      if (info) hover(v.g, info);
      return v;
    };
    // the memory: the cell, and the output h it last showed
    this.cv = vec(memLayer, 'o', R.c, { kind: 'c' }, '');
    this.cv.pos(P.c.x, P.c.y);
    this.hv = vec(memLayer, 'o', R.h, { kind: 'h' }, '');
    this.hv.pos(P.h.x, P.h.y);
    text(memLayer, P.c.x + 8, MY - 14, 'c', 'memory-part-label', 'middle');
    text(memLayer, P.h.x + 8, MY - 14, 'h', 'memory-part-label', 'middle');
    // gates and products at work beside the cell
    this.gates = {};
    for (const [key, info] of [['f', 'f'], ['i', 'i'], ['g', 'g'], ['o', 'o']]) this.gates[key] = vec(floatLayer, 'gate', key === 'g' ? 1 : 1, { kind: info }, key);
    this.prod = vec(floatLayer, 'o', R.c, { kind: 'ig' }, 'i⊙g');
    this.tcv = vec(floatLayer, 'o', R.h, { kind: 'tc' }, 'tanh c');
    this.hc = vec(floatLayer, 'o', R.h, null, ''); // previous h on its way to the gates
    this.hc.g.style.pointerEvents = 'none';
    // how much of each number the forget gate keeps, written beside it
    this.keepG = el('g', {}, floatLayer);
    this.keepPct = Array.from({ length: d }, (_, j) => text(this.keepG, P.f.x - 6, MY + j * 19 + 13, '', 'gate-pct', 'end'));
    this.outV = vec(floatLayer, 'o', R.h, { kind: 'h' }, '');
    this.outV.flag('cached', true);

    this.outputLabel = text(outLayer, this.colX(0) - 28, Y.out + this.ho / 2 + 4, 'output', 'row-label', 'end');
    this.O = steps.map((s, i) => {
      const v = vec(outLayer, 'o', R.h, { kind: 'so', i }, '');
      v.set(s.h);
      v.pos(this.colX(i), Y.out);
      v.flag('cached', true);
      return v;
    });
    this.tokens = steps.map((s, i) => {
      const v = new Vec(tokLayer, { d, role: 'x' });
      v.set(s.x);
      text(v.g, this.cell / 2, Y.word - Y.tok, s.word, 'word', 'middle');
      v.g.style.cursor = 'pointer';
      v.g.addEventListener('click', () => this.onPick(i));
      hover(v.g, { kind: 'x', i });
      return v;
    });
    this.split = ['f', 'i', 'g', 'o'].map((k) => this.gates[k]);
    this.splitKeys = ['f', 'i', 'g', 'o'];
    this.splitOff = [-51, -17, 17, 51];
    this.morph = true;
    this.xcopies = [];

    this.bubble = el('foreignObject', { x: this.W - 320, y: 220, width: 290, height: 400, class: 'write-guide' }, L('bubble'));
    const body = document.createElementNS('http://www.w3.org/1999/xhtml', 'div');
    body.className = 'write-guide-body summary neuron-bubble';
    body.innerHTML = '<div class="wg-title">A gated cell</div><div class="wg-intro">The memory is one vector. Each token, with the previous output, sets three gates: how much of each number to keep, how much new content to write, and how much of the cell to show as output.</div>';
    this.bubble.appendChild(body);

    this._buildPoster(posterLayer, spec);
    this.trails.forEach((v, j) => (v.letter.textContent = this.splitKeys[j]));
    this.flowOut = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, posterLayer);
    this.flowH = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, posterLayer);

    const list = [{ id: 'intro', t: 0, dur: MS.intro }];
    steps.forEach((_, t) => this.beats.forEach((id) => list.push({ id, t, dur: MS[id] * pace(t) })));
    list.push({ id: 'outro', t: T - 1, dur: MS.outro });
    this.tl = buildTimeline(list);
    return this.tl;
  }

  caption(id, t) {
    if (id === 'intro' || id === 'outro') return FIRST[id];
    if (id === 'focus' && t > 0) return `Next: “${this.steps[t].word}”`;
    return t < 2 ? FIRST[id] : LATER[id] ?? FIRST[id];
  }

  _done(id, b) {
    return this.BI[id] != null && b >= this.BI[id];
  }

  _symbol(str, x, y, o) {
    this.sym.textContent = str;
    this.sym.setAttribute('x', x);
    this.sym.setAttribute('y', y);
    this.sym.style.opacity = o;
  }

  renderState(t, b) {
    const s = this.steps[t];
    const Y = this.Y;
    const P = this.P;
    const intro = b === -1;
    this.poster.style.display = 'none';
    this.flowOut.style.display = 'none';
    this.flowH.style.display = 'none';
    this.bubble.style.display = 'none';
    this.camera.set(this.camFor(t, b));
    this.title.style.opacity = intro ? 1 : 0;
    for (const g of [this.boxG, this.memLayer]) g.style.opacity = intro ? 0 : 1;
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
    this.memN = this._done('append', b) ? t + 1 : t;
    this.cv.set(this._done('append', b) ? s.c : this._done('decay', b) ? s.cf : s.c0);
    this.hv.set(this._done('mix', b) ? s.h : s.h0);
    this.note.style.opacity = 0;
    this.keepG.style.opacity = 0;
    this._symbol('', 0, 0, 0);
    const waiting = !intro && b >= this.BI.project;
    this.split.forEach((f, j) => {
      f.set(s[this.splitKeys[j]]);
      f.tint(1);
      f.fade(1);
      f.turn(0);
      f.scale(1);
      const sp = this._splitPos(t, j);
      f.pos(sp.x, sp.y);
    });
    this.gates.f.show(waiting && b < this.BI.decay);
    this.gates.i.show(waiting && b < this.BI.append);
    this.gates.g.show(waiting && b < this.BI.append);
    this.gates.o.show(waiting && b < this.BI.mix);
    this.prod.show(false);
    this.tcv.show(false);
    this.hc.show(false);
    this.outV.show(false);
  }

  camOverview() {
    return { cx: this.W / 2, cy: 452, s: 1 };
  }
  camFor(t, b) {
    if (b === -1) return this.camIntro();
    if (b === this.BI.focus || b === this.BI.project) return this.camFocus(t);
    return this.camOverview();
  }
  camPoster() {
    const top = this.posterTop();
    const bottom = this.Y.word + 30;
    const w = Math.max((this.T - 1) * this.pitch + this.cell + 320, this.W);
    return { cx: this.W / 2, cy: (top + bottom) / 2, s: Math.min(1.2, 880 / (bottom - top), this.W / w) };
  }
  spread() {
    return 0;
  }
  posterToken(also = []) {
    const att = also.find((sc) => sc.constructor.name === 'Scene');
    return att ? att.posterToken([this]) : Math.min(2, this.T - 1);
  }

  _closeRead() {}

  apply_focus(t, p) {
    super.apply_focus(t, p);
    if (t === 0) for (const g of [this.boxG, this.memLayer]) g.style.opacity = span(p, 0.3, 0.8);
  }

  apply_project(t, p) {
    // the previous output comes down to join the token, then both make the gates
    const s = this.steps[t];
    const sp = this._splitPos(t, 0);
    const down = span(p, 0.0, 0.3);
    this.hc.show(down > 0 && down < 1);
    this.hc.set(s.h0);
    this.hc.pos(lerp(this.P.h.x, sp.x - 40, down), lerp(this.P.h.y, sp.y, down));
    this.hc.fade(1 - span(p, 0.26, 0.32));
    super.apply_project(t, Math.max(0, (p - 0.25) / 0.75));
    if (p < 0.25) this.split.forEach((f) => f.show(false));
  }

  _fly(v, t, j, slot, e) {
    const sp = this._splitPos(t, j);
    v.show(true);
    v.pos(lerp(sp.x, slot.x, e), lerp(sp.y, slot.y, e));
  }

  apply_decay(t, p) {
    const s = this.steps[t];
    const P = this.P;
    this.camera.set(lerpCam(this.camFocus(t), this.camOverview(), span(p, 0, 0.22)));
    this._fly(this.gates.f, t, 0, P.f, span(p, 0.05, 0.35));
    this._symbol('×', P.f.x + 30, P.c.y + this.hx / 2 + 8, span(p, 0.35, 0.45) * (1 - span(p, 0.85, 0.95)));
    this.cv.set(lerpArr(s.c0, s.cf, span(p, 0.45, 0.8)));
    // one number as an example: the largest change
    let k = 0;
    s.c0.forEach((v, j) => { if (Math.abs(v - s.cf[j]) > Math.abs(s.c0[k] - s.cf[k])) k = j; });
    this.note.textContent = t === 0 ? 'the cell starts at zero' : `${f2(s.c0[k])} × ${pct(s.f[k])} → ${f2(s.cf[k])}`;
    this.note.style.opacity = span(p, 0.45, 0.55) * (1 - span(p, 0.9, 1));
    this.gates.f.fade(1 - span(p, 0.85, 0.95));
    this.keepPct.forEach((n, j) => (n.textContent = pct(s.f[j])));
    this.keepG.style.opacity = span(p, 0.3, 0.4) * (1 - span(p, 0.85, 0.95));
  }

  apply_append(t, p) {
    const s = this.steps[t];
    const P = this.P;
    this._fly(this.gates.i, t, 1, P.i, span(p, 0.04, 0.3));
    this._fly(this.gates.g, t, 2, P.g, span(p, 0.08, 0.34));
    this._symbol('×', (P.i.x + P.g.x) / 2 + 8, P.c.y + this.hx / 2 + 8, span(p, 0.34, 0.42) * (1 - span(p, 0.5, 0.56)));
    // i ⊙ g forms on top of g, then slides into the cell and adds
    const make = span(p, 0.42, 0.56);
    const slide = span(p, 0.62, 0.84);
    this.gates.i.fade(1 - make);
    this.gates.g.fade(1 - make);
    this.prod.show(make > 0 && slide < 1);
    this.prod.set(s.ig);
    this.prod.fade(make);
    // The product passes under the plus sign and the cell label as it lands.
    this.prod.letter.style.opacity = 1 - span(slide, 0, .25);
    this.prod.pos(lerp(P.g.x, P.c.x, slide), P.c.y);
    this._symbol('+', P.c.x - 14, P.c.y - 6, span(p, 0.6, 0.66) * (1 - span(p, 0.88, 0.94)));
    this.cv.set(lerpArr(s.cf, s.c, span(p, 0.78, 0.92)));
    this.memN = t + span(p, 0.78, 0.92);
  }

  apply_mix(t, p) {
    const s = this.steps[t];
    const P = this.P;
    // tanh(c), gated by o, is the new h: kept for the next token and sent up as output
    this._fly(this.gates.o, t, 3, P.o, span(p, 0.04, 0.3));
    const sq = span(p, 0.3, 0.44);
    this.tcv.show(sq > 0 && p < 0.62);
    this.tcv.set(s.tc);
    this.tcv.pos(lerp(P.c.x, P.o.x - 36, sq), P.c.y);
    this.tcv.fade(sq * (1 - span(p, 0.52, 0.6)));
    this._symbol('×', P.o.x - 10, P.c.y + this.hx / 2 + 8, span(p, 0.44, 0.5) * (1 - span(p, 0.56, 0.62)));
    this.gates.o.fade(1 - span(p, 0.52, 0.6));
    this.hv.set(lerpArr(s.h0, s.h, span(p, 0.52, 0.64)));
    const fly = span(p, 0.68, 0.94);
    const o = this.O[t];
    this.outV.show(fly > 0 && p < 0.97);
    this.outV.set(s.h);
    this.outV.pos(lerp(P.h.x, o.x, fly), lerp(P.h.y, o.y, fly));
    o.show(p >= 0.97);
    o.flag('current', p >= 0.97);
    this.outputLabel.style.opacity = t > 0 ? 1 : span(p, 0.8, 0.97);
  }

  applyOutro(p) {
    const T = this.T;
    this.O[T - 1].flag('current', p < 0.05);
    this.tokens[T - 1].flag('current', p < 0.05);
    const c = this.camOverview();
    this.camera.set(lerpCam(c, { ...c, s: c.s * 0.95 }, span(p, 0.2, 1)));
  }

  drawOverview(t = this.posterToken(), cam = null) {
    const s = this.steps[t];
    const P = this.P;
    const Y = this.Y;
    this.inspecting = null;
    this.renderState(t, this.BI.mix);
    this.cur = { id: 'overview', t };
    this.camera.set(cam ?? this.camPoster());
    this.poster.style.display = '';
    this.bubble.style.display = this.W >= 1000 ? '' : 'none';
    // every gate at its place beside the cell
    for (const k of ['f', 'i', 'g', 'o']) {
      const v = this.gates[k];
      v.show(true);
      v.set(s[k]);
      v.fade(1);
      v.pos(P[k].x, P[k].y);
    }
    const o = this.O[t];
    o.show(true);
    o.flag('current', true);
    this.outputLabel.style.opacity = 1;
    this.flowOut.style.display = '';
    const end = { x: o.x + this.cell / 2, y: Y.out + this.ho + 8 };
    this.flowOut.setAttribute('d', `M${P.h.x + 8} ${P.h.y - 30} V${end.y + 30} H${end.x} V${end.y}`);
    const tok = this.tokens[t];
    const mid = (v) => v.x + this.cell / 2;
    this.trails.forEach((v, j) => {
      const sp = this._splitPos(t, j);
      v.range = 1;
      v.set(s[this.splitKeys[j]]);
      v.pos(sp.x, sp.y);
      v.fade(0.4);
      this._flow(this.flowUp[j], { x: mid(tok), y: Y.tok - 8 }, { x: sp.x + this.cell / 2, y: sp.y + v.h + 7 });
      const a = { x: mid(v), y: v.y - 8 };
      const e = { x: P[this.splitKeys[j]].x + 8, y: this.boxR.y1 + 2 };
      const lane = Y.split - 14 - j * 5;
      this.flowTo[j].setAttribute('d', `M${a.x} ${a.y} C${a.x} ${lane} ${e.x} ${lane} ${e.x} ${e.y}`);
    });
    // the previous h feeds the next gates
    this.flowH.style.display = '';
    const sp = this._splitPos(t, 0);
    this.flowH.setAttribute('d', `M${this.boxR.x1 + 4} ${P.h.y + this.hx / 2} H${this.boxR.x1 + 30} V${sp.y - 30} H${sp.x - 20}`);
    return { caption: '', captionOpacity: 0 };
  }

  describe({ kind, i }) {
    const t = this.cur?.t ?? 0;
    const s = this.steps[t];
    const esc = (x) => x.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
    const word = (j) => `“${esc(this.steps[j].word)}”`;
    const d = this.d;
    const gate = (name, eq, what) => ({ title: `${name} for ${word(t)}`, html: `${eq}, from the token x and the previous output h. ${what}` });
    switch (kind) {
      case 'box':
        return { title: `Memory: fixed size, ${stateSize(this.spec)} numbers`, html: `The cell c (${d} numbers) and the last output h (${d}). Real LSTMs use hundreds to thousands per layer; nothing grows with the text.`, chart: true };
      case 'x':
        return { title: `Token vector of ${word(i)}`, html: 'The input to this layer: the embedding of the word.' };
      case 'f':
        return gate('Forget gate', 'f = σ(W<sub>f</sub> [x; h] + b<sub>f</sub>)', 'Between 0 and 1 for each number in the cell: the fraction kept (Gers et al. 2000 added this gate). Mamba-2 keeps one fraction for the whole state; here every number has its own.');
      case 'i':
        return gate('Input gate', 'i = σ(W<sub>i</sub> [x; h] + b<sub>i</sub>)', 'How much of the candidate to write into each number.');
      case 'g':
        return gate('Candidate', 'g = tanh(W<sub>g</sub> [x; h] + b<sub>g</sub>)', 'The new content, between −1 and 1.');
      case 'o':
        return gate('Output gate', 'o = σ(W<sub>o</sub> [x; h] + b<sub>o</sub>)', 'How much of each squashed cell number to show.');
      case 'ig':
        return { title: `Write for ${word(t)}`, html: 'i ⊙ g, added to the cell: c ← f ⊙ c + i ⊙ g.' };
      case 'tc':
        return { title: 'Squashed cell', html: 'tanh(c), between −1 and 1, before the output gate.' };
      case 'c':
        return { title: 'Cell c', html: `c ← f ⊙ c + i ⊙ g: forget part of each number, then add the gated candidate. ${d} numbers, the whole memory of the past (Hochreiter & Schmidhuber 1997).` };
      case 'h':
        return { title: 'Output h', html: 'h = o ⊙ tanh(c). It is this token’s output, and it goes back into the next token’s gates.' };
      case 'so':
        return { title: `Output for ${word(i)}`, html: 'h for this token: the cell, squashed and gated.' };
    }
    return { title: '' };
  }
}
