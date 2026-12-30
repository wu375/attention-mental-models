// Neural Turing Machine on the shared layout. Tokens, outputs and cameras are the same; the
// split makes a read key, a write key, and the write's erase and add vectors. The memory is
//
//   output   y_0 y_1 …
//   ┌ memory ─────────────────────────────────┐
//   │              r   (the last read)          │
//   │   write   ┌ M: N rows × W ┐   read         │   orange columns: each head's weight per row
//   │   ▮ 0%    │               │   ▮ 12%        │
//   │   ▮ 97%   │               │   ▮ 40%        │
//   │              key / e / a below            │
//   └─────────────────────────────────────────┘
//            q  k  e  a       from the controller, which sees x and the last read r
//   tokens   x_0 x_1 …
//
// Order as in Collier & Beel's ntm.py: both heads address the memory as it was, the read
// happens first, then erase and add.

import { Scene } from './scene.js';
import { el, Vec, Grid, vecHeight, setCellSize, lerpCam, WEIGHT } from './svg.js';
import { span, buildTimeline } from './timeline.js';
import { clamp, lerp, lerpArr, lerpMat } from './math.js';
import { stateSize } from './model.js';
import { NTM_SIZE } from './ntm-model.js';

const DIM = 0.22;
const PITCH = 19;
const MS = { intro: 4800, focus: 2400, project: 4600, score: 8000, read: 4500, waddress: 7000, erase: 5000, write: 5000, mix: 5000, outro: 5000 };
const pace = (t) => (t < 2 ? 1 : 0.6);
const pct = (x) => `${Math.round(x * 100)}%`;
const f1 = (x) => x.toFixed(1);

const FIRST = {
  intro: 'A Neural Turing Machine keeps a table of rows; soft heads read and write it',
  focus: 'Each token, with the last vector read, drives a small controller network',
  project: 'From x and the last read: a read key q, a write key k, erase e and add a',
  score: 'The read head puts a weight on every row: by content, then a step, then sharpened',
  read: 'The read is the rows mixed by the read weights',
  waddress: 'The write head finds its rows the same way; here it mostly steps one row on',
  erase: 'Erase: each row loses part of its numbers, in proportion to its weight',
  write: 'Add: each row gains a, in proportion to its weight',
  mix: 'The read makes the output, and goes back to the controller for the next token',
  outro: 'Fixed size: six rows of six numbers, however long the text',
};
const LATER = { project: 'Keys, erase and add', score: 'Read head: where to look', read: 'Read the rows', waddress: 'Write head: where to write', erase: 'Erase', write: 'Add', mix: 'Output' };

export class TapeScene extends Scene {
  load(steps, spec) {
    this.steps = steps;
    this.spec = spec;
    this.kind = spec.kind;
    this.multi = false;
    this.mla = false;
    this.beats = ['focus', 'project', 'score', 'read', 'waddress', 'erase', 'write', 'mix'];
    this.BI = Object.fromEntries(this.beats.map((b, i) => [b, i]));
    this.LAST = this.beats.length - 1;
    this.K = [];
    this.V = [];
    this.C = [];
    setCellSize(16);
    this.cell = 16;
    const d = (this.d = spec.H * spec.dh);
    const { N, W } = NTM_SIZE;
    this.N = N;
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
    const MY = (this.MY = 340);
    const gw = (this.gw = W * PITCH - 3);
    const gh = (this.gh = N * PITCH - 3);
    const P = (this.P = {});
    P.M = { x: cx - gw / 2, y: MY };
    P.ww = { x: P.M.x - 34, y: MY };
    P.wr = { x: P.M.x + gw + 18, y: MY };
    P.r = { x: P.M.x, y: MY - 46 };
    P.bot = { x: P.M.x, y: MY + gh + 20 };
    this.boxR = { x0: P.ww.x - 104, y0: MY - 92, x1: P.wr.x + 16 + 62, y1: MY + gh + 78 };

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
    this.note = text(boxLayer, P.M.x + gw / 2, y1 - 12, '', 'mem-note', 'middle');
    this.sym = text(memLayer, 0, 0, '', 'wg-symbol', 'middle');

    const top = (f) => Math.max(1e-6, ...steps.flatMap((s) => f(s).flat(Infinity).map(Math.abs)));
    const R = { M: 0.8 * top((s) => [s.M]), r: top((s) => [s.r, s.rPrev]), o: top((s) => [s.y]), q: top((s) => [s.q, s.k]), a: top((s) => [s.a]) };
    this.R = R;
    // the memory: rows of numbers, each head's weights, and the last read
    this.grid = new Grid(memLayer, N, W);
    this.grid.range = R.M;
    this.grid.pos(P.M.x, P.M.y);
    hover(this.grid.g, { kind: 'M' });
    const column = (x, anchor, kind) => {
      const g = el('g', {}, memLayer);
      const cells = Array.from({ length: N }, (_, i) => el('rect', { x, y: MY + i * PITCH, width: 14, height: 16, rx: 3, fill: WEIGHT }, g));
      const labels = Array.from({ length: N }, (_, i) => text(g, anchor === 'end' ? x - 6 : x + 20, MY + i * PITCH + 13, '', 'wlabel weight', anchor));
      labels.forEach((l) => (l.style.textAnchor = anchor));
      hover(g, { kind });
      return { g, cells, labels };
    };
    this.colW = column(P.ww.x, 'end', 'ww');
    // which word wrote each row (its write weight there was at least half)
    this.rowLabels = Array.from({ length: N }, (_, i) => text(memLayer, P.ww.x - 50, MY + i * PITCH + 13, '', 'gate-pct', 'end'));
    this.colR = column(P.wr.x, 'start', 'wr');
    text(memLayer, P.ww.x + 7, MY - 12, 'write', 'row-label', 'middle');
    text(memLayer, P.wr.x + 7, MY - 12, 'read', 'row-label', 'middle');
    const vec = (layer, role, range, info, letter, flat) => {
      const v = new Vec(layer, { d, role, keepLabel: true });
      v.range = range;
      if (letter != null) v.letter.textContent = letter;
      if (info) hover(v.g, info);
      if (flat) v.turn(-90);
      return v;
    };
    this.rv = vec(memLayer, 'o', R.r, { kind: 'r' }, '', true);
    this.rv.pos(P.r.x, P.r.y);
    text(memLayer, P.r.x - 12, P.r.y + 13, 'r', 'memory-part-label', 'end');
    // the controller's outputs, split off the token
    this.parts = {
      q: vec(floatLayer, 'q', R.q, { kind: 'q' }, 'q'),
      k: vec(floatLayer, 'k', R.q, { kind: 'k' }, 'k'),
      e: vec(floatLayer, 'gate', 1, { kind: 'e' }, 'e'),
      a: vec(floatLayer, 'v', R.a, { kind: 'a' }, 'a'),
    };
    this.rc = vec(floatLayer, 'o', R.r, null, ''); // the last read on its way to the controller
    this.rc.g.style.pointerEvents = 'none';
    this.outV = vec(floatLayer, 'o', R.o, null, '');
    this.outV.flag('cached', true);

    this.outputLabel = text(outLayer, this.colX(0) - 28, Y.out + this.ho / 2 + 4, 'output', 'row-label', 'end');
    this.O = steps.map((s, i) => {
      const v = vec(outLayer, 'o', R.o, { kind: 'so', i }, '');
      v.set(s.y);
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
    this.splitKeys = ['q', 'k', 'e', 'a'];
    this.split = this.splitKeys.map((k) => this.parts[k]);
    this.splitOff = [-51, -17, 17, 51];
    this.morph = true;
    this.xcopies = [];

    this.bubble = el('foreignObject', { x: this.W - 320, y: 220, width: 290, height: 420, class: 'write-guide' }, L('bubble'));
    const body = document.createElementNS('http://www.w3.org/1999/xhtml', 'div');
    body.className = 'write-guide-body summary neuron-bubble';
    body.innerHTML = '<div class="wg-title">Soft heads on a table</div><div class="wg-intro">The memory is a few rows. A head never picks one row: it puts a weight on every row, found by content (which rows look like my key) or by location (one row on from last time). Reading mixes the rows by those weights; writing erases and adds in proportion to them, so everything stays differentiable.</div>';
    this.bubble.appendChild(body);

    this._buildPoster(posterLayer, spec);
    this.trails.forEach((v, j) => (v.letter.textContent = this.splitKeys[j]));
    this.flowOut = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, posterLayer);
    this.flowR = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, posterLayer);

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

  _weights(col, w, labels = true) {
    col.cells.forEach((c, i) => (c.style.fillOpacity = 0.06 + 0.94 * Math.sqrt(clamp(w[i], 0, 1))));
    col.labels.forEach((l, i) => (l.textContent = labels && w[i] >= 0.05 ? pct(w[i]) : ''));
  }

  renderState(t, b) {
    const s = this.steps[t];
    const Y = this.Y;
    const intro = b === -1;
    this.poster.style.display = 'none';
    this.flowOut.style.display = 'none';
    this.flowR.style.display = 'none';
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
    this.memN = t + (this._done('write', b) ? 1 : 0);
    this.grid.set(this._done('write', b) ? s.M : this._done('erase', b) ? s.Me : s.M0);
    this.grid.rowWeights(null);
    this.grid.flash(0);
    this._weights(this.colR, this._done('score', b) ? s.read.w : s.read.prev);
    this._weights(this.colW, this._done('waddress', b) ? s.write.w : s.write.prev);
    this.rv.set(this._done('read', b) ? s.r : s.rPrev);
    this._rowWords(this._done('write', b) ? t : t - 1);
    this.rv.fade(1);
    this.note.style.opacity = 0;
    this._symbol('', 0, 0, 0);
    const waiting = !intro && b >= this.BI.project;
    const used = { q: 'score', k: 'waddress', e: 'erase', a: 'write' };
    this.split.forEach((f, j) => {
      const key = this.splitKeys[j];
      f.set(s[key]);
      f.tint(1);
      f.fade(1);
      f.turn(0);
      f.scale(1);
      const sp = this._splitPos(t, j);
      f.pos(sp.x, sp.y);
      f.show(waiting && b < this.BI[used[key]]);
    });
    this.rc.show(false);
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
    return att ? att.posterToken([this]) : Math.min(4, this.T - 1);
  }

  _closeRead() {}

  apply_focus(t, p) {
    super.apply_focus(t, p);
    if (t === 0) for (const g of [this.boxG, this.memLayer]) g.style.opacity = span(p, 0.3, 0.8);
  }

  apply_project(t, p) {
    // the last read comes down to join the token; the controller turns both into the head outputs
    const s = this.steps[t];
    const sp = this._splitPos(t, 0);
    const down = span(p, 0.0, 0.3);
    this.rc.show(down > 0 && down < 1);
    this.rc.set(s.rPrev);
    this.rc.turn(-90 * (1 - down));
    this.rc.pos(lerp(this.P.r.x, sp.x - 40, down), lerp(this.P.r.y, sp.y, down));
    this.rc.fade(1 - span(p, 0.26, 0.32));
    super.apply_project(t, Math.max(0, (p - 0.25) / 0.75));
    if (p < 0.25) this.split.forEach((f) => f.show(false));
  }

  // a key, erase or add vector flies from the split and lies flat at a spot by the memory
  _fly(v, t, j, to, e) {
    const sp = this._splitPos(t, j);
    v.show(true);
    v.turn(-90 * e);
    v.pos(lerp(sp.x, to.x, e), lerp(sp.y, to.y, e));
  }

  // eqs. 5-9 in turn: content, interpolation, shift, sharpening
  _address(t, p, head, col, key, j, at) {
    const s = this.steps[t];
    const h = s[head];
    const fly = span(p, 0.02, 0.16);
    this._fly(this.parts[key], t, j, at, fly);
    this.parts[key].fade(1 - span(p, 0.34, 0.4));
    if (p >= 0.4) this.parts[key].show(false);
    const stages = [h.prev, h.wc, h.wg, h.wt, h.w];
    const cuts = [[0.18, 0.32], [0.4, 0.52], [0.6, 0.72], [0.8, 0.9]];
    let w = h.prev;
    cuts.forEach(([a, b], i) => {
      if (p >= a) w = lerpArr(stages[i], stages[i + 1], span(p, a, b));
    });
    this._weights(col, w);
    this.grid.flash(span(p, 0.16, 0.2) * (1 - span(p, 0.32, 0.38)));
    const sh = h.s;
    const notes = [
      [0.18, 'by content: rows like the key'],
      [0.4, `${pct(h.g)} content, ${pct(1 - h.g)} last weights`],
      [0.6, `step: back ${pct(sh[0])}, stay ${pct(sh[1])}, on ${pct(sh[2])}`],
      [0.8, 'sharpen'],
    ];
    const cur = [...notes].reverse().find(([a]) => p >= a);
    this.note.textContent = cur ? cur[1] : '';
    this.note.style.opacity = cur ? Math.min(span(p, cur[0], cur[0] + 0.04), 1 - span(p, 0.94, 1)) : 0;
  }

  apply_score(t, p) {
    this.camera.set(lerpCam(this.camFocus(t), this.camOverview(), span(p, 0, 0.14)));
    this._address(t, p, 'read', this.colR, 'q', 0, this.P.bot);
  }

  apply_read(t, p) {
    const s = this.steps[t];
    // the rows light up by the read weights, and their mix appears as r
    const on = span(p, 0.05, 0.3) * (1 - span(p, 0.85, 1));
    this.grid.rowWeights(s.read.w.map((w) => lerp(1, 0.12 + 0.88 * Math.sqrt(w / Math.max(...s.read.w)), on)));
    this.rv.set(lerpArr(s.rPrev, s.r, span(p, 0.35, 0.75)));
    this._symbol('Σ', this.P.r.x - 36, this.P.r.y + 14, span(p, 0.3, 0.38) * (1 - span(p, 0.8, 0.9)));
  }

  apply_waddress(t, p) {
    this._address(t, p, 'write', this.colW, 'k', 1, this.P.bot);
  }

  _edit(t, p, key, j, from, to) {
    const s = this.steps[t];
    this._fly(this.parts[key], t, j, this.P.bot, span(p, 0.02, 0.25));
    this.grid.rowWeights(s.write.w.map((w) => lerp(1, 0.25 + 0.75 * Math.sqrt(w), span(p, 0.25, 0.35) * (1 - span(p, 0.88, 0.98)))));
    this.grid.set(lerpMat(from, to, span(p, 0.4, 0.8)));
    this.grid.flash(span(p, 0.35, 0.42) * (1 - span(p, 0.85, 0.95)));
    this.parts[key].fade(1 - span(p, 0.82, 0.92));
    const i = s.write.w.indexOf(Math.max(...s.write.w));
    this.note.textContent = key === 'e' ? `row ${i + 1}: each number × (1 − ${pct(s.write.w[i])} × e)` : `row ${i + 1}: + ${pct(s.write.w[i])} × a`;
    this.note.style.opacity = span(p, 0.35, 0.42) * (1 - span(p, 0.9, 1));
  }

  apply_erase(t, p) {
    const s = this.steps[t];
    this._edit(t, p, 'e', 2, s.M0, s.Me);
  }

  _rowWords(upto, fresh = 1) {
    const words = Array(this.N).fill('');
    const last = Array(this.N).fill(-1);
    for (let j = 0; j <= upto; j++)
      this.steps[j].write.w.forEach((w, i) => {
        if (w >= 0.5) {
          words[i] = this.steps[j].word;
          last[i] = j;
        }
      });
    this.rowLabels.forEach((n, i) => {
      n.textContent = words[i];
      n.style.opacity = last[i] === upto ? fresh : 1;
    });
  }

  apply_write(t, p) {
    const s = this.steps[t];
    this._edit(t, p, 'a', 3, s.Me, s.M);
    if (p > 0.6) this._rowWords(t, span(p, 0.6, 0.8));
    this.memN = t + span(p, 0.4, 0.8);
  }

  apply_mix(t, p) {
    const s = this.steps[t];
    // y = W_y [h; r]: the read (with the controller's state) becomes the output
    const fly = span(p, 0.15, 0.8);
    const o = this.O[t];
    this.outV.show(fly > 0 && p < 0.97);
    this.outV.set(lerpArr(s.r.map((v) => (v * this.R.o) / this.R.r), s.y, span(p, 0.2, 0.6)));
    this.outV.turn(-90 * (1 - span(p, 0.15, 0.45)));
    this.outV.pos(lerp(this.P.r.x, o.x, fly), lerp(this.P.r.y, o.y, fly));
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
    const Y = this.Y;
    const P = this.P;
    this.inspecting = null;
    this.renderState(t, this.BI.mix);
    this.cur = { id: 'overview', t };
    this.camera.set(cam ?? this.camPoster());
    this.poster.style.display = '';
    this.bubble.style.display = this.W >= 1000 ? '' : 'none';
    const o = this.O[t];
    o.show(true);
    o.flag('current', true);
    this.outputLabel.style.opacity = 1;
    this.flowOut.style.display = '';
    const end = { x: o.x + this.cell / 2, y: Y.out + this.ho + 8 };
    this.flowOut.setAttribute('d', `M${P.r.x + this.gw / 2} ${P.r.y - 8} V${end.y + 40} H${end.x} V${end.y}`);
    const tok = this.tokens[t];
    const mid = (v) => v.x + this.cell / 2;
    const s = this.steps[t];
    // where each controller output goes: q to the read head, k to the write head, e and a to the rows
    const goes = [P.wr.x + 7, P.ww.x + 7, P.M.x + this.gw / 2 - 12, P.M.x + this.gw / 2 + 12];
    this.trails.forEach((v, j) => {
      const sp = this._splitPos(t, j);
      v.range = this.split[j].range;
      v.set(s[this.splitKeys[j]]);
      v.pos(sp.x, sp.y);
      v.fade(0.4);
      this._flow(this.flowUp[j], { x: mid(tok), y: Y.tok - 8 }, { x: sp.x + this.cell / 2, y: sp.y + v.h + 7 });
      const a = { x: mid(v), y: v.y - 8 };
      const e = { x: goes[j], y: this.boxR.y1 + 2 };
      const lane = Y.split - 14 - j * 5;
      this.flowTo[j].setAttribute('d', `M${a.x} ${a.y} C${a.x} ${lane} ${e.x} ${lane} ${e.x} ${e.y}`);
    });
    // the read goes back to the controller for the next token
    this.flowR.style.display = '';
    const sp = this._splitPos(t, 0);
    this.flowR.setAttribute('d', `M${this.boxR.x0 - 4} ${P.r.y + 8} H${this.boxR.x0 - 30} V${sp.y - 30} H${sp.x - 20}`);
    return { caption: '', captionOpacity: 0 };
  }

  describe({ kind, i }) {
    const t = this.cur?.t ?? 0;
    const s = this.steps[t];
    const esc = (x) => x.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
    const word = (j) => `“${esc(this.steps[j].word)}”`;
    const { N, W } = NTM_SIZE;
    const top = (w) => w.indexOf(Math.max(...w));
    const head = (h, name) =>
      `${name} weights for ${word(t)}: by content (β ${f1(h.beta)}), keeping ${pct(h.g)} of that and ${pct(1 - h.g)} of the last weights, shifted (back ${pct(h.s[0])}, stay ${pct(h.s[1])}, on ${pct(h.s[2])}), sharpened (γ ${f1(h.gamma)}). Most weight on row ${top(h.w) + 1}: ${pct(Math.max(...h.w))}.`;
    switch (kind) {
      case 'box':
        return {
          title: `Memory: fixed size, ${stateSize(this.spec)} numbers`,
          html: `${N} rows of ${W} numbers, the last read r (${W}) and each head’s last weights (${N} each). The paper used 128 rows of 20; nothing grows with the text. The Differentiable Neural Computer (Graves et al. 2016) adds a usage-based free list for writing and links that remember the order rows were written in, and drops the shift.`,
          chart: true,
        };
      case 'x':
        return { title: `Token vector of ${word(i)}`, html: 'With the last read r, the input to the controller.' };
      case 'q':
        return { title: `Read key for ${word(t)}`, html: 'k = tanh(·) from the controller. The read head compares it with every row (cosine similarity), so it finds rows by what they hold. The paper calls it k, like the write key; q here because it plays the query’s part.' };
      case 'k':
        return { title: `Write key for ${word(t)}`, html: 'The write head’s own key. Here the head mostly ignores it (its gate keeps the last weights) and steps one row on, the location-based mode.' };
      case 'e':
        return { title: `Erase vector for ${word(t)}`, html: 'e = σ(·), between 0 and 1: the fraction of each number a fully weighted row loses. M̃(i) = M(i) ⊙ (1 − w(i) e).' };
      case 'a':
        return { title: `Add vector for ${word(t)}`, html: 'a = tanh(·): what each row gains, scaled by its weight. M(i) = M̃(i) + w(i) a.' };
      case 'M':
        return { title: 'Memory rows', html: `${N} rows of ${W} numbers; the word at the left of a row is the token whose write put at least half its weight there. They start as the same tiny constant (Collier & Beel 2018 found this trains fastest), so until a row is written, content lookup cannot tell rows apart.` };
      case 'wr':
        return { title: 'Read weights', html: head(s.read, 'Read') + ' Read before this token’s write, from the memory as it was (Collier & Beel’s order; the paper does not fix one). Cosine similarity ignores size, so a row holding only faint traces of earlier soft writes can still match the key.' };
      case 'ww':
        return { title: 'Write weights', html: head(s.write, 'Write') };
      case 'r':
        return { title: 'Read vector r', html: 'r = Σ w(i) M(i): the rows mixed by the read weights. It feeds the output, and the controller at the next token.' };
      case 'so':
        return { title: `Output for ${word(i)}`, html: 'y = W [h; r]: from the controller’s state h and what was read.' };
    }
    return { title: '' };
  }
}
