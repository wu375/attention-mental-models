// Trellis: two fixed-size slot memories on the shared layout. Tokens, the q/k/v split,
// outputs and cameras are the same as for the other methods; the memory is
//
//   output   o_0 o_1 …
//   ┌ slot memory ───────────────────────────────────────────────┐
//   │  key memory MK      φ(MK k)   α    φ(MV v)   value memory MV │   rows: the same m slots
//   │  (slots × key)      ↑ guess  code   guess ↑  (slots × value) │
//   │     k / q below                          v below            │
//   └────────────────────────────────────────────────────────────┘
//            q  k  v  α        α = W_α x: the slot code both memories regress onto
//   tokens   x_0 x_1 …
//
// Write (each memory, one gradient step per token): guess the slot code from the key
// (or value), take the error, retain a fraction β of the memory and subtract γ u kᵀ.
// Read: the query scores the key slots, ŷ = MK q; s = LN(SiLU(ŷ)) weighs the value slots;
// y = φ(MVᵀ s).

import { Scene } from './scene.js';
import { el, Vec, Grid, vecHeight, setCellSize, lerpCam } from './svg.js';
import { span, buildTimeline } from './timeline.js';
import { clamp, lerp, lerpArr, lerpMat } from './math.js';
import { stateSize } from './model.js';

const DIM = 0.22;
const PITCH = 19;
const MS = { intro: 4800, focus: 2400, project: 4200, predict: 6500, append: 7500, vpredict: 6000, vappend: 6500, score: 6000, mix: 6000, outro: 5000 };
const pace = (t) => (t < 2 ? 1 : 0.6);
const pct = (x) => `${Math.round(x * 100)}%`;
const f2 = (x) => x.toFixed(2).replace('-', '−');

const FIRST = {
  intro: 'Trellis keeps a few slots instead of every token: keys and values are compressed as they arrive',
  focus: 'Each token is written into both slot memories',
  project: 'A query, key and value, plus α: a slot code saying which slots this token belongs to',
  predict: 'The key memory guesses the slot code from the key; the guess is compared with α',
  append: 'One gradient step: retain part of the memory, then correct the slots along this key',
  vpredict: 'The value memory guesses the same slot code from the value',
  vappend: 'The value memory takes the same kind of step toward α',
  score: 'To read, the query scores the key slots; the scores are normalized into slot weights',
  mix: 'The slot weights mix the value slots into the output',
  outro: 'Four slots per memory, whatever the length: tokens are compressed, not stored',
};
const LATER = {
  project: 'Query, key, value and slot code',
  predict: 'Key memory: guess the slot code',
  append: 'Correct the key slots',
  vpredict: 'Value memory: guess the slot code',
  vappend: 'Correct the value slots',
  score: 'Score the key slots',
  mix: 'Mix the value slots',
};

export class SlotScene extends Scene {
  load(steps, spec) {
    this.steps = steps;
    this.spec = spec;
    this.kind = spec.kind;
    this.multi = false;
    this.mla = false;
    this.beats = ['focus', 'project', 'predict', 'append', 'vpredict', 'vappend', 'score', 'mix'];
    this.BI = Object.fromEntries(this.beats.map((b, i) => [b, i]));
    this.LAST = this.beats.length - 1;
    this.K = [];
    this.V = [];
    this.C = [];
    setCellSize(16);
    this.cell = 16;
    const d = (this.d = spec.H * spec.dh);
    const m = (this.m = spec.slots);
    this.hx = vecHeight(d);
    this.hm = vecHeight(m);
    this.ho = this.hx;
    this.splitH = this.hx;
    const Y = (this.Y = { out: 20, split: 600, tok: 740, word: 878 });

    this.world.replaceChildren();
    this.world.setAttribute('class', '');
    const T = steps.length;
    const wide = this.W >= 1000;
    this.pitch = clamp((this.W - 220 - (wide ? 0 : 50)) / Math.max(T, 1), wide ? 84 : 60, 130);
    this.x0 = this.W / 2 - ((T - 1) * this.pitch) / 2 - this.cell / 2;
    const cx = wide ? this.W / 2 - 100 : this.W / 2 + 20;
    const MY = (this.MY = 330);
    const gw = d * PITCH - 3;

    // geometry: key memory, its guess, the slot code, the value guess, value memory
    const P = (this.P = {});
    P.MK = { x: cx - 250, y: MY };
    P.pK = { x: P.MK.x + gw + 16, y: MY };
    P.alpha = { x: P.pK.x + 42, y: MY };
    P.pV = { x: P.alpha.x + 42, y: MY };
    P.MV = { x: P.pV.x + 32, y: MY };
    P.kSlot = { x: P.MK.x, y: MY + this.hm + 16 };
    P.vSlot = { x: P.MV.x, y: MY + this.hm + 16 };
    P.yTop = { x: P.MV.x, y: MY - 44 };
    this.boxR = { x0: P.MK.x - 22, y0: MY - 64, x1: P.MV.x + gw + 22, y1: MY + this.hm + 58 };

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
    this.boxLabel = text(boxLayer, x0 + 12, y0 - 12, 'slot memory', 'row-label box-name');
    el('tspan', { class: 'box-rate', dx: 12 }, this.boxLabel).textContent = '(fixed size)';
    hover(boxRect, { kind: 'box' });
    hover(this.boxLabel, { kind: 'box' });
    this.keepNote = text(boxLayer, P.MK.x, MY - 16, '', 'mem-note');
    this.keepNoteV = text(boxLayer, P.MV.x, MY - 16, '', 'mem-note');

    const top = (f) => Math.max(1e-6, ...steps.flatMap((s) => f(s).flat(Infinity).map(Math.abs)));
    const R = {
      q: top((s) => [s.q]), k: top((s) => [s.k]), v: top((s) => [s.v]), o: top((s) => [s.o]),
      alpha: top((s) => [s.alpha, s.kp.pred, s.vp.pred]),
      u: top((s) => [s.kp.u, s.vp.u]),
      MK: 0.7 * top((s) => [s.MK]),
      MV: 0.7 * top((s) => [s.MV]),
      yhat: top((s) => [s.yhat]),
      sw: top((s) => [s.sw]),
    };
    this.R = R;

    const grid = (pos, info, label, range) => {
      const g = new Grid(memLayer, m, d);
      g.pos(pos.x, pos.y);
      g.range = range;
      hover(g.g, info);
      text(memLayer, pos.x + gw / 2, MY + this.hm + 52, label, 'mem-note', 'middle');
      return g;
    };
    this.MKg = grid(P.MK, { kind: 'MK' }, 'key memory', R.MK);
    this.MVg = grid(P.MV, { kind: 'MV' }, 'value memory', R.MV);
    const slotLabel = text(memLayer, P.MK.x - 12, MY + this.hm / 2 + 5, 'slots', 'mem-note', 'end');
    hover(slotLabel, { kind: 'slots' });

    const vec = (layer, dd, role, range, info) => {
      const v = new Vec(layer, { d: dd, role, keepLabel: ['q', 'k', 'v'].includes(role) });
      v.range = range;
      if (info) hover(v.g, info);
      return v;
    };
    // the slot code in the middle, and each memory's guess beside it
    this.aCode = vec(memLayer, m, 'c', R.alpha, { kind: 'alpha' });
    this.aCode.letter.textContent = 'α';
    this.aCode.pos(P.alpha.x, P.alpha.y);
    this.pKv = vec(memLayer, m, 'o', R.alpha, { kind: 'pK' });
    this.pKv.pos(P.pK.x, P.pK.y);
    this.pVv = vec(memLayer, m, 'o', R.alpha, { kind: 'pV' });
    this.pVv.pos(P.pV.x, P.pV.y);
    this.pKlabel = text(memLayer, P.pK.x + 8, MY - 12, '', 'mem-note', 'middle');
    this.pVlabel = text(memLayer, P.pV.x + 8, MY - 12, '', 'mem-note', 'middle');

    // outputs and tokens
    this.outputLabel = text(outLayer, this.colX(0) - 28, Y.out + this.ho / 2 + 4, 'output', 'row-label', 'end');
    this.O = steps.map((s, i) => {
      const v = vec(outLayer, d, 'o', R.o, { kind: 'so', i });
      v.set(s.o);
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

    // the current token's projections: q, k, v and the slot code α
    this.fq = vec(floatLayer, d, 'q', R.q, { kind: 'q' });
    this.fk = vec(floatLayer, d, 'k', R.k, { kind: 'k' });
    this.fv = vec(floatLayer, d, 'v', R.v, { kind: 'v' });
    this.fa = vec(floatLayer, m, 'c', R.alpha, { kind: 'alpha' });
    this.fa.letter.textContent = 'α';
    this.split = [this.fq, this.fk, this.fv, this.fa];
    this.splitKeys = ['q', 'k', 'v', 'alpha'];
    this.splitOff = [-51, -17, 17, 51];
    this.morph = true;
    this.xcopies = [];
    this.yv = vec(floatLayer, d, 'o', R.o, { kind: 'out' });
    this.yv.flag('cached', true);

    // overview bubble
    this.bubble = el('foreignObject', { x: this.W - 320, y: 220, width: 290, height: 400, class: 'write-guide' }, L('bubble'));
    const body = document.createElementNS('http://www.w3.org/1999/xhtml', 'div');
    body.className = 'write-guide-body summary neuron-bubble';
    body.innerHTML = `<div class="wg-title">Slots learned at test time</div><div class="wg-intro">Keys are compressed into ${m} slots by gradient descent toward a learned slot code α; values into ${m} matching slots toward the same code. A query scores the key slots, then mixes the value slots, like attention over a cache that never grows.</div>`;
    this.bubble.appendChild(body);

    this._buildPoster(posterLayer, spec);
    this.trails[3].letter.textContent = 'α';
    this.flowOut = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, posterLayer);
    this.flowRead = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, posterLayer);

    const list = [{ id: 'intro', t: 0, dur: MS.intro }];
    steps.forEach((_, t) => this.beats.forEach((id) => list.push({ id, t, dur: MS[id] * pace(t) })));
    list.push({ id: 'outro', t: T - 1, dur: MS.outro });
    this.tl = buildTimeline(list);
    return this.tl;
  }

  caption(id, t) {
    if (id === 'intro' || id === 'outro') return FIRST[id];
    if (id === 'focus' && t > 0) return `Next: “${this.steps[t].word}”`;
    if (t < 2) return FIRST[id];
    return LATER[id] ?? FIRST[id];
  }

  _done(id, b) {
    return this.BI[id] != null && b >= this.BI[id];
  }

  _place(v, slot, flat) {
    v.turn(flat ? -90 : 0);
    v.pos(slot.x, slot.y);
  }

  _fly(v, t, j, slot, e, flat) {
    const sp = this._splitPos(t, j);
    v.show(true);
    v.turn(flat ? -90 * e : 0);
    v.pos(lerp(sp.x, slot.x, e), lerp(sp.y, slot.y, e));
  }

  _colWeights(x) {
    const mx = Math.max(...x.map(Math.abs));
    return x.map((u) => 0.2 + 0.8 * (Math.abs(u) / mx));
  }

  _label(n, str, o) {
    n.textContent = str;
    n.style.opacity = o;
  }

  renderState(t, b) {
    const s = this.steps[t];
    const Y = this.Y;
    const P = this.P;
    const intro = b === -1;
    this.poster.style.display = 'none';
    this.flowOut.style.display = 'none';
    this.flowRead.style.display = 'none';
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

    this.MKg.set(this._done('append', b) ? s.MK : s.MK0);
    this.MVg.set(this._done('vappend', b) ? s.MV : s.MV0);
    [this.MKg, this.MVg].forEach((g) => { g.columns(null); g.rowWeights(null); g.flash(0); });
    this.keepNote.style.opacity = 0;
    this.keepNoteV.style.opacity = 0;

    // projections wait at the split until they are used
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
    this.fq.show(waiting && b < this.BI.score);
    this.fk.show(waiting && b < this.BI.predict);
    this.fv.show(waiting && b < this.BI.vpredict);
    this.fa.show(waiting && b < this.BI.predict);
    // the slot code sits between the memories while they learn
    const learning = this._done('predict', b) && !this._done('vappend', b);
    this.aCode.set(s.alpha);
    this.aCode.show(learning);
    // after a guess: the key (or value) under its memory, the error beside it
    const kErr = this._done('predict', b) && !this._done('append', b);
    const vErr = this._done('vpredict', b) && !this._done('vappend', b);
    if (kErr) { this.fk.show(true); this._place(this.fk, P.kSlot, true); }
    if (vErr) { this.fv.show(true); this._place(this.fv, P.vSlot, true); }
    this.pKv.range = this.R.u;
    this.pKv.set(s.kp.u);
    this.pKv.show(kErr);
    this.pKv.fade(1);
    this._label(this.pKlabel, 'error', kErr ? 1 : 0);
    this.pVv.range = this.R.u;
    this.pVv.set(s.vp.u);
    this.pVv.show(vErr);
    this.pVv.fade(1);
    this._label(this.pVlabel, 'error', vErr ? 1 : 0);
    // after scoring: the slot weights beside the key memory
    const scored = this._done('score', b) && !this._done('mix', b);
    if (scored) {
      this.pKv.range = this.R.sw;
      this.pKv.set(s.sw);
      this.pKv.show(true);
      this._label(this.pKlabel, 's', 1);
    }
    this.yv.show(false);
    this.yv.turn(0);
  }

  // ---------- cameras ----------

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

  // ---------- beats ----------

  _closeRead() {}

  apply_focus(t, p) {
    super.apply_focus(t, p);
    if (t === 0) for (const g of [this.boxG, this.memLayer]) g.style.opacity = span(p, 0.3, 0.8);
  }

  _settle(p) {
    this.camera.set(lerpCam(this.camFocus(this.cur.t), this.camOverview(), span(p, 0, 0.22)));
  }

  // one pass: the memory guesses α from its input, and the guess turns into the error
  _guess(t, p, which) {
    const s = this.steps[t];
    const P = this.P;
    const key = which === 'k';
    const pass = key ? s.kp : s.vp;
    const g = key ? this.MKg : this.MVg;
    const pv = key ? this.pKv : this.pVv;
    const lab = key ? this.pKlabel : this.pVlabel;
    this._fly(key ? this.fk : this.fv, t, key ? 1 : 2, key ? P.kSlot : P.vSlot, span(p, 0.04, 0.3), true);
    if (key) this._fly(this.fa, t, 3, P.alpha, span(p, 0.08, 0.34), false);
    if (key) this.fa.show(p < 0.34);
    this.aCode.show(key ? p >= 0.34 : true);
    this.aCode.set(s.alpha);
    const ask = span(p, 0.32, 0.44) * (1 - span(p, 0.8, 0.92));
    g.columns(this._colWeights(key ? s.k : s.v).map((x) => lerp(1, x, ask)));
    const guess = span(p, 0.44, 0.58);
    const toErr = span(p, 0.66, 0.84);
    pv.show(guess > 0);
    pv.range = toErr > 0 ? this.R.u : this.R.alpha;
    pv.set(toErr > 0 ? lerpArr(pass.pred, pass.u, toErr) : pass.pred);
    pv.fade(guess);
    this._label(lab, toErr > 0.5 ? 'error' : 'guess', guess);
  }

  _write(t, p, which) {
    const s = this.steps[t];
    const key = which === 'k';
    const pass = key ? s.kp : s.vp;
    const g = key ? this.MKg : this.MVg;
    const M0 = key ? s.MK0 : s.MV0;
    const note = key ? this.keepNote : this.keepNoteV;
    // retain a fraction of every number, then subtract γ u kᵀ along the input
    const keep = span(p, 0.12, 0.42);
    const add = span(p, 0.55, 0.88);
    g.set(add > 0 ? lerpMat(pass.retained, pass.next, add) : lerpMat(M0, pass.retained, keep));
    g.flash(span(p, 0.52, 0.58) * (1 - span(p, 0.86, 0.92)));
    note.textContent = add > 0 ? `γ = ${f2(s.gamma)}` : `retain ${pct(s.beta)}`;
    note.style.opacity = span(p, 0.06, 0.16) * (1 - span(p, 0.9, 1));
    const leave = 1 - span(p, 0.86, 0.96);
    (key ? this.fk : this.fv).fade(leave);
    (key ? this.pKv : this.pVv).fade(leave);
    (key ? this.pKlabel : this.pVlabel).style.opacity = leave;
    if (!key) this.aCode.fade(leave);
    if (key) this.memN = t + span(p, 0.55, 0.88);
  }

  apply_predict(t, p) {
    this._settle(p);
    this._guess(t, p, 'k');
  }
  apply_append(t, p) {
    this._write(t, p, 'k');
  }
  apply_vpredict(t, p) {
    this._guess(t, p, 'v');
  }
  apply_vappend(t, p) {
    this._write(t, p, 'v');
  }

  apply_score(t, p) {
    const s = this.steps[t];
    const P = this.P;
    this.aCode.show(false);
    this._fly(this.fq, t, 0, P.kSlot, span(p, 0.04, 0.32), true);
    const ask = span(p, 0.32, 0.44) * (1 - span(p, 0.84, 0.95));
    this.MKg.columns(this._colWeights(s.q).map((x) => lerp(1, x, ask)));
    const show = span(p, 0.44, 0.56);
    const norm = span(p, 0.66, 0.84);
    this.pKv.show(show > 0);
    this.pKv.range = norm > 0 ? this.R.sw : this.R.yhat;
    this.pKv.set(norm > 0 ? lerpArr(s.yhat, s.sw, norm) : s.yhat);
    this.pKv.fade(show);
    this._label(this.pKlabel, norm > 0.5 ? 's' : 'scores', show);
    this.fq.fade(1 - span(p, 0.86, 0.96));
  }

  apply_mix(t, p) {
    const s = this.steps[t];
    const P = this.P;
    // the slot weights move beside the value memory and weigh its rows
    const go = span(p, 0.04, 0.26);
    this.pKv.show(true);
    this.pKv.range = this.R.sw;
    this.pKv.set(s.sw);
    this.pKv.pos(lerp(P.pK.x, P.pV.x, go), P.pK.y);
    this.pKlabel.setAttribute('x', lerp(P.pK.x, P.pV.x, go) + 8);
    this._label(this.pKlabel, 's', 1 - span(p, 0.8, 0.9));
    const w = span(p, 0.28, 0.4) * (1 - span(p, 0.8, 0.92));
    const mx = Math.max(...s.sw.map(Math.abs));
    this.MVg.rowWeights(s.sw.map((x) => lerp(1, 0.15 + 0.85 * Math.abs(x) / mx, w)));
    const appear = span(p, 0.42, 0.56);
    const fly = span(p, 0.66, 0.94);
    const o = this.O[t];
    this.yv.show(appear > 0 && p < 0.97);
    this.yv.set(s.o);
    this.yv.fade(appear);
    this.yv.turn(-90 * (1 - fly));
    this.yv.pos(lerp(P.yTop.x, o.x, fly), lerp(P.yTop.y, o.y, fly));
    this.pKv.fade(1 - span(p, 0.8, 0.9));
    o.show(p >= 0.97);
    o.flag('current', p >= 0.97);
    this.outputLabel.style.opacity = t > 0 ? 1 : span(p, 0.8, 0.97);
  }

  renderStateReset() {
    this.pKlabel.setAttribute('x', this.P.pK.x + 8);
    this.pKv.pos(this.P.pK.x, this.P.pK.y);
  }

  drawBeat(id, t, p) {
    this.renderStateReset();
    return super.drawBeat(id, t, p);
  }

  applyOutro(p) {
    const T = this.T;
    this.O[T - 1].flag('current', p < 0.05);
    this.tokens[T - 1].flag('current', p < 0.05);
    const c = this.camOverview();
    this.camera.set(lerpCam(c, { ...c, s: c.s * 0.95 }, span(p, 0.2, 1)));
  }

  // ---------- overview ----------

  drawOverview(t = this.posterToken(), cam = null) {
    const s = this.steps[t];
    const P = this.P;
    const Y = this.Y;
    this.inspecting = null;
    this.renderStateReset();
    this.renderState(t, this.BI.score);
    this.cur = { id: 'overview', t };
    this.camera.set(cam ?? this.camPoster());
    this.poster.style.display = '';
    this.bubble.style.display = this.W >= 1000 ? '' : 'none';
    // the read: query under the key memory, slot weights, value rows weighted, result above
    this.fq.show(true);
    this._place(this.fq, P.kSlot, true);
    this.MKg.columns(this._colWeights(s.q));
    this.aCode.show(true);
    this.aCode.set(s.alpha);
    const mx = Math.max(...s.sw.map(Math.abs));
    this.MVg.rowWeights(s.sw.map((x) => 0.15 + 0.85 * Math.abs(x) / mx));
    this.pVv.show(true);
    this.pVv.range = this.R.sw;
    this.pVv.set(s.sw);
    this._label(this.pVlabel, 's', 1);
    this.yv.show(true);
    this.yv.fade(1);
    this.yv.set(s.o);
    this._place(this.yv, P.yTop, true);
    const o = this.O[t];
    o.show(true);
    o.flag('current', true);
    this.outputLabel.style.opacity = 1;
    this.flowOut.style.display = '';
    const end = { x: o.x + this.cell / 2, y: Y.out + this.ho + 8 };
    const start = { x: P.yTop.x + this.yv.box.w + 6, y: P.yTop.y + 8 };
    this.flowOut.setAttribute('d', `M${start.x} ${start.y} H${start.x + 30} V${end.y + 26} H${end.x} V${end.y}`);
    // the slot weights come from the key memory's scores (shown once, beside the value slots they weigh)
    this.pKv.show(false);
    this._label(this.pKlabel, '', 0);
    this.flowRead.style.display = '';
    this.flowRead.setAttribute('d', `M${P.MK.x + this.hx + 2} ${P.MK.y + this.hm + 10} C${P.pK.x + 30} ${P.MK.y + this.hm + 30} ${P.pV.x + 8} ${P.pV.y + this.hm + 34} ${P.pV.x + 8} ${P.pV.y + this.hm + 8}`);

    // where the projections came from, and where they went
    const tok = this.tokens[t];
    const mid = (v) => v.x + this.cell / 2;
    this.trails.forEach((v, j) => {
      const sp = { x: Math.min(this.colX(t), this.W - 520) + this.splitOff[j], y: Y.split };
      v.range = this.split[j].range;
      v.set(s[this.splitKeys[j]]);
      v.pos(sp.x, sp.y + (this.splitH - v.h) / 2);
      v.fade(0.4);
      this._flow(this.flowUp[j], { x: mid(tok), y: Y.tok - 8 }, { x: sp.x + this.cell / 2, y: sp.y + this.splitH + 7 });
    });
    const from = (j) => ({ x: mid(this.trails[j]), y: this.trails[j].y - 8 });
    const dest = [
      { x: P.kSlot.x + this.hx / 2, y: P.kSlot.y + this.cell + 8 },
      { x: P.kSlot.x + this.hx - 6, y: this.boxR.y1 + 2 },
      { x: P.vSlot.x + this.hx / 2, y: this.boxR.y1 + 2 },
      { x: P.alpha.x + 8, y: this.boxR.y1 + 2 },
    ];
    dest.forEach((e, j) => {
      const a = from(j);
      const lane = Y.split - 14 - j * 5;
      this.flowTo[j].setAttribute('d', `M${a.x} ${a.y} C${a.x} ${lane} ${e.x} ${lane} ${e.x} ${e.y}`);
    });
    return { caption: '', captionOpacity: 0 };
  }

  // ---------- hover ----------

  describe({ kind, i }) {
    const t = this.cur?.t ?? 0;
    const s = this.steps[t];
    const esc = (x) => x.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
    const word = (j) => `“${esc(this.steps[j].word)}”`;
    const m = this.m;
    const d = this.d;
    switch (kind) {
      case 'box': {
        const size = stateSize(this.spec);
        return { title: `Slot memory: fixed size, ${size} numbers`, html: `Two ${m} × ${d} memories: ${m} key slots and ${m} value slots. ${size} numbers whether the text is 10 tokens long or a million. The paper uses 64 slots per memory.`, chart: true };
      }
      case 'x':
        return { title: `Token vector of ${word(i)}`, html: 'The input to this layer: the embedding of the word.' };
      case 'q':
        return { title: `Query of ${word(t)}`, html: 'q = SiLU(W<sub>q</sub> x), scaled to length 1 here (the paper does not say). The short convolution before it is left out.' };
      case 'k':
        return { title: `Key of ${word(t)}`, html: 'k = SiLU(W<sub>k</sub> x), scaled to length 1 here so one gradient step cannot overshoot: the input of the key memory.' };
      case 'v':
        return { title: `Value of ${word(t)}`, html: 'v = SiLU(W<sub>v</sub> x), scaled to length 1 here: the input of the value memory.' };
      case 'alpha':
        return { title: `Slot code of ${word(t)}`, html: `α = W<sub>α</sub> x, one number per slot: which slots this token should land in. It is the target of both memories, so a key and its value are filed under the same slots (Karami et al. 2025, eq. 4).` };
      case 'slots':
        return { title: 'Slots', html: `Each row is a slot. Row r of the key memory and row r of the value memory belong together, like one entry of a KV cache that is rewritten instead of appended to.` };
      case 'MK':
        return { title: 'Key memory', html: `M<sup>K</sup>, ${m} slots × ${d} key numbers. Each token: u = φ′(M k) ⊙ (φ(M k) − α), then M ← β M − γ u k<sup>T</sup>: one gradient step on ½‖φ(M k) − α‖² with weight decay (eqs. 4-8). For ${word(t)}: β = ${f2(s.beta)}, γ = ${f2(s.gamma)}, loss ${f2(s.kp.loss)} → ${f2(s.kp.lossAfter)}. φ is not named in the paper; SiLU here.` };
      case 'MV':
        return { title: 'Value memory', html: `M<sup>V</sup>, ${m} slots × ${d} value numbers, trained the same way toward the same α, with the value as input. Read transposed: y = φ(M<sup>V T</sup> s). For ${word(t)}: loss ${f2(s.vp.loss)} → ${f2(s.vp.lossAfter)}.` };
      case 'pK':
        return this.cur?.id === 'score' || this.cur?.id === 'mix' || this.cur?.id === 'overview'
          ? { title: `Slot weights for ${word(t)}`, html: 's = LN(SiLU(M<sup>K</sup> q)): one score per slot, normalized by LayerNorm rather than softmax, so weights can be negative (the paper finds softmax too spiky with few slots).' }
          : { title: `Key memory’s guess for ${word(t)}`, html: 'φ(M<sup>K</sup> k) is the guessed slot code; the error compares it with α, scaled by φ′.' };
      case 'pV':
        return this.cur?.id === 'overview'
          ? { title: `Slot weights for ${word(t)}`, html: 'The same weights s, applied to the value slots.' }
          : { title: `Value memory’s guess for ${word(t)}`, html: 'φ(M<sup>V</sup> v), compared with the same α.' };
      case 'out':
        return { title: `Read result for ${word(t)}`, html: 'y = φ(M<sup>V T</sup> s): the value slots weighted by s. The output norm and gate are left out.' };
      case 'so':
        return { title: `Output for ${word(i)}`, html: `What the query of ${word(i)} read from the slots, right after ${word(i)} was written.` };
    }
    return { title: '' };
  }
}
