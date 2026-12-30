// Three visits to the same attention head. Expand the cache being read and
// leave the others in sight. Only the third result enters the output row.
// The first two travel around the right edge and back to the SAME three maps.
import { Scene, fmtPct } from './scene.js';
import { el, Vec, Grid, WEIGHT, lerpCam } from './svg.js';
import { span, buildTimeline } from './timeline.js';
import { lerp, clamp, lerpArr } from './math.js';
import { loopMemory } from './loop-model.js';

const MS = {
  focus: 2400, project: 4200, append: 3200, score: 3100, softmax: 2700,
  read: 3400, loop2: 7700, attend2: 4300, read2: 3300, loop3: 6900, attend3: 4200, mix: 3800,
};
const FIRST = {
  intro: 'One attention block runs three times for each token',
  project: 'The token vector passes through three maps to make a query, a key and a value',
  append: 'Pass 1 stores its key and value in the first cache',
  score: 'The query scores every key in this cache, including its own',
  softmax: 'With only one token, its value gets all the weight',
  read: 'The weighted sum becomes a hidden vector for this token',
  loop2: 'Feed that vector through the same maps and store the new pair in the second cache',
  attend2: 'The new query reads only the keys from pass 2',
  read2: 'The second weighted sum is still for the same token',
  loop3: 'The second result goes back through the same maps one last time',
  attend3: 'Pass 3 uses its own keys and values too',
  mix: 'Only the third result goes to the output row',
  outro: 'One set of projections, three separate histories and one output per token',
};
const LATER = {
  project: 'Start with the token vector', append: 'Store the first pair', score: 'Score the first set of keys',
  softmax: 'Turn scores into weights', read: 'Form the first hidden vector',
  loop2: 'Same projections, second cache', attend2: 'Read the second cache', read2: 'Form the second hidden vector',
  loop3: 'Same projections, third cache', attend3: 'Read the third cache', mix: 'Send the third result up',
};
const names = { q: 'query', k: 'key', v: 'value' };
const sub = ['₀', '₁', '₂', '₃'];
const fmt = x => x.toFixed(2).replace('-', '−');
const text = (layer, x, y, value, cls = 'row-label', anchor = 'middle') => {
  const node = el('text', { x, y, 'text-anchor': anchor, class: cls }, layer);
  node.textContent = value;
  return node;
};
const opacity = (node, a) => {
  node.style.opacity = a;
  node.style.display = a > 0 ? '' : 'none';
};

export class LoopScene extends Scene {
  load(steps, spec) {
    // Retain Scene's projection vectors, output and token rows, score labels,
    // threads, flyers, title, poster, and hover handlers.
    super.load(steps, spec);
    this.hoverCol = null;
    const { W, T, Y, cell } = this;
    const wide = W >= 1000;
    const cx = W / 2;
    const d = spec.dh;
    const gap = this.gap = wide ? 20 : 14;
    const bigPitch = wide ? clamp(490 / T, 54, 84) : clamp(305 / T, 52, 64);
    const smallPitch = wide ? clamp(185 / T, 19, 39) : clamp(116 / T, 16, 28);
    this.bigW = Math.max(188, (T - 1) * bigPitch + 104);
    this.smallW = Math.max(100, (T - 1) * smallPitch + 46);
    const width = this.bigW + 2 * (this.smallW + gap);
    this.left = cx - width / 2;
    this.right = cx + width / 2;
    this.sideX = this.right + 43;
    // Reserve the upper right for the two transient results.
    this.pitch = Math.min(126, (width - 220) / Math.max(1, T - 1));
    this.x0 = cx - 90 - (T - 1) * this.pitch / 2 - cell / 2;
    Y.v = 207;
    Y.lane = 347;
    Y.k = 372;
    Y.split = 579;

    const hover = (node, info) => {
      node.addEventListener('mouseenter', e => this._hover(info, e));
      node.addEventListener('mousemove', e => this._hover(info, e, true));
      node.addEventListener('mouseleave', () => this._unhover(info));
    };
    const vec = (layer, role, info) => {
      const v = new Vec(layer, { d, role });
      if (info) hover(v.g, info);
      return v;
    };
    // Replace the single history with three independently addressed histories.
    const boxes = this.boxG.parentNode;
    boxes.replaceChildren();
    const cache = this.K[0].g.parentNode;
    const labels = this.labels;
    for (const [key, y] of [['out', 80], ['v', 268], ['w', Y.lane], ['k', 432]]) {
      labels[key].setAttribute('x', this.left - 18);
      labels[key].setAttribute('y', y);
      labels[key].style.fill = 'var(--soft)';
      labels[key].style.fontSize = '16px';
    }
    const labelLayer = labels.k.parentNode;
    this.historyLayers = [boxes, cache, labelLayer, this.O[0].g.parentNode];
    this.boxLabel = text(labelLayer, this.left - 18, 195, 'caches', 'row-label box-name', 'end');
    this.boxLabel.style.fontSize = '16px';
    for (const line of [`(grows ${loopMemory(spec, 1)}`, 'per token)']) {
      el('tspan', { x: this.left - 18, dy: 18, class: 'box-rate' }, this.boxLabel).textContent = line;
    }
    hover(this.boxLabel, { kind: 'box' });

    const out = this.O[0].g.parentNode;
    this.O.forEach((v, i) => v.pos(this.colX(i), Y.out));
    this.hidden = [0, 1].map(r => {
      const v = vec(out, 'o', { kind: 'h', r });
      v.pos(this.right - 120 + 80 * r, Y.out);
      v.flag('current', true);
      const label = text(out, v.x - 14, 81, 'h' + sub[r + 1], 'word', 'end');
      label.style.fontSize = '19px';
      hover(label, { kind: 'h', r });
      return { v, label };
    });

    this.banks = steps[0].passes.map((_, r) => {
      const box = el('rect', { y: 191, height: 348, rx: 14, class: 'cache-box' }, boxes);
      const title = text(cache, 0, 526, `pass ${r + 1}`, 'poster-sub');
      const rule = text(cache, 0, 527, ['x → h₁', 'h₁ → h₂', 'h₂ → output'][r], 'word');
      hover(title, { kind: 'box', r });
      hover(rule, { kind: 'rule', r });
      hover(box, { kind: 'box', r });
      const views = steps.map(s => s.passes[r]);
      const columns = (role, original) => views.map((s, i) => {
        const v = r === 2 ? original[i] : vec(cache, role, { kind: role, i, r });
        v.set(s[role]);
        v.flag('cached', true);
        return v;
      });
      const K = columns('k', this.K);
      const V = columns('v', this.V);
      const words = steps.map((s, i) => {
        const word = text(cache, 0, 507, s.word, 'word');
        word.style.fill = 'var(--soft)';
        hover(word, { kind: 'k', r, i });
        return word;
      });
      // Preserve earlier reads as small weight chips while this token loops.
      const chips = steps.map((_, i) => {
        const node = el('rect', { width: 11, height: 11, rx: 3, y: Y.lane - 10, fill: WEIGHT }, cache);
        hover(node, { kind: 'w', r, i });
        return node;
      });
      const slots = [Y.k, Y.v].map(y => {
        const v = vec(boxes, 'x');
        v.y0 = y;
        v.g.style.pointerEvents = 'none';
        return v;
      });
      // A read-only view for Scene's score sweep, softmax and weighted sum.
      // It can only see this pass's projections, cache and destination.
      const reader = Object.create(this);
      const O = r < 2 ? steps.map(() => this.hidden[r].v) : this.O;
      Object.assign(reader, { steps: views, K, V, O, labels: { ...labels, out: this.hidden[r]?.label ?? labels.out } });
      return { box, title, rule, K, V, words, chips, slots, reader };
    });

    const maps = this.maps = el('g', { class: 'loop-projections' }, this.world);
    const mapTitle = text(maps, cx - 202, 624, 'shared', 'poster-sub', 'end');
    const mapSub = text(maps, cx - 202, 646, 'projections', 'poster-sub', 'end');
    for (const node of [mapTitle, mapSub]) hover(node, { kind: 'maps' });
    this.transforms = this.splitKeys.map((key, j) => {
      const x = cx + (j - 1) * 140 - 48;
      const group = el('g', { transform: `translate(${x},597) scale(.61)` }, maps);
      const grid = new Grid(group, d, d);
      grid.set(steps[0].projections['W' + key]);
      grid.frame.style.stroke = `var(--${key})`;
      hover(group, { kind: 'matrix', key });
      const label = text(maps, x + 34, 585, names[key], 'word');
      label.style.fill = `var(--${key})`;
      hover(label, { kind: 'matrix', key });
      const arrow = el('path', { d: `M${x + 74} 631 h16`, class: 'flow', 'marker-end': 'url(#arrow)' }, maps);
      arrow.style.strokeDasharray = 'none';
      return { x, grid, arrow };
    });
    const front = el('g', { class: 'loop-feedback' }, this.world);
    this.route = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, front);
    this.route.style.strokeWidth = '1.8px';
    this.route.style.pointerEvents = 'none';
    this.input = vec(front, 'o', { kind: 'input' });
    this.input.flag('current', true);
    this.inputName = text(front, cx - 76, 712, '', 'word', 'end');
    this.inputName.style.fontSize = '18px';
    hover(this.inputName, { kind: 'input' });
    this.tokenName = text(front, 0, Y.tok + 62, 'x', 'poster-sub', 'end');
    this.tokenName.style.pointerEvents = 'none';
    this.inputY = 706;
    this.beats = Object.keys(MS);
    this.BI = Object.fromEntries(this.beats.map((id, i) => [id, i]));
    this.LAST = this.beats.length - 1;
    const list = [{ id: 'intro', t: 0, dur: 4000 }];
    steps.forEach((s, t) => {
      const pace = t === 0 ? 1 : t === 1 ? .82 : t === T - 1 ? .72 : .56;
      for (const id of this.beats) {
        const more = ['score', 'attend2', 'attend3'].includes(id) ? t * 460 : 0;
        list.push({ id, t, dur: (MS[id] + more) * pace });
      }
    });
    list.push({ id: 'outro', t: T - 1, dur: 5000 });
    this.tl = buildTimeline(list);
    return this.tl;
  }

  camOverview() {
    return { cx: this.W / 2, cy: 450, s: Math.min(.99, this.W / (this.right - this.left + 228)) };
  }
  camPoster() {
    const cam = super.camPoster();
    return { ...cam, s: Math.min(cam.s, this.camOverview().s) };
  }
  camIntro() {
    return { cx: this.W / 2, cy: 716, s: Math.min(1.48, this.W / Math.max(646, (this.T - 1) * this.pitch + 290)) };
  }
  camFocus(t) {
    // Start close, then keep all three histories in frame once they exist.
    if (t > 0) return this.camOverview();
    const cx = this.W / 2;
    const l = Math.min(this.colX(0) - 55, cx - 325);
    const r = Math.max(this.colX(this.T - 1) + 75, cx + 237);
    return { cx: (l + r) / 2, cy: 708, s: Math.min(this.W / (r - l), 1.83) };
  }

  // Positions in the expanded pass. Make space to the left of each key for q.
  _qPark(i) {
    return { x: this.K[i].x - 27, y: this.Y.k };
  }
  _splitPos(t, j) {
    return { x: this.transforms[j].x + 99, y: this.Y.split - 3 };
  }
  _curve(i, t) {
    const a = this.V[i].top();
    const o = this.O[t];
    const b = { x: o.x + 8, y: o.y + o.h + 8 };
    return [a, { x: a.x, y: a.y - 66 }, { x: b.x, y: b.y + 66 }, b];
  }

  // A bank widens as it comes into focus, but none of its entries are rewritten.
  _layout(t, r, written, prev = r, change = 1) {
    let x = this.left;
    this.r = r;
    this.box = this.banks[r].box;
    this.K = this.banks[r].K;
    this.V = this.banks[r].V;
    this.banks.forEach((bank, index) => {
      const { box, title, rule, K, V, slots, words, chips } = bank;
      const a = lerp(+(index === prev), +(index === r), change);
      const w = lerp(this.smallW, this.bigW, a);
      const size = lerp(.54, 1, a);
      const col = i => this.T === 1 ? x + w / 2 + a * 9 : x + lerp(15, 56, a) + (w - lerp(46, 104, a)) * i / (this.T - 1);
      const n = t + +(index < r || (index === r && written));
      box.setAttribute('x', x);
      box.setAttribute('width', w);
      box.style.stroke = a > .5 ? '#b8c3db' : 'var(--faint)';
      // Place the rule beside its label in the wide bank, beneath it in
      // narrow banks. Keep the space above the boxes clear for the read.
      const inline = w >= 167 ? 1 : 0;
      title.setAttribute('x', x + w / 2 - (index === 2 ? 45 : 34) * inline);
      title.setAttribute('y', inline ? 527 : 501);
      rule.setAttribute('x', x + w / 2 + 33 * inline);
      rule.setAttribute('y', inline ? 527 : 523);
      rule.style.fill = a > .5 ? 'var(--ink)' : 'var(--soft)';
      title.style.fill = a > .5 ? 'var(--ink)' : 'var(--soft)';
      title.style.fontWeight = a > .5 ? '600' : '400';
      for (let i = 0; i < this.T; i++) {
        for (const v of [K[i], V[i]]) {
          v.pos(col(i), v === K[i] ? this.Y.k : this.Y.v);
          v.show(i < n);
          v.fade(lerp(.61, 1, a));
          v.scale(size);
          v.flag('hl', this.hoverCol === i);
        }
        const chip = chips[i];
        chip.setAttribute('x', col(i) + 2.5);
        const previous = index < r && i <= t;
        const weight = previous ? this.steps[t].passes[index].w[0][i] : 0;
        opacity(chip, previous ? (1 - a) * (.09 + .91 * Math.sqrt(weight)) : 0);
        const word = words[i];
        word.setAttribute('x', col(i) + 8);
        opacity(word, i < n ? a * inline : 0);
        const max = this.T === 1 ? w - 20 : (this.bigW - 104) / (this.T - 1) - 5;
        word.style.fontSize = Math.min(15, 1.65 * max / Math.max(1, this.steps[i].word.length)) + 'px';
        if (index === r) this.wl[i].setAttribute('x', col(i) + 8);
      }
      for (const v of slots) {
        v.show(n < this.T);
        v.pos(col(Math.min(n, this.T - 1)), v.y0);
        v.scale(size);
        v.fade(.58);
      }
      x += w + this.gap;
    });
    this.memN = t + (r + +written) / 3;
  }

  _input(t, r) {
    const v = this.input;
    v.set(this.steps[t].passes[r].input);
    v.fade(1);
    v.setRole(r ? 'o' : 'x');
    v.show(true);
    v.turn(-90);
    v.pos(this.W / 2 - v.h / 2, this.inputY - 8);
    this.inputName.textContent = r ? 'h' + sub[r] : 'x';
    opacity(this.inputName, 1);
  }

  _route(r) {
    const v = this.hidden[r].v;
    const x = this.sideX, y = this.inputY, end = this.W / 2 + 70;
    const y0 = 76;
    this.route.setAttribute('d', `M${v.x + 24} ${y0} H${x - 36} Q${x} ${y0} ${x} ${y0 + 36} V${y - 36} Q${x} ${y} ${x - 36} ${y} H${end}`);
    opacity(this.route, 1);
  }

  renderState(t, b) {
    // During focus the fading read is still the previous token's.
    this.readToken = t;
    const { BI, steps, Y } = this;
    const intro = b < 0;
    const r = b >= BI.loop3 ? 2 : b >= BI.loop2 ? 1 : 0;
    const s = steps[t].passes[r];
    const projected = b >= BI.project;
    const visible = b >= BI.append;
    const weighted = b >= [BI.softmax, BI.attend2, BI.attend3][r];
    const scored = b === BI.score;
    const read = b >= [BI.read, BI.read2, BI.mix][r];
    this.poster.style.display = 'none';
    this.title.style.opacity = intro ? 1 : 0;
    this.camera.set(this.camFor(t, b));
    this._layout(t, r, visible);
    this._dimHistory(t > 0 && !visible ? 1 : 0);
    this.tokenName.setAttribute('x', this.colX(t) - 17);
    opacity(this.tokenName, +(!intro));
    this.labels.out.style.opacity = t > 0 || b === BI.mix ? 1 : 0;
    this._showCache(visible || t ? 1 : 0);
    this._rowLabel(scored ? 'scores' : weighted ? 'weights' : null);
    this.tokens.forEach((v, i) => {
      v.pos(this.colX(i) + (intro ? 90 : 0), Y.tok);
      v.flag('current', !intro && i === t);
      v.flag('hl', this.hoverCol === i);
      v.fade(intro || i <= t ? 1 : .22);
      const o = this.O[i];
      o.show(i < t || (i === t && b === BI.mix));
      o.fade(1);
      o.flag('hl', this.hoverCol === i);
      o.flag('current', i === t && b === BI.mix);
      this._label(i, i > t ? null : scored ? fmt(s.scores[0][i]) : weighted ? fmtPct(s.w[0][i]) : null, scored ? 'score' : 'weight');
      if (weighted && i <= t) this._setValueLook(i, this._vLook(s.w[0], i));
      this.banks[r].reader._setThread(i, t, s.w[0][i], +(read && i <= t));
      this.flyers[i].show(false);
    });
    this.hidden.forEach(({ v, label }, j) => {
      v.flag('current', true);
      v.set(steps[t].passes[j].o);
      v.show(j < r || (j === r && read));
      v.fade(j < r ? .57 : 1);
      opacity(label, j < r || (j === r && read) ? 1 : 0);
    });
    this.split.forEach((v, j) => {
      const sp = j === 0 && (scored || weighted) ? this._qPark(t) : this._splitPos(t, j);
      v.pos(sp.x, sp.y);
      v.set(s[this.splitKeys[j]]);
      v.turn(0);
      v.scale(scored || weighted ? 1 : .76);
      v.fade(1);
      v.tint(1);
      v.show(b === BI.project || (visible && !read && j === 0));
      this.transforms[j].grid.flash(0);
      opacity(this.transforms[j].arrow, +(b === BI.project || ([BI.append, BI.loop2, BI.loop3].includes(b) && j === 0)));
    });
    opacity(this.maps, +projected);
    this._input(t, r);
    this.input.show(projected);
    opacity(this.inputName, +projected);
    opacity(this.route, 0);
    if (r && !read) this._route(r - 1);
  }

  _showCache(a) {
    const { k, v } = this.labels;
    for (const node of [k, v, this.boxLabel]) opacity(node, a);
    for (const { box, title, rule, slots } of this.banks) {
      opacity(box, a);
      opacity(title, a);
      opacity(rule, a);
      slots.forEach(v => v.fade(.58 * a));
    }
  }

  drawOverview(t = this.posterToken(), cam = null) {
    this.renderState(t, this.BI.attend3);
    this.cur = { id: 'overview', t };
    this.inspecting = null;
    this.camera.set(cam ?? this.camPoster());
    this.poster.style.display = '';
    this.O[t].show(true);
    this.O[t].flag('current', true);
    this.labels.out.style.opacity = 1;
    const s = this.steps[t].passes[2];
    s.w[0].forEach((w, i) => this._setThread(i, t, w));
    this.transforms.forEach(({ arrow }) => opacity(arrow, 1));
    this.trails.forEach((v, j) => {
      const p = this._splitPos(t, j);
      v.set(s[this.splitKeys[j]]);
      v.pos(p.x, p.y);
      v.scale(.76);
      v.fade(.69);
      this._flow(this.flowUp[j], { x: this.W / 2, y: this.inputY - 15 }, { x: this.transforms[j].x + 34, y: 670 });
      const a = { x: p.x + 8, y: this.Y.split - 9 };
      const active = this.banks[2].box;
      const end = { x: +active.getAttribute('x') + this.bigW * (.12 + .28 * j), y: 542 };
      this._flow(this.flowTo[j], a, end);
    });
    return { caption: '', captionOpacity: 0 };
  }

  // One projection operation, used on x, h₁ and h₂ without changing the grids.
  // Copies rise into the three matrices, then the projected columns emerge.
  _project(t, r, p) {
    const s = this.steps[t].passes[r];
    this.split.forEach((v, j) => {
      const delay = j * .055;
      const a = span(p, delay, .38 + delay);
      const b = span(p, .36 + delay, .82 + delay);
      const { x, grid } = this.transforms[j];
      const sp = this._splitPos(t, j);
      v.show(a > 0);
      v.fade(span(p, delay, .1 + delay));
      v.turn(-90 * (1 - a));
      v.scale(lerp(1, .56, a) + .20 * b);
      v.pos(lerp(this.W / 2 - v.h / 2, x + 26, a) + b * (sp.x - x - 26),
        lerp(this.inputY - 8, sp.y, a));
      v.set(lerpArr(s.input, s[this.splitKeys[j]], b));
      v.tint(b);
      opacity(this.transforms[j].arrow, span(b, .4, 1));
      grid.flash(span(a, .3, 1) * (1 - span(b, .25, 1)));
    });
  }

  applyIntro(p) {
    super.applyIntro(p);
    this.tokens.forEach(v => v.pos(v.x + 90, v.y));
  }

  _dimHistory(a) {
    this.historyLayers.forEach(layer => { layer.style.opacity = 1 - .55 * a; });
  }

  apply_focus(t, p) {
    super.apply_focus(t, p);
    this.tokenName.setAttribute('x', this.colX(t) - 17);
    opacity(this.tokenName, span(p, .22, .55));
    if (!t) {
      const shift = 90 * (1 - span(p, .15, .85));
      this.tokens.forEach((v, i) => v.pos(this.colX(i) + shift, v.y));
      this.tokenName.setAttribute('x', this.colX(t) + shift - 17);
      return;
    }
    this._dimHistory(span(p, .24, .75));
    const hide = 1 - span(p, 0, .32);
    opacity(this.maps, hide);
    this.input.fade(hide);
    opacity(this.inputName, hide);
    this.hidden.forEach(({ v, label }) => {
      v.fade(.57 * hide);
      opacity(label, hide);
    });
    this._fadeChips(t - 1, hide);
    if (p > .32) this._layout(t, 0, false, 2, span(p, .32, .83));
  }

  apply_project(t, p) {
    const a = span(p, .02, .35);
    this.input.show(a > 0);
    this.input.fade(1);
    this.input.turn(-90 * a);
    this.input.pos(lerp(this.colX(t), this.W / 2 - this.input.h / 2, a), lerp(this.Y.tok, this.inputY - 8, a));
    opacity(this.inputName, a);
    opacity(this.maps, span(p, .17, .4));
    this._project(t, 0, span(p, .35, 1, x => x));
  }

  _append(t, r, p) {
    this._layout(t, r, p >= .86);
    if (t === 0 && r === 0) this._showCache(span(p, .03, .32));
    for (const [v, j, dest] of [[this.fk, 1, this.K[t]], [this.fv, 2, this.V[t]]]) {
      const a = j === 1 ? span(p, .21, .84) : span(p, .08, .78);
      const sp = this._splitPos(t, j);
      v.pos(lerp(sp.x, dest.x, a), lerp(sp.y, dest.y, a));
      v.scale(lerp(.76, 1, a));
      opacity(this.transforms[j].arrow, 1 - span(a, 0, .3));
      v.tint(1 - span(p, .77, .86));
      v.show(p < .86);
    }
    if (p >= .86) opacity(this.banks[r].words[t], span(p, .86, .98));
  }

  apply_append(t, p) {
    if (t) this._dimHistory(1 - span(p, 0, .32));
    this.camera.set(lerpCam(this.camFocus(t), this.camOverview(), span(p, 0, .52)));
    this._append(t, 0, p);
  }

  apply_score(t, p) {
    Scene.prototype.apply_score.call(this.banks[this.r].reader, t, p);
    this.fq.scale(lerp(.76, 1, span(p, 0, .2)));
    opacity(this.transforms[0].arrow, 1 - span(p, 0, .11));
  }

  apply_softmax(t, p) {
    Scene.prototype.apply_softmax.call(this.banks[this.r].reader, t, p);
  }

  _attend(t, p) {
    const split = .56 + t * .018;
    this.apply_score(t, Math.min(1, p / split));
    if (p >= split) this.apply_softmax(t, (p - split) / (1 - split));
  }
  apply_attend2(t, p) { this._attend(t, p); }
  apply_attend3(t, p) { this._attend(t, p); }

  _mix(t, p) {
    const r = this.r;
    Scene.prototype.apply_mix.call(this.banks[r].reader, t, p);
    if (r) opacity(this.route, 1 - span(p, 0, .13));
    if (r < 2) opacity(this.hidden[r].label, span(p, .78, .92));
  }
  apply_read(t, p) { this._mix(t, p); }
  apply_read2(t, p) { this._mix(t, p); }
  apply_mix(t, p) { this._mix(t, p); }

  _repeat(t, r, p) {
    // Retire the old read before opening another cache. Copy only the result
    // around the edge, leaving the original token and all saved pairs intact.
    const prev = r - 1;
    this.banks[prev].reader._closeRead(t, span(p, 0, .07));
    const source = this.hidden[prev].v;
    const a = span(p, .07, .46, u => u * u * (3 - 2 * u));
    const rotate = span(a, .38, .68);
    this._route(prev);
    opacity(this.route, span(p, .015, .105));
    this.input.fade(1 - span(p, 0, .07));
    opacity(this.inputName, 1 - span(p, 0, .07));
    if (p >= .07) {
      this._layout(t, r, false, prev, span(p, .09, .39));
      this._input(t, r);
      source.fade(1 - .43 * span(a, 0, .28));
      // Follow the vertical return path, turning the column into the next input row.
      const x = lerp(source.x + 8, this.sideX, Math.min(1, a / .14)) +
        (this.W / 2 - this.sideX) * Math.max(0, (a - .58) / .42);
      const y = lerp(source.y + 55, this.inputY, clamp((a - .10) / .52, 0, 1));
      this.input.turn(-90 * rotate);
      this.input.pos(x - this.input.box.w / 2, y - this.input.box.h / 2);
      opacity(this.inputName, span(a, .89, 1));
    }
    if (p > .46) this._project(t, r, clamp((p - .46) / .28, 0, 1));
    if (p >= .74) this._append(t, r, (p - .74) / .26);
  }
  apply_loop2(t, p) { this._repeat(t, 1, p); }
  apply_loop3(t, p) { this._repeat(t, 2, p); }

  _fadeChips(t, keep) {
    for (const bank of this.banks.slice(0, 2)) {
      bank.reader.steps[t].w[0].forEach((w, i) => opacity(bank.chips[i], keep * (.09 + .91 * Math.sqrt(w))));
    }
  }

  applyOutro(p) {
    super.applyOutro(p);
    const keep = 1 - span(p, 0, .35);
    opacity(this.tokenName, keep);
    this._fadeChips(this.T - 1, keep);
    for (const { v, label } of this.hidden) {
      v.fade(.57 * keep);
      opacity(label, keep);
    }
    opacity(this.maps, keep);
    this.input.fade(keep);
    opacity(this.inputName, keep);
  }

  caption(id, t) {
    const word = `“${this.steps[t].word}”`;
    if (id === 'focus') return t ? `Next token, ${word}` : `Watch ${word} stay in place for all three passes`;
    if (id === 'intro' || id === 'outro' || t === 0) return FIRST[id];
    if (t === this.T - 1 && t >= 2 && ['read', 'read2', 'mix'].includes(id)) {
      const r = ['read', 'read2', 'mix'].indexOf(id);
      const w = this.steps[t].passes[r].w[0];
      const top = this.steps[w.indexOf(Math.max(...w))].word;
      if (r === 2) return `Pass 3 sends the result for ${word} to the output row.`;
      return `Pass ${r + 1} gives “${top}” the most weight. Feed h${sub[r + 1]} back for ${word}.`;
    }
    if (t === 1 || t === this.T - 1) {
      if (id === 'append') return 'Add one pair beside the earlier entries from pass 1';
      if (id === 'softmax') return 'Softmax turns the scores into shares of the weighted sum';
      if (id === 'loop2') return `Feed the first result for ${word} back through the same projections`;
      if (id === 'attend2') return 'Only pairs from pass 2 take part in this read';
      if (id === 'loop3') return `Still on ${word}, use the second result as input to pass 3`;
      if (id === 'mix') return `Three passes produce one output for ${word}`;
    }
    return LATER[id];
  }

  _highlightColumn(i, on) {
    super._highlightColumn(i, on);
    if (i == null) return;
    this.banks.forEach(bank => [bank.K[i], bank.V[i]].forEach(v => v.flag('hl', on)));
  }

  _inspect(i) {
    // A paused earlier output always belongs to its final read, even when the
    // live query is in the first or second bank.
    const cam = this.camera.state;
    if (this.cur.id === 'overview') this.drawOverview(i, cam);
    else {
      this.renderState(i, this.BI.mix);
      this.camera.set(cam);
    }
    this.inspecting = i;
  }

  describe({ kind, i, r, key }) {
    const t = this.inspecting ?? this.readToken ?? 0;
    const word = j => '“' + this.steps[j].word.replace(/[&<>"]/g, c => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]) + '”';
    const stored = kind === 'k' || kind === 'v';
    const pass = r ?? (stored ? 2 : this.r);
    const p = pass + 1;
    const s = this.steps[t].passes[pass];
    const input = j => pass ? `the result of pass ${pass} for ${word(j)}` : `the embedding of ${word(j)}`;
    if (kind === 'rule') return {
      title: `Pass ${p} for ${word(t)}`,
      html: `This pass starts with ${input(t)}. It writes one key and value to its own cache. Its weighted sum ${r < 2 ? 'feeds pass ' + (p + 1) + ' for this same token' : 'is the final output for this token'}.`,
    };
    if (kind === 'box') {
      const count = Math.round(loopMemory(this.spec, this.memN));
      return {
        title: r == null ? 'Three separate caches' : `Key and value cache for pass ${p}`,
        html: `A token stores a key and a value of six numbers per pass. All three caches together hold ${count} numbers so far, growing by 36 per token. Shared projection matrices and temporary hidden vectors are excluded.`,
        chart: true,
      };
    }
    if (kind === 'maps' || kind === 'matrix') return {
      title: key ? `Shared ${names[key]} projection` : 'One set of projections',
      html: key
        ? `The same 6 × 6 matrix makes the ${names[key]} on every pass. Its input on pass ${p} is ${input(t)}. The numbers here are untrained.`
        : 'Every pass reuses the same three matrices. This toy model shows only attention, omitting residual paths, normalization, feed-forward layers and position signals.',
    };
    if (kind === 'input') return {
      title: `Input to pass ${p}`, html: `Here the input is ${input(t)}. The three matrices turn it into a new query, key and value.`,
    };
    if (kind === 'h' || kind === 'o') {
      const j = i ?? t;
      const depth = r ?? 2;
      const result = this.steps[j].passes[depth];
      const w = result.w[0], peak = w.indexOf(Math.max(...w));
      const next = r == null ? 'This is the final vector for the token.' :
        `This hidden vector becomes the input to pass ${p + 1} at the same position.`;
      return {
        title: `Pass ${depth + 1} result for ${word(j)}`,
        html: `${depth === 2 ? 'output' : 'h<sub>' + (depth + 1) + '</sub>'} = Σ<sub>i</sub> a<sub>i</sub> v<sub>i</sub>, where a<sub>i</sub> is the weight on value v<sub>i</sub> at position i. The largest share is ${(w[peak] * 100).toFixed(2)}% on ${word(peak)} at position ${peak + 1}. ${next}`,
      };
    }
    if (kind === 'w') {
      const score = r == null && this.wl[i].classList.contains('score');
      const value = score ? fmt(s.scores[0][i]) : (s.w[0][i] * 100).toFixed(2) + '%';
      return {
        title: `${score ? 'Score for' : 'Weight on'} ${word(i)} in pass ${p}`,
        html: score
          ? `The query of ${word(t)} and key of ${word(i)} have a dot product of ${value} after dividing by √6, the square root of their width.`
          : `Softmax assigns ${value} of the mix for ${word(t)} to this value. It only compares scores from pass ${p}.${r == null ? '' : ' This chip recalls an earlier read for the same token.'}`,
      };
    }
    if (stored || ['q', 'fk', 'fv'].includes(kind)) {
      const role = kind.at(-1), j = i ?? t, name = names[role];
      const use = role === 'q' ? 'It scores the keys in this cache.' : 'Later tokens can use it on the same pass.';
      return {
        title: `${name[0].toUpperCase() + name.slice(1)} of ${word(j)} in pass ${p}`,
        html: `${role} = W<sub>${role}</sub> h, where h is ${input(j)} and W<sub>${role}</sub> is the shared ${name} matrix. ${use}`,
      };
    }
    return super.describe({ kind, i });
  }
}
