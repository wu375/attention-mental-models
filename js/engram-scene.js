// Engram has two input paths. Recent token IDs choose rows without seeing
// context vectors. Only after retrieval does the hidden state gate the result.
import { Scene } from './scene.js';
import { el, Vec, Grid, setCellSize, vecHeight, lerpCam } from './svg.js';
import { clamp, lerp, lerpArr } from './math.js';
import { span, buildTimeline } from './timeline.js';
import { engramMemory } from './engram-model.js';

const MS = { intro: 4500, focus: 2600, project: 4600, append: 6300, hash: 9000, read: 8800, gate: 9800, mix: 6500, outro: 5100 };
const FIRST = {
  intro: 'Engram looks up short phrases in tables learned during training.',
  focus: 'Each word supplies a token number and a hidden state from earlier layers.',
  project: 'Token numbers select rows. The hidden state h carries context.',
  append: 'Take the last two and three tokens. Pad any missing positions with zeros.',
  hash: 'Hash each phrase twice. Two phrases can share a row in just one table.',
  read: 'Join the four rows, then project that vector into a key and a value.',
  gate: 'Compare h with the key. One gate scales every number in the value.',
  mix: 'Add the gated value to h before attention.',
  outro: 'Only the last two token numbers carry over. Reading leaves every table unchanged.',
};
const LATER = {
  project: 'Token number and context',
  append: 'Slide the two windows',
  hash: 'Two hashes per phrase',
  read: 'Join rows, make key and value',
  gate: 'Context controls the gate',
  mix: 'Add the gated value',
};

const pct = x => Math.round(x * 100) + '%';
const f2 = x => x.toFixed(2).replace('-', '−');
const short = (word, n) => word.length > n ? word.slice(0, n - 1) + '…' : word;
const esc = word => word.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const phrase = (s, n) => s.window.slice(-n).map(w => w.name).join(' ');
const place = (g, x, y) => g.setAttribute('transform', `translate(${x},${y})`);
function fade(g, opacity) {
  g.style.opacity = opacity;
  g.style.display = opacity <= 0 ? 'none' : '';
}
function label(parent, x, y, text, cls = 'mem-note', anchor = 'middle') {
  const node = el('text', { x, y, 'text-anchor': anchor, class: cls }, parent);
  node.textContent = text;
  return node;
}
const path = (g, d = '') => el('path', { d, class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)', 'pointer-events': 'none' }, g);
const soft = '#6d6d76';
const ink = '#24242a';
const LANDED = .97;

export class EngramScene extends Scene {
  load(steps, spec) {
    this.hoverCol = this.inspecting = null;
    this.steps = steps;
    this.spec = spec;
    this.kind = spec.kind;
    this.multi = this.mla = false;
    this.K = []; this.V = []; this.C = [];
    this.beats = ['focus', 'project', 'append', 'hash', 'read', 'gate', 'mix'];
    this.BI = Object.fromEntries(this.beats.map((id, i) => [id, i]));
    this.LAST = this.beats.length - 1;
    setCellSize(16);
    this.cell = 16;
    this.d = spec.dh;
    this.hx = this.ho = this.splitH = vecHeight(this.d);
    const Y = this.Y = { out: 20, split: 600, tok: 740, word: 878 };
    const wide = this.W >= 1000;
    this.pitch = clamp((this.W - 220) / this.T, wide ? 84 : 60, 130);
    this.x0 = (this.W - (this.T - 1) * this.pitch - this.cell) / 2;
    this.world.replaceChildren();
    const layer = cls => el('g', { class: cls }, this.world);
    this.title = layer('title');
    label(this.title, this.W / 2, 620, spec.name, 'title-main');
    label(this.title, this.W / 2, 656, spec.sub, 'title-sub');
    const poster = layer('poster');
    this.memory = layer('mem-layer');
    this.inputs = layer('engram-inputs');
    const out = layer('outputs'), tok = layer('tokens');
    this.air = layer('floaters');
    // One scale across the gate so adding or suppressing a number changes its color honestly.
    this.range = Math.max(2, ...steps.flatMap(s => [...s.h, ...s.k, ...s.v, ...s.o].map(Math.abs))) * .8;
    this.outputLabel = label(out, this.colX(0) - 24, Y.out + this.ho / 2, 'output', 'row-label', 'end');
    this.O = steps.map((s, i) => {
      const v = this._vector(out, 'o', 'o', '', i);
      v.flag('cached', true);
      v.set(s.o);
      v.pos(this.colX(i), Y.out);
      return v;
    });
    this.tokens = steps.map((s, i) => {
      const v = new Vec(tok, { d: this.d });
      v.set(s.x);
      label(v.g, 8, Y.word - Y.tok, short(s.word, Math.floor(this.pitch / 9)), 'word');
      v.g.addEventListener('click', () => this.onPick(i));
      v.g.style.cursor = 'pointer';
      this._bind(v.g, { kind: 'x', i });
      return v;
    });
    // Two paths fit even in a 760-unit comparison panel.
    const leftW = wide ? 452 : 376, rightW = wide ? 382 : 318;
    this.left = (this.W - rightW - (wide ? 76 : 28)) / 2;
    this.right = this.W - this.left + (leftW - rightW) / 2;
    this.rowPitch = wide ? 108 : 89;
    this._tables(leftW);
    this._gate(rightW);
    this._hashGuide(rightW);
    this._inputs();
    this.split = [this.h];
    this.splitOff = [44];
    this._buildPoster(poster, spec);
    this.trails[0].letter.textContent = 'h';
    this.flowNumber = path(poster);
    this.flowResult = path(poster);
    const list = [{ id: 'intro', t: 0, dur: MS.intro }];
    steps.forEach((_, t) => this.beats.forEach(id => list.push({ id, t, dur: MS[id] * (t < 2 ? 1 : .65) })));
    list.push({ id: 'outro', t: this.T - 1, dur: MS.outro });
    this.tl = buildTimeline(list);
    return this.tl;
  }

  _bind(node, info) {
    node.addEventListener('mouseenter', e => this._hover(info, e));
    node.addEventListener('mousemove', e => this._hover(info, e, true));
    node.addEventListener('mouseleave', () => this._unhover(info));
    return node;
  }

  _vector(parent, role, kind, letter, i) {
    const v = new Vec(parent, { d: this.d, role, keepLabel: true });
    v.range = this.range;
    v.letter.textContent = letter;
    this._bind(v.g, { kind, i });
    return v;
  }

  _tables(width) {
    const x = this.left, m = this.memory;
    const box = el('rect', { x: x - width / 2, y: 197, width, height: 348, rx: 16, class: 'cache-box' }, m);
    this._bind(box, { kind: 'box' });
    const name = label(m, x - width / 2 + 10, 182, 'learned tables', 'mem-note box-name', 'start');
    el('tspan', { dx: 8, class: 'box-rate' }, name).textContent = '(fixed size)';
    this._bind(name, { kind: 'box' });
    const hashes = this.W < 1000 ? 'two hashes' : 'two hashes per phrase';
    this._bind(label(m, x + width / 2 - 10, 182, hashes, 'mem-note', 'end'), { kind: 'hash' });
    this.joined = el('g', {}, m);
    this.e = new Vec(this.joined, { d: 8, role: 'c', seg: 2 });
    this.e.turn(-90);
    this.e.pos(x - this.e.h / 2, 218);
    label(this.joined, this.e.x - 18, 232, 'joined', 'mem-note', 'end');
    this._bind(this.joined, { kind: 'e' });
    this.groups = [2, 3].map((n, j) => {
      const g = el('g', {}, m);
      const cx = x + (2 * j - 1) * this.rowPitch, half = this.rowPitch * .46;
      const text = label(g, cx, 531, '');
      el('path', { d: `M${cx - half} 501 v6 h${2 * half} v-6 M${cx} 507 v6`, fill: 'none', stroke: soft }, g);
      this._bind(g, { kind: 'phrase', n });
      return { g, text, cx };
    });
    this.heads = this.steps[0].tables.map((table, j) => {
      const group = this.groups[Math.floor(j / 2)];
      const cx = group.cx + (j % 2 ? .46 : -.46) * this.rowPitch;
      const grid = new Grid(m, table.length, 2);
      grid.pos(cx - grid.w / 2, 365 - grid.h / 2);
      grid.set(table);
      this._bind(grid.g, { kind: 'table', j });
      this._bind(label(m, cx, 493, `${grid.rows} rows`), { kind: 'address', j });
      const mark = el('g', { 'pointer-events': 'none' }, m);
      el('rect', { x: -22, y: -4, width: 44, height: 24, rx: 6, fill: 'none', stroke: ink, 'stroke-width': 1.8 }, mark);
      const rowNum = label(mark, -28, 13, '', 'mem-note', 'end');
      const route = el('path', { class: 'flow', fill: 'none', 'pointer-events': 'none' }, m);
      const copy = new Vec(this.air, { d: 2, role: 'c' });
      copy.turn(-90);
      this._bind(copy.g, { kind: 'row', j });
      return { grid, mark, rowNum, route, copy };
    });
  }

  _gate(width) {
    const x = this.right, a = x - width / 2, g = this.gateLayer = el('g', {}, this.memory);
    this._bind(label(g, a + 10, 182, 'context gate', 'mem-note', 'start'), { kind: 'gate' });
    this._bind(el('rect', { x: a, y: 197, width, height: 348, rx: 16, class: 'cache-box' }, g), { kind: 'gate' });
    const sep = width / 4;
    const [hx, kx, vx, gx] = this.gateX = [0, 1, 2, 3].map(i => a + sep * (i + .5));
    this.h = this._vector(this.air, 'q', 'h', 'h');
    this.k = this._vector(this.air, 'k', 'k', 'k');
    this.v = this._vector(this.air, 'v', 'v', 'v');
    this.gated = this._vector(this.air, 'v', 'gated', 'αv');
    this.result = this._vector(this.air, 'o', 'result', '');
    this.result.flag('current', true);
    this.sum = this._bind(label(g, x - 30, 232, 'h + αv =', 'wg-label', 'end'), { kind: 'result' });
    this.projectPaths = [kx, vx].map(end => path(g, `M${this.e.x + this.e.h + 9} 226 C${this.e.x + this.e.h + 60} 226 ${a - 50} 254 ${a + 15} 254 H${end - 18} Q${end} 254 ${end} 272`));
    this.match = this._bind(el('g', {}, g), { kind: 'gate' });
    this.score = label(this.match, x - sep, 440, '');
    this.scaleNote = label(this.match, x + sep, 440, '');
    this.gauge = this._bind(el('g', {}, g), { kind: 'gate' });
    this.gaugeW = width - 62;
    el('rect', { x: a + 31, y: 464, width: this.gaugeW, height: 10, rx: 5, fill: '#dfe4ec' }, this.gauge);
    this.bar = el('rect', { x: a + 31, y: 464, width: 0, height: 10, rx: 5, fill: '#566b9c' }, this.gauge);
    this.formula = label(this.gauge, x, 511, '');
    this.pass = label(g, (vx + gx) / 2, 361, '→', 'wg-symbol');
    this.rule = this._bind(label(g, x, 459, 'match = sum of products ÷ √6'), { kind: 'gate' });
    this.example = this._bind(label(g, x, 504, ''), { kind: 'gate' });
    this.addends = [this.h, this.gated].map(source => {
      const copy = this._vector(this.air, source.role, source === this.h ? 'h' : 'gated', '');
      copy.g.style.pointerEvents = 'none';
      return copy;
    });
    this.sweep = el('rect', { x: hx - 16, width: kx - hx + 32, height: 23, fill: 'none', stroke: ink, rx: 6, 'pointer-events': 'none' }, this.air);
  }

  // The two suffixes exist before the row numbers. Show the arithmetic
  // alongside the tables as each row is selected, then make room for h.
  _hashGuide(width) {
    const x = this.right, l = x - width / 2;
    const g = this.guide = el('g', {}, this.memory);
    this._bind(g, { kind: 'hash' });
    el('path', { d: `M${l + 20} 216 h${width - 40} q20 0 20 20 v248 q0 20 -20 20 h-${width - 40} q-20 0 -20 -20 v-112 l-13 -12 13 -12 v-112 q0 -20 20 -20`, stroke: '#dfe4ec', fill: '#f8fafc', 'stroke-width': 1.5 }, g);
    this.guideTitle = label(g, x, 253, '', 'wg-symbol');
    this.guideRows = [0, 1].map(i => {
      const row = el('g', {}, g);
      const y = 284 + 100 * i;
      const name = label(row, x, y, '', 'wg-label');
      const ids = label(row, x, y + 31, '');
      const expression = label(row, x, y + 27, '');
      const mods = [-1, 1].map(sign => label(row, x + sign * width / 4, y + 55, ''));
      return { row, name, ids, expression, mods };
    });
    this.guideNote = label(g, x, 480, '');
  }

  _showHash(s, append, hash, read) {
    const reveal = span(append, .34, .59);
    const compute = span(hash, 0, .11);
    fade(this.guide, reveal * (1 - span(read, .02, .25)));
    fade(this.guideTitle, Math.abs(1 - 2 * compute));
    this.guideTitle.textContent = compute < .5 ? 'two short phrases' : 'two hashes per phrase';
    this.guideRows.forEach(({ row, name, ids, expression, mods }, i) => {
      const n = i + 2, mix = i ? s.triple : s.pair;
      const [first, last, now] = s.window;
      expression.textContent = i
        ? `${s.pair} ⊕ ${first.id} × 43 = ${mix}`
        : `${now.id} × 19 ⊕ ${last.id} × 31 = ${mix}`;
      fade(expression, span(hash, .015 + i * .4, .12 + i * .4));
      fade(row, span(append, .46 + .2 * i, .74 + .2 * i));
      name.textContent = `${n}-gram   “${short(phrase(s, n), 20)}”`;
      ids.textContent = s.window.slice(-n).map(w => w.id).join('   ');
      fade(ids, 1 - span(hash, i * .4, .055 + i * .4));
      mods.forEach((mod, j) => {
        const head = i * 2 + j;
        mod.textContent = `${mix} mod ${this.spec.tableSizes[head]} = ${s.addresses[head]}`;
        fade(mod, span(hash, .12 + head * .2, .25 + head * .2));
      });
    });
    this.guideNote.textContent = compute < .5 ? 'keep only the last two numbers' : '⊕ mixes bits, mod gives a row';
    fade(this.guideNote, span(append, .82, 1) * Math.abs(1 - 2 * compute));
  }

  _inputs() {
    const x = this.left;
    this.slots = [x - 109, x, x + 109];
    this.numberLabels = el('g', {}, this.inputs);
    label(this.numberLabels, x - 54, 612, 'previous two', 'mem-note');
    label(this.numberLabels, x + 109, 612, 'current', 'mem-note');
    this.numbers = this.slots.map((_, j) => {
      const g = el('g', {}, this.inputs);
      const box = el('rect', { x: -44, y: -26, width: 88, height: 60, rx: 10, class: 'cache-box' }, g);
      const word = label(g, 0, -3, '', 'wg-label');
      const id = label(g, 0, 22, '');
      this._bind(g, { kind: 'number', j });
      return { g, word, id, box };
    });
    this.lines = this.groups.map(({ cx }, i) => path(this.inputs,
      `M${x + (i ? 25 : -25)} 588 C${x + (i ? 25 : -25)} 568 ${cx} 568 ${cx} 551`));
    this._bind(this.numberLabels, { kind: 'box' });
    this.hNote = this._bind(label(this.inputs, 0, 0, 'context', 'mem-note', 'start'), { kind: 'h' });
  }

  camIntro() {
    const cam = super.camIntro();
    const width = (this.T - 1) * this.pitch + 150;
    return { ...cam, s: Math.min(cam.s, this.W / Math.max(width, 550)) };
  }

  camFocus() { return this.camTokenRow(); }

  spread() { return 0; }

  posterToken(also = []) {
    const attention = also.find(sc => sc.constructor === Scene);
    return attention ? attention.posterToken([this]) : Math.min(2, this.T - 1);
  }

  caption(id, t) {
    if (id === 'focus' && t) return `Next word “${this.steps[t].word}”`;
    if (id === 'hash' && t > 1) {
      // Caption only. A previous collision changes neither the tables nor the lookup.
      const s = this.steps[t];
      const prev = this.steps.slice(0, t).find(u => u.addresses[0] === s.addresses[0] && u.addresses[1] !== s.addresses[1]);
      if (prev) return `“${short(phrase(prev, 2), 13)}” shares row ${s.addresses[0]}. The second table gives rows ${prev.addresses[1]} and ${s.addresses[1]}.`;
    }
    return t < 2 ? FIRST[id] : LATER[id] ?? FIRST[id];
  }

  _row(s, j, hash, read) {
    const { grid, mark, rowNum, route, copy } = this.heads[j];
    const i = s.addresses[j];
    const x = grid.x, y = grid.y + i * 19;
    const dest = this.e.x + j * 48, lane = x + grid.w + 10;
    const take = span(hash, .12 + j * .2, .25 + j * .2);
    const rise = span(read, j * .1, j * .1 + .31);
    rowNum.textContent = i;
    place(mark, x + grid.w / 2, y);
    fade(mark, take);
    grid.rowWeights(grid.vals.map((_, r) => r === i ? 1 : 1 - .62 * take));
    // A selected cell and its flying copy use exactly the same ramp.
    grid.cells[i].forEach((cell, col) => {
      cell.style.fillOpacity = lerp(grid.base[i][col], 1, take);
    });
    route.setAttribute('d', `M${x + grid.w + 5} ${y + 8} H${lane} V254 Q${lane} 249 ${dest + 17} 240`);
    fade(route, rise);
    copy.show(rise > 0 && rise < 1);
    copy.set(s.rows[j]);
    copy.pos(lerp(x, dest, rise) + 22 * Math.sin(rise * Math.PI), lerp(y, 218, rise));
    return rise;
  }

  _diagram(t, b, p = 1, overview = false) {
    const s = this.steps[t];
    this.displayToken = t;
    const phase = id => b < this.BI[id] ? 0 : b === this.BI[id] ? p : 1;
    const project = phase('project'), append = phase('append'), hash = phase('hash');
    const read = phase('read'), gate = phase('gate'), mix = phase('mix');
    const split = this._splitPos(t, 0), ready = span(append, .1, .6);
    const enter = span(project, .03, .44);
    const frame = span(append, 0, .29);
    this.memN = t + ready;
    this._showHash(s, append, hash, read);
    fade(this.memory, frame);
    fade(this.numberLabels, span(ready, .9, 1));
    this.numbers.forEach(({ g, box, word, id }, j) => {
      const token = s.window[j];
      word.textContent = short(token.name, 7);
      id.textContent = token.id;
      box.style.strokeDasharray = token.id ? '' : '4 4';
      box.style.stroke = j === 2 ? ink : '#a1a1a9';
      const px = lerp(this.colX(t) + 8, this.colX(t) - 56, span(project, .02, .18));
      place(g, j === 2 ? lerp(px, this.slots[j], ready) : this.slots[j], j === 2 ? lerp(795 - 145 * enter, 650, ready) : 650);
      // Leave the travel lane clear until the new ID reaches its slot.
      fade(g, (j === 2 ? span(project, .14, .34) : span(ready, .9, 1)) * (token.id ? 1 : .56));
    });
    this.groups.forEach(({ g, text }, i) => {
      text.textContent = `“${short(phrase(s, i + 2), 18)}”`;
      const chosen = span(append, .5 + i * .2, .74 + i * .2);
      fade(g, chosen);
      fade(this.lines[i], chosen);
    });
    const rises = this.heads.map((_, j) => this._row(s, j, hash, read));
    fade(this.joined, span(read, 0, .12));
    this.e.set(s.e);
    this.e.reveal(rises);
    const [hx, kx, vx, gx] = this.gateX;
    const arrive = span(gate, 0, .22);
    const compare = span(gate, .22, .54, p => p);
    const scale = span(gate, .66, .88);
    fade(this.gateLayer, span(read, .52, .72));
    const park = this.right - 66;
    const projected = lerp(this.colX(t), split.x, enter);
    this.h.pos(lerp(lerp(projected, park, ready), hx - 8, arrive), lerp(740 - 140 * enter, 299, arrive));
    this.h.set(lerpArr(s.x, s.h, span(project, .4, .8)));
    this.h.tint(span(project, .34, .62));
    this.h.fade(enter);
    this.h.show(enter > 0);
    place(this.hNote, this.h.x + 35, this.h.y + 60);
    fade(this.hNote, span(project, .61, .87) * (1 - arrive));
    for (const [j, v] of [this.k, this.v].entries()) {
      const make = span(read, .61 + j * .1, .87 + j * .1);
      // Leave the joined row lying flat. Turn upright only over the gate.
      const turn = span(make, .36, 1);
      v.pos(lerp(this.e.x + this.e.h, [kx, vx][j] - 8, make), lerp(218, 299, turn));
      v.turn(-90 * (1 - turn));
      v.tint(turn);
      v.fade(make);
      v.show(make > 0);
      v.set(j ? s.v : s.k);
      fade(this.projectPaths[j], make);
    }
    this.score.textContent = `match ${f2(s.score)}`;
    this.scaleNote.textContent = `pass ${pct(s.gate)}`;
    this.formula.textContent = `α = sigmoid(${f2(s.score)}) = ${f2(s.gate)}`;
    fade(this.match, span(gate, .51, .58));
    fade(this.scaleNote, scale);
    fade(this.gauge, span(gate, .56, .68));
    this.bar.setAttribute('width', this.gaugeW * s.gate * span(gate, .56, .77));
    fade(this.pass, span(scale, .65, 1));
    // The sweep follows pairs in the normalized dot product. Color and
    // arithmetic return to the original h and k before the residual sum.
    const scan = span(gate, .17, .24) * (1 - span(gate, .52, .565));
    const feature = Math.min(this.d - 1, Math.floor(compare * this.d));
    this.example.textContent = `normalized pair   ${f2(s.hn[feature])} × ${f2(s.kn[feature])}`;
    fade(this.example, scan);
    fade(this.rule, scan);
    if (scan) {
      this.h.set(lerpArr(s.h, s.hn, scan));
      this.k.set(lerpArr(s.k, s.kn, scan));
    }
    this.sweep.setAttribute('y', 296 + 19 * feature);
    fade(this.sweep, scan);
    this.gated.set(lerpArr(s.v, s.gated, scale));
    this.gated.pos(lerp(vx, gx, scale) - 8, 299);
    this.gated.fade(scale);
    this.gated.show(scale > 0);
    const sum = span(mix, .36, .52);
    const startX = this.right - 13;
    this.addends.forEach((copy, i) => {
      const join = span(mix, .04 + .05 * i, .42 + .05 * i);
      copy.set(i ? s.gated : s.h);
      copy.show(join > 0 && sum < 1);
      copy.fade(span(mix, 0, .08) * (1 - sum));
      copy.pos(lerp((i ? gx : hx) - 8, startX, join), lerp(299, 218, join));
      copy.turn(-90 * join);
    });
    // Rise clear of the headings, cross the gap above the tables, then
    // rotate into this token's output column. The poster keeps both ends.
    const transfer = overview ? 0 : mix;
    const lift = span(transfer, .52, .69);
    const cross = span(transfer, .65, .87);
    const land = span(transfer, .84, LANDED);
    this.result.set(s.o);
    this.result.turn(-90 * (1 - land));
    const cx = lerp(startX + this.ho / 2, this.colX(t) + 8, cross);
    const cy = lerp(lerp(226, 150, lift), this.Y.out + this.ho / 2, land);
    this.result.pos(cx - this.result.box.w / 2, cy - this.result.box.h / 2);
    this.result.fade(sum);
    this.result.show(sum > 0 && land < 1);
    fade(this.sum, sum * (1 - lift));
  }

  renderState(t, b) {
    this.poster.style.display = 'none';
    this.camera.set(this.camFor(t, b));
    fade(this.title, b < 0 ? 1 : 0);
    this.tokens.forEach((v, i) => {
      v.pos(this.colX(i), this.Y.tok);
      v.flag('current', b >= 0 && i === t);
      v.fade(b < 0 || i <= t ? 1 : .22);
    });
    fade(this.outputLabel, t || b === this.LAST ? 1 : 0);
    this.O.forEach((v, i) => {
      v.show(i < t || (i === t && b === this.LAST));
      v.flag('current', i === t && b === this.LAST);
    });
    this._diagram(t, b);
  }

  // Drop the oldest ID and carry the other two into the next lookup.
  _closeRead(t, e) {
    for (const g of [this.memory, this.numberLabels, ...this.lines]) fade(g, 1 - e);
    for (const v of [this.h, this.k, this.v, this.gated]) v.fade(1 - e);
    this.numbers.forEach(({ g }, j) => {
      place(g, this.slots[j] - e * 109, 650);
      fade(g, (this.steps[t].window[j].id ? 1 : .56) * (1 - (j ? span(e, .68, 1) : span(e, 0, .5))));
    });
  }

  applyOutro(p) {
    const c = this.camOverview();
    this.camera.set(lerpCam(c, { ...c, s: .95 }, span(p, .1, 1)));
  }

  apply_project(t, p) { this._diagram(t, this.BI.project, p); }
  apply_append(t, p) {
    this.camera.set(lerpCam(this.camFocus(t), this.camOverview(), span(p, 0, .4)));
    this._diagram(t, this.BI.append, p);
  }
  apply_hash(t, p) { this._diagram(t, this.BI.hash, p); }
  apply_read(t, p) { this._diagram(t, this.BI.read, p); }
  apply_gate(t, p) { this._diagram(t, this.BI.gate, p); }
  apply_mix(t, p) {
    this._diagram(t, this.BI.mix, p);
    this.O[t].show(p >= LANDED);
    this.O[t].flag('current', p >= LANDED);
    fade(this.outputLabel, t ? 1 : span(p, .75, .95));
  }

  drawOverview(t = this.posterToken(), cam = null) {
    this.cur = { id: 'overview', t };
    this.renderState(t, this.LAST);
    this._diagram(t, this.LAST, 1, true);
    this.camera.set(cam ?? this.camPoster());
    this.poster.style.display = '';
    const x = this.colX(t) + 8;
    const trail = this.trails[0];
    trail.range = this.range;
    trail.set(this.steps[t].h);
    trail.pos(this.right - 66, this.Y.split);
    trail.fade(.48);
    this._flow(this.flowUp[0], { x, y: 732 }, { x: trail.x + 8, y: 720 });
    this._flow(this.flowTo[0], { x: trail.x + 8, y: 568 }, { x: this.gateX[0], y: 550 });
    this._flow(this.flowNumber, { x, y: 732 }, { x: this.slots[2], y: 690 });
    this.flowResult.setAttribute('d', `M${this.result.x + 55} 192 V157 H${x} V140`);
    place(this.hNote, trail.x + 35, trail.y + 60);
    fade(this.hNote, 1);
    return { caption: '', captionOpacity: 0 };
  }

  _inspect(i) {
    // Show the rows and gate behind a paused output. The moving residual
    // has its own hover card and never triggers this historical inspection.
    const cam = this.camera.state;
    if (this.cur.id === 'overview') this.drawOverview(i, cam);
    else {
      this.renderState(i, this.LAST);
      this.camera.set(cam);
    }
    this.inspecting = i;
  }

  describe({ kind, n, i, j }) {
    const s = this.steps[i ?? this.displayToken];
    const word = `“${esc(s.word)}”`;
    const size = this.spec.tableSizes[j];
    const count = this.spec.tableSizes.reduce((a, b) => a + b) * this.spec.rowWidth;
    switch (kind) {
      case 'box': {
        const kept = engramMemory(this.spec, Math.round(this.memN));
        return { title: 'Lookup history', chart: true,
          html: `The lookup keeps ${kept} of at most two token numbers for the next step. The ${count} fixed table parameters are separate. This chart excludes the surrounding Transformer and the short convolution omitted here.` };
      }
      case 'x':
        return { title: `Token vector of ${word}`, html: 'This untrained embedding helps form the context vector. The lookup uses the token number itself.' };
      case 'number': {
        const w = s.window[j];
        return w.id ? { title: `Token number for “${esc(w.name)}”`,
          html: `The demo maps a normalized word to a small, repeatable number, here ${w.id}. Case and accents are folded together. Engram normally uses a compressed tokenizer vocabulary.` }
          : { title: 'Left padding', html: 'Zero fills a position before the start of the sentence. It contributes zero to the hash.' };
      }
      case 'phrase':
        return { title: `${n}-gram “${esc(phrase(s, n))}”`, html: `Use the last ${n} token numbers, including the current one. A repeat selects the same rows even if the earlier context changes.` };
      case 'hash':
        return { title: 'Two hashes per phrase',
          html: 'Multiply token numbers by 19, 31 and 43 from newest to oldest, using only the positions in the phrase. Combine the products by bitwise exclusive or. Each table takes the remainder after dividing by its own number of rows.' };
      case 'table':
        return { title: `${size}-row embedding table`,
          html: 'Each row holds two learned numbers. Training fits them, and a lookup only copies the selected row. This small demo uses seeded, untrained values.' };
      case 'address':
      case 'row':
        return { title: `Row ${s.addresses[j]} for “${esc(phrase(s, j < 2 ? 2 : 3))}”`,
          html: `${j < 2 ? s.pair : s.triple} mod ${size} = ${s.addresses[j]}. Rows count from zero. Two phrases that collide here can select different rows in their other table.` };
      case 'e':
        return { title: 'Joined memory vector', html: 'Concatenate one row from each table in order. The four pairs make a single eight-number vector e.' };
      case 'h':
        return { title: `Context for ${word}`, html: 'The hidden state h from earlier layers serves as the query. This demo approximates those layers by adding a projection of the mean embedding so far to the current embedding.' };
      case 'k':
      case 'v':
        return { title: kind === 'k' ? 'Key from the lookup' : 'Value from the lookup',
          html: `${kind} = W<sub>${kind}</sub> e, where e joins the four rows and W<sub>${kind}</sub> is a learned matrix. ${kind === 'k' ? 'Compare this key with the hidden state to set the gate.' : 'The gate controls how much of this value to add.'}` };
      case 'gate':
        return { title: `Context gate for ${word}`,
          html: `Normalize the hidden state h and key k by their root mean squares. Sum matching products and divide by √6 for a score of ${f2(s.score)}. The sigmoid converts this to a gate α of ${pct(s.gate)}.` };
      case 'gated':
        return { title: 'Gated value', html: `Multiply every number in v by the same gate α, here ${pct(s.gate)}. Each token has its own gate, independent of any normalization across tokens.` };
      case 'o':
        return { title: `Output for ${word}`, html: `The four tables supplied rows ${s.addresses.join(', ')}. Context let ${pct(s.gate)} of the retrieved value through. Add this to the hidden state h.` };
      case 'result':
        return { title: `Output for ${word}`, html: 'Add the gated value αv to the hidden state h. The full model also applies a short causal convolution to the gated values before adding the result to h. Attention follows Engram.' };
    }
    return { title: '' };
  }
}
