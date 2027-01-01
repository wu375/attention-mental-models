// A magnified operation, not a second narration panel. Every frame is a pure
// function of the current step, beat and progress, including backward scrubbing.
import { el, Grid, Vec } from './svg.js';
import { span } from './timeline.js';
import { lerp, lerpArr, lerpMat } from './math.js';

const n = x => (x !== 0 && Math.abs(x) < .005 ? x.toExponential(1) : x.toFixed(2)).replace('-', '−');
const pct = x => `${Math.round(x * 100)}%`;
const attrs = (node, values) => Object.entries(values).forEach(([k, v]) => node.setAttribute(k, v));
const visible = (node, on) => { node.style.display = on ? '' : 'none'; };
const label = (parent, x, y, text = '', cls = '') => {
  const node = el('text', { x, y, class: `wm-label ${cls}` }, parent);
  node.textContent = text;
  return node;
};
// Shared timing keeps the visible arrivals and the real memory updates aligned.
export const linearWrite = p => ({
  flight: span(p, .60, .70), addS: span(p, .70, .78),
  keyFlight: span(p, .82, .90), addZ: span(p, .90, .96),
});
// GDN first explains beta times error; the product and main memory share this clock.
export const productProgress = (kind, p) => kind === 'gdn' ? Math.max(0, Math.min(1, (p - .32) / .68)) : p;
export const linearSweepCell = (p, d) => {
  const cols = Math.min(3, d), count = Math.min(2, d) * cols;
  const index = Math.max(0, Math.min(count - 1, Math.floor((p - .12) / (.34 / count))));
  return { row: Math.floor(index / cols), col: index % cols };
};
export const updateProgress = p => [span(p, .12, .34), span(p, .38, .56), span(p, .60, .78)];
export const weightsDuringUpdate = (s, p) => {
  const progress = updateProgress(p);
  return s.W0.map((M, l) => M.map((row, i) => row.map((w, j) =>
    w + s.updateParts.reduce((sum, part, a) => sum + part[l][i][j] * progress[a], 0))));
};

export class WriteMotion {
  constructor(parent, { x, y, width, d, kind, memory, scales }) {
    this.kind = kind; this.d = d; this.scales = scales;
    this.scale = Math.min(1, width / 520);
    this.x = x + Math.max(0, (width - 520) / 2); this.y = y;
    this.memory = memory;
    this.backdrop = el('rect', { x: -100, y: -100, width: 960, height: 1100, fill: 'white', 'pointer-events': 'none' }, parent);
    visible(this.backdrop, false);
    this.g = el('g', { class: 'write-motion', transform: `translate(${this.x},${y}) scale(${this.scale})` }, parent);
    this.heading = label(this.g, 0, 0, '', 'wm-heading');
    this.subtitle = label(this.g, 0, 28, '', 'wm-subtitle');
    this.plot = el('g', {}, this.g);
    this.gridPane = el('g', {}, this.plot);
    this.gridTravel = el('g', {}, this.gridPane);
    this.grid = new Grid(this.gridTravel, d, d);
    this.sourcePane = el('g', {}, this.gridPane);
    this.keyTravel = el('g', { transform: 'translate(165,45) scale(1.35)' }, this.sourcePane);
    this.key = new Vec(this.keyTravel, { d, role: 'k', keepLabel: true });
    this.value = new Vec(this.sourcePane, { d, role: 'v' });
    this.key.turn(-90); this.key.pos(0, 0); this.key.tint(1);
    // Keep k (or Mamba's B) beside the flat row, clear of the subtitle and value label.
    attrs(this.key.letter, { x: this.key.cell / 2, y: this.key.h + 18, transform: `rotate(90,${this.key.cell / 2},${this.key.h + 18})` });
    this.value.pos(129.8, 99.425); this.value.scale(1.35); this.value.tint(1);
    this.rowLine = el('line', { class: 'wm-cross wm-value' }, this.gridPane);
    this.colLine = el('line', { class: 'wm-cross wm-key' }, this.gridPane);
    this.focusCell = el('rect', { width: 21.6, height: 21.6, rx: 4, class: 'wm-focus' }, this.gridPane);
    this.arithmetic = label(this.gridPane, 260, 255, '', 'wm-number wm-center');
    this.gridCaption = label(this.gridPane, 350, 145, '', 'wm-subtitle');

    // Each number gets its own signed number line. Target is a tick; prediction
    // is a dot. The connecting segment is the actual prediction gap.
    this.matchPane = el('g', {}, this.plot);
    this.matchLegend = label(this.matchPane, 12, 55, '○ before     ● prediction     │ target v', 'wm-subtitle');
    this.rails = Array.from({ length: d }, (_, i) => {
      const g = el('g', {}, this.matchPane), y = 83 + i * 29;
      label(g, 8, y + 6, `${i + 1}`, 'wm-dim');
      el('line', { x1: 70, x2: 440, y1: y, y2: y, class: 'wm-axis' }, g);
      const zero = el('line', { x1: 255, x2: 255, y1: y - 5, y2: y + 5, class: 'wm-axis' }, g);
      const gap = el('line', { y1: y, y2: y, class: 'wm-gap' }, g);
      const old = el('circle', { cy: y, r: 5, class: 'wm-old-dot' }, g);
      const target = el('line', { y1: y - 9, y2: y + 9, class: 'wm-target' }, g);
      const dot = el('circle', { cy: y, r: 5, class: 'wm-dot' }, g);
      const value = label(g, 458, y + 6, '', 'wm-number');
      return { g, zero, gap, old, target, dot, value };
    });
    this.axisLow = label(this.matchPane, 70, 254, '', 'wm-dim');
    label(this.matchPane, 255, 254, '0', 'wm-dim wm-center');
    this.axisHigh = label(this.matchPane, 440, 254, '', 'wm-dim wm-end');

    this.lossPane = el('g', {}, this.plot);
    this.squares = Array.from({ length: d }, (_, i) => {
      const x = 42 + i * 83;
      const error = label(this.lossPane, x, 88, '', 'wm-number wm-center');
      const box = el('rect', { rx: 2, class: 'wm-square' }, this.lossPane);
      const value = label(this.lossPane, x, 196, '', 'wm-number wm-center');
      const wire = el('path', { class: 'wm-axis', fill: 'none', d: `M${x} 205 V220 H260 V231`, pathLength: 1 }, this.lossPane);
      return { x, error, box, value, wire };
    });
    this.lossSum = label(this.lossPane, 260, 253, '', 'wm-number wm-center');

    this.weightPane = el('g', {}, this.plot);
    this.weightName = label(this.weightPane, 0, 61, '', 'wm-subtitle');
    this.parts = ['−θ ∇ℓ', '+η m previous', '−α W old'].map((name, i) => {
      const y = 102 + i * 40;
      const text = label(this.weightPane, 0, y + 6, name);
      const line = el('line', { x1: 165, x2: 420, y1: y, y2: y, class: 'wm-axis' }, this.weightPane);
      const bar = el('rect', { y: y - 5, height: 10, rx: 3, class: i === 0 ? 'wm-gradient-bar' : 'wm-part-bar' }, this.weightPane);
      const zero = el('line', { x1: 292.5, x2: 292.5, y1: y - 9, y2: y + 9, class: 'wm-axis' }, this.weightPane);
      const value = label(this.weightPane, 438, y + 6, '', 'wm-number');
      return { text, line, bar, zero, value };
    });
    this.weightValue = label(this.weightPane, 260, 244, '', 'wm-number wm-center');
    this.readPane = el('g', {}, this.plot);
    this.readNumeratorGroup = el('g', {}, this.readPane);
    label(this.readNumeratorGroup, 0, 65, 'S q: weighted sum');
    this.readNumerator = new Vec(this.readNumeratorGroup, { d });
    this.readNumerator.turn(-90); this.readNumerator.pos(48, 112); this.readNumerator.scale(1.65);
    this.readDenGroup = el('g', {}, this.readPane);
    label(this.readDenGroup, 265, 65, 'zᵀq: total weight');
    label(this.readDenGroup, 230, 126, '÷');
    this.readDen = label(this.readDenGroup, 350, 126, '', 'wm-number wm-center');
    this.readOutputGroup = el('g', {}, this.readPane);
    label(this.readOutputGroup, 0, 190, 'Normalized output');
    this.readOutput = new Vec(this.readOutputGroup, { d });
    this.readOutput.turn(-90); this.readOutput.pos(48, 228); this.readOutput.scale(1.65);
    this.retentionPane = el('g', {}, this.plot);
    label(this.retentionPane, 65, 62, 'Before retention');
    label(this.retentionPane, 335, 62, 'Retained context');
    this.retentionGrids = [65, 335].map(x => {
      const group = el('g', { transform: `translate(${x},82) scale(1.1)` }, this.retentionPane);
      return new Grid(group, d, d);
    });
    label(this.retentionPane, 253, 141, '→', 'wm-center');
    this.retentionPercent = label(this.retentionPane, 253, 177, '', 'wm-subtitle wm-center');
    this.retentionFocus = [65, 335].map(x => el('rect', { x, width: 17.6, height: 17.6, rx: 3, class: 'wm-focus' }, this.retentionPane));
    this.retentionNumber = label(this.retentionPane, 260, 252, '', 'wm-number wm-center');
    this.correctionPane = el('g', {}, this.plot);
    this.correctionRows = Array.from({ length: d }, (_, i) => {
      const y = 79 + i * 29;
      label(this.correctionPane, 8, y + 7, `${i + 1}`, 'wm-dim');
      el('line', { x1: 70, x2: 420, y1: y + 3, y2: y + 3, class: 'wm-axis' }, this.correctionPane);
      const error = el('rect', { y: y - 6, height: 7, rx: 2, class: 'wm-part-bar' }, this.correctionPane);
      const correction = el('rect', { y: y + 4, height: 7, rx: 2, fill: '#3a4fd0' }, this.correctionPane);
      el('line', { x1: 245, x2: 245, y1: y - 10, y2: y + 14, class: 'wm-axis' }, this.correctionPane);
      const number = label(this.correctionPane, 440, y + 8, '', 'wm-number');
      return { error, correction, number };
    });
    label(this.correctionPane, 245, 260, '0', 'wm-dim wm-center');
    const callout = el('foreignObject', { x: 0, y: 274, width: 520, height: 78 }, this.g);
    this.note = document.createElementNS('http://www.w3.org/1999/xhtml', 'div');
    this.note.className = 'wm-callout'; callout.appendChild(this.note);
    const equation = el('foreignObject', { x: 0, y: 360, width: 520, height: 76 }, this.g);
    this.equation = document.createElementNS('http://www.w3.org/1999/xhtml', 'div');
    this.equation.className = 'wm-equation'; equation.appendChild(this.equation);
    this.panes = [this.gridPane, this.matchPane, this.lossPane, this.weightPane, this.readPane, this.retentionPane, this.correctionPane];
  }

  show(on) {
    visible(this.backdrop, false);
    visible(this.g, on);
  }

  // In a guided comparison the two auxiliary plots can be the entire lesson.
  // Bring the original plot to the center of its 760-unit panel, then return it.
  magnify(amount) {
    if (!amount) return;
    visible(this.backdrop, true);
    this.backdrop.style.opacity = Math.min(1, amount / .14);
    const x = this.x + (55 - this.x) * amount;
    const y = this.y + (220 - this.y) * amount;
    const scale = this.scale + (1.25 - this.scale) * amount;
    this.g.setAttribute('transform', `translate(${x},${y}) scale(${scale})`);
  }
  text(title, subtitle, note, equation) {
    this.equation.style.opacity = 1;
    this.heading.textContent = title;
    this.subtitle.textContent = subtitle;
    this.note.textContent = note;
    // Do not rebuild the equation on every animation frame.
    if (this.equation.innerHTML !== equation) this.equation.innerHTML = equation;
  }
  draw(s, phase, p, matchRange = this.scales.match) {
    this.show(true);
    const arrive = span(p, 0, .10), depart = 1 - span(p, .97, 1);
    this.g.style.opacity = arrive * depart;
    this.g.setAttribute('transform', `translate(${this.x},${this.y + 10 * (1 - arrive)}) scale(${this.scale})`);
    this.panes.forEach(g => visible(g, false));
    if (phase === 'mix' && this.kind === 'linear') this.readLinear(s, p);
    else if (phase === 'decay') this.decay(s, p);
    else if (phase === 'append' && this.kind === 'gdn') {
      if (p < .32) {
        this.correction(s, p / .32);
        this.correctionPane.style.opacity = 1 - span(p, .28, .32);
      } else {
        this.product(s, productProgress(this.kind, p));
        this.gridPane.style.opacity = span(p, .32, .36);
      }
    }
    else if (phase === 'append' && this.kind !== 'titans') this.product(s, p);
    else if (phase === 'predict' || phase === 'recheck') this.match(s, phase, p, matchRange);
    else if (phase === 'loss') this.loss(s, p, matchRange);
    else if (phase === 'gradient' || phase === 'append') this.weight(s, phase, p);
    else { this.show(false); }
  }
  prepareGrid(M, range) {
    visible(this.gridPane, true);
    this.gridPane.style.opacity = 1;
    this.grid.range = Math.max(1e-6, range);
    this.grid.set(M); this.grid.fade(1); this.grid.flash(0);
    this.grid.cells.flat().forEach(c => { c.style.opacity = 1; c.removeAttribute('transform'); });
    this.gridTravel.setAttribute('transform', 'translate(165,80) scale(1.35)');
    this.sourcePane.style.opacity = 1;
    this.rowLine.style.opacity = this.colLine.style.opacity = 0;
    this.focusCell.style.opacity = 0;
    this.arithmetic.style.opacity = 1;
    this.gridCaption.textContent = '';
  }
  decay(s, p) {
    visible(this.retentionPane, true);
    const e = span(p, .25, .72);
    const retained = lerpMat(s.S0, s.Sd, e);
    this.retentionGrids.forEach((grid, i) => {
      grid.range = this.memory.range;
      grid.set(i === 0 ? s.S0 : retained);
    });
    let row = 0, col = 0;
    s.S0.forEach((r, i) => r.forEach((v, j) => { if (Math.abs(v) > Math.abs(s.S0[row][col])) { row = i; col = j; } }));
    this.retentionFocus.forEach((box, i) => attrs(box, { x: [65, 335][i] + col * 20.9, y: 82 + row * 20.9 }));
    this.retentionPercent.textContent = `keep ${pct(s.a)}`;
    this.retentionNumber.textContent = `One cell: ${n(s.S0[row][col])} → ${n(retained[row][col])}`;
    const mamba = this.kind === 'mamba2';
    this.text('Retain part of the old context', 'The same factor scales every cell in this head',
      mamba ? 'Old context is weakened before the new write arrives. The retention factor depends on this token.' : 'Predict from this retained state next. Retention and correction are separate operations.',
      mamba ? `h′ = a h<sub>old</sub> &nbsp; a = ${n(s.a)}` : `S′ = α S<sub>old</sub> &nbsp; α = ${n(s.a)}`);
  }
  correction(s, p) {
    visible(this.correctionPane, true);
    const grow = span(p, .18, .68), range = this.scales.error;
    this.correctionRows.forEach((r, i) => {
      [s.err[i], s.beta * s.err[i] * grow].forEach((v, j) => {
        const width = v / range * 175;
        attrs(j === 0 ? r.error : r.correction, { x: 245 + Math.min(0, width), width: Math.abs(width) });
      });
      r.number.textContent = n(s.beta * s.err[i] * grow);
    });
    this.text('Scale the error, not the full value', `Gray: error e     Blue: correction βe     β = ${n(s.beta)}`,
      'One β for all components: small error → small correction; zero error → no correction.',
      'e = v − S′k<br>correction = β e');
  }
  product(s, p) {
    this.prepareGrid(s.dS, this.memory.range);
    const source = this.kind === 'gdn' ? s.err : s.v;
    const factor = this.kind === 'gdn' ? s.beta : this.kind === 'mamba2' ? s.dt : 1;
    const { row, col } = linearSweepCell(p, this.d);
    const linear = this.kind === 'linear', timing = linearWrite(p);
    const cx = 165 + col * 25.65, cy = 80 + row * 25.65;
    this.key.range = Math.max(...s.k.map(Math.abs)); this.key.set(s.k);
    this.value.range = this.kind === 'gdn' ? this.scales.error : Math.max(1e-6, ...source.map(Math.abs)); this.value.set(source);
    this.key.letter.textContent = this.kind === 'mamba2' ? 'B' : 'k';
    this.value.letter.textContent = this.kind === 'gdn' ? 'e' : this.kind === 'mamba2' ? 'x' : 'v';
    const flight = linear ? timing.flight : span(p, .68, .86);
    this.gridTravel.setAttribute('transform', `translate(${lerp(165, (this.memory.x - this.x) / this.scale, flight)},${lerp(80, (this.memory.y - this.y) / this.scale, flight)}) scale(${lerp(1.35, 1 / this.scale, flight)})`);
    this.sourcePane.style.opacity = linear ? 1 : 1 - span(p, .58, .68);
    this.value.fade(linear ? 1 - span(p, .56, .60) : 1);
    this.key.fade(linear ? 1 - span(p, .92, .97) : 1);
    const keyFlight = linear ? timing.keyFlight : 0;
    this.keyTravel.setAttribute('transform', `translate(${lerp(165, (this.memory.x - this.x) / this.scale, keyFlight)},${lerp(45, (this.memory.y - 28 - this.y) / this.scale, keyFlight)}) scale(${lerp(1.35, 1 / this.scale, keyFlight)})`);
    [this.key, this.value].forEach((v, which) => v.cells.forEach((cell, i) => {
      const selected = p >= .12 && p < .56 && i === (which === 0 ? col : row);
      cell.style.stroke = selected ? (which === 0 ? 'var(--k)' : 'var(--v)') : 'none';
      cell.style.strokeWidth = selected ? 2 : 0;
    }));
    const cross = span(p, .08, .18) * (1 - span(p, .48, .60));
    attrs(this.rowLine, { x1: 150, x2: cx + 11, y1: cy + 11, y2: cy + 11 });
    attrs(this.colLine, { x1: cx + 11, x2: cx + 11, y1: 66, y2: cy + 11 });
    this.rowLine.style.opacity = this.colLine.style.opacity = cross;
    attrs(this.focusCell, { x: cx, y: cy }); this.focusCell.style.opacity = cross;
    this.grid.cells.forEach((r, i) => r.forEach((cell, j) => {
      const demo = i < 2 && j < Math.min(3, this.d);
      const start = demo ? .12 + (i * Math.min(3, this.d) + j) * (.34 / (Math.min(2, this.d) * Math.min(3, this.d))) : .46 + (i * this.d + j) * .0015;
      const a = span(p, start, start + .045);
      cell.style.opacity = a;
      const ox = j * 19 + 8, oy = i * 19 + 8;
      cell.setAttribute('transform', `translate(${ox * (1 - a)},${oy * (1 - a)}) scale(${a})`);
    }));
    this.grid.fade(1 - (linear ? timing.addS : span(p, .87, .97)));
    this.arithmetic.textContent = `${factor !== 1 ? `${n(factor)} × ` : ''}${n(source[row])} × ${n(s.k[col])} = ${n(s.dS[row][col])}`;
    const title = this.kind === 'gdn' ? 'Write the correction along the key' : this.kind === 'mamba2' ? 'Add new context after retention' : 'Multiply value × key, then add';
    this.arithmetic.style.opacity = linear ? 1 - span(p, .56, .60) : 1;
    const equation = this.kind === 'gdn' ? 'S<sub>new</sub> = S′ + <b>β e kᵀ</b>' : this.kind === 'mamba2' ? 'h<sub>new</sub> = a h<sub>old</sub> + <b>Δ x Bᵀ</b>' : 'S<sub>new</sub> = S<sub>old</sub> + <b>v kᵀ</b><br>z<sub>new</sub> = z<sub>old</sub> + k';
    this.text(linear && p >= .80 ? 'Add the key to z' : title,
      linear ? p >= .80 ? 'z keeps the sum of all keys so far' : 'One value component × one key component → one cell' : this.kind === 'gdn' ? 'β × error component × key component → one cell' : 'Δ × value component × key component → one cell',
      linear
        ? p < .60 ? 'The same multiplication builds every cell of the write.' : p < .80 ? 'The completed write moves into the memory and is added to it.' : 'Add each key component to the matching component of z.'
        : p < .68 ? this.kind === 'gdn' ? 'Use the mismatch e, not the full value v. The key directs where this correction is written.' : `Δ = ${n(s.dt)} scales the incoming write; a = ${n(s.a)} has already scaled the old context.` : 'Add this completed write to the retained state. No new memory slots are created.',
      linear ? p < .60 ? '' : p < .80 ? 'S<sub>new</sub> = S<sub>old</sub> + <b>v kᵀ</b>' : 'z<sub>new</sub> = z<sub>old</sub> + <b>k</b>' : p < .68 ? this.kind === 'gdn' ? 'write = β e kᵀ' : 'write = Δ x Bᵀ' : equation);
    if (linear) this.equation.style.opacity = p < .80 ? span(p, .60, .64) : span(p, .80, .84);
  }
  readLinear(s, p) {
    visible(this.readPane, true);
    this.readNumerator.range = this.readOutput.range = this.scales.read;
    this.readNumerator.set(s.S.map(row => row.reduce((sum, value, i) => sum + value * s.q[i], 0)));
    this.readOutput.set(s.o);
    this.readDen.textContent = n(s.den);
    this.readNumeratorGroup.style.opacity = span(p, .30, .44);
    this.readDenGroup.style.opacity = span(p, .46, .60);
    this.readOutputGroup.style.opacity = span(p, .62, .76);
    this.text('Read S, then normalize with z', 'The query uses both parts of memory',
      p < .46 ? 'S q combines the memory columns using the query.' : p < .62 ? 'zᵀq gives the total weight assigned to the values.' : 'Divide by the total weight to obtain a weighted average of the values.',
      p < .30 ? '' : p < .46 ? 'S q = Σ vᵢ (kᵢᵀq)' : 'output = <b>S q</b> / <b>(zᵀq)</b>');
    this.equation.style.opacity = p < .46 ? span(p, .30, .35) : span(p, .46, .51);
  }
  match(s, phase, p, range) {
    visible(this.matchPane, true);
    this.matchPane.style.opacity = 1;
    const check = phase === 'recheck', move = check ? span(p, .42, .76) : 0;
    this.matchLegend.textContent = check ? '○ before     ● prediction     │ target v' : '● prediction     │ target v';
    const after = s.predAfter;
    const values = check ? lerpArr(s.pred, after, move) : s.pred;
    const pos = v => 255 + v / range * 185;
    const targetReveal = check ? 1 : span(p, .56, .72);
    this.rails.forEach((r, i) => {
      r.g.style.opacity = check ? 1 : span(p, .36 + i * .025, .46 + i * .025);
      attrs(r.dot, { cx: pos(values[i]) });
      attrs(r.old, { cx: pos(s.pred[i]) }); r.old.style.opacity = check ? .55 : 0;
      attrs(r.target, { x1: pos(s.v[i]), x2: pos(s.v[i]) }); r.target.style.opacity = targetReveal;
      attrs(r.gap, { x1: pos(values[i]), x2: pos(s.v[i]) }); r.gap.style.opacity = targetReveal;
      r.value.textContent = n(values[i]);
    });
    this.axisLow.textContent = n(-range); this.axisHigh.textContent = n(range);
    const loss = values.reduce((a, v, i) => a + (v - s.v[i]) ** 2, 0);
    this.text(check ? 'Try the same key again' : 'Predict the value from the key',
      check ? 'The target stays fixed; the prediction can move.' : 'Six numbers in the prediction, six in the target',
      check ? `Squared error: ${n(s.loss)} → ${n(loss)}.${this.kind === 'gdn' ? ` Unit-length key: β closes ${pct(s.beta)} of each gap.` : ' This is a check, not another learning step.'}` : 'The value from this same token supplies the target. Each line shows the mismatch.',
      this.kind === 'titans' ? (check ? 'prediction after = M<sub>W new</sub>(k)' : 'prediction = M<sub>W old</sub>(k) &nbsp; ; &nbsp; e = v − M(k)') : (check ? 'S new k = S′k + β (v − S′k)' : 'prediction = S′k &nbsp; ; &nbsp; e = v − S′k'));
  }
  loss(s, p, railRange) {
    // Preserve the preceding number-line geometry, then carry each gap into
    // its own square. The six numbers keep their identities through the move.
    this.match(s, 'predict', 1, railRange);
    this.matchPane.style.opacity = 1 - span(p, .06, .20);
    visible(this.lossPane, true);
    const railX = v => 255 + v / railRange * 185;
    const range = this.scales.error;
    let sum = 0;
    this.squares.forEach((o, i) => {
      const a = span(p, .12 + i * .025, .45 + i * .025);
      const size = Math.abs(s.err[i]) / range * 58;
      const startX = Math.min(railX(s.v[i]), railX(s.pred[i]));
      const startWidth = Math.abs(railX(s.v[i]) - railX(s.pred[i]));
      const height = lerp(5, size, a), width = lerp(startWidth, size, a);
      attrs(o.box, { x: lerp(startX, o.x - size / 2, a), y: lerp(83 + i * 29 - 2.5, 142 - size / 2, a), width, height });
      o.box.style.opacity = span(p, .05, .15);
      o.error.textContent = n(s.err[i]);
      o.error.style.opacity = span(p, .36, .56);
      o.value.textContent = n(s.err[i] ** 2);
      o.value.style.opacity = a;
      const gather = span(p, .53 + i * .018, .64 + i * .018);
      o.wire.style.opacity = gather * .7;
      o.wire.style.strokeDasharray = `${gather} 1`;
      sum += s.err[i] ** 2 * gather;
    });
    this.lossSum.textContent = `sum${p < .73 ? " so far" : " of squared errors"} = ${n(sum)}`;
    this.text('Turn each mismatch into a loss', 'Square each residual, then add the six areas',
      'Bigger mismatches make larger squares. A matching prediction contributes zero.',
      'ℓ = Σ eᵢ² = ‖M<sub>W old</sub>(k) − v‖²');
  }
  weight(s, phase, p) {
    visible(this.weightPane, true);
    const f = s.weightFocus, updating = phase === 'append';
    const progress = updating ? updateProgress(p) : [span(p, .32, .72), 0, 0];
    const range = this.scales.update;
    this.weightName.textContent = `One actual weight: layer ${f.layer + 1}, row ${f.row + 1}, column ${f.col + 1}`;
    this.parts.forEach((o, i) => {
      const v = f.parts[i] * progress[i], length = v / range * 112;
      attrs(o.bar, { x: 292.5 + Math.min(0, length), width: Math.abs(length) });
      o.value.textContent = n(v);
      [o.text, o.line, o.zero, o.value].forEach(node => { node.style.opacity = updating || i === 0 ? 1 : .22; });
    });
    const value = f.before + (updating ? f.parts.reduce((a, v, i) => a + v * progress[i], 0) : 0);
    this.weightValue.textContent = updating ? `weight: ${n(f.before)} → ${n(value)}` : `gradient ∂ℓ/∂w = ${n(f.gradient)};  weight stays ${n(f.before)}`;
    this.text(updating ? 'Three contributions move the weights' : 'Trace the loss back to each weight',
      updating ? 'One update, separated into its three contributions' : 'A backward signal computes how each weight affects the loss',
      updating ? 'The same rule updates every weight. Momentum and decay can act even at zero error.' : `New step size: ${n(s.gradientStepNorm)} (θ = ${n(s.theta)}). Error, sensitivity and learning rate all matter.`,
      updating ? 'm = η m<sub>previous</sub> − θ ∇<sub>W</sub>ℓ<br>W<sub>new</sub> = (1 − α) W<sub>old</sub> + m' : 'gradient-descent core: W ← W − θ ∇<sub>W</sub>ℓ');
  }
}
