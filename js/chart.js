// Memory against tokens read: one straight line per method, all on one scale (a cache
// climbs; a fixed-size memory is flat).
// The method(s) on stage are blue, with a dot at the tokens read so far and a dashed
// line ahead; the other methods stay faint for reference.

import { el } from './svg.js';
import { VARIANTS, memoryAt, fullName } from './model.js';

const W = 220;
const H = 132;
const BOX = { l: 6, r: 160, t: 22, b: 108 };
const shortName = (v) => v.abbr || v.name.split(' ')[0];

export class MemoryChart {
  constructor(svg) {
    this.svg = svg;
    this.marks = [];
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  }

  // on: the methods on stage; T: tokens in the sentence
  set(on, T) {
    const svg = this.svg;
    svg.replaceChildren();
    this.on = on;
    const top = Math.max(...VARIANTS.map((v) => memoryAt(v, T)));
    const X = (n) => BOX.l + (n / T) * (BOX.r - BOX.l);
    const Y = (m) => BOX.b - (m / top) * (BOX.b - BOX.t);
    this.X = X;
    this.Y = Y;
    el('path', { d: `M${BOX.l} ${BOX.t} V${BOX.b} H${BOX.r}`, class: 'chart-axis' }, svg);
    const xl = el('text', { x: BOX.r, y: BOX.b + 18, 'text-anchor': 'end', class: 'chart-label' }, svg);
    xl.textContent = 'tokens read';
    const yl = el('text', { x: BOX.l, y: 10, class: 'chart-label' }, svg);
    yl.textContent = 'numbers kept';
    const line = (v, cls) => el('path', { d: `M${X(0)} ${Y(memoryAt(v, 0))} L${X(T)} ${Y(memoryAt(v, T))}`, class: cls }, svg);
    for (const v of VARIANTS) {
      if (on.some((o) => o.id === v.id)) continue;
      el('title', {}, line(v, 'chart-other')).textContent = fullName(v);
    }
    // names at the line ends, nudged apart when two lines end close together
    const ends = on.map((v) => Y(memoryAt(v, T)) + 4);
    if (ends.length === 2 && Math.abs(ends[0] - ends[1]) < 13) {
      const mid = (ends[0] + ends[1]) / 2;
      const [a, b] = ends[0] <= ends[1] ? [0, 1] : [1, 0];
      ends[a] = mid - 6.5;
      ends[b] = mid + 6.5;
    }
    this.marks = on.map((v, j) => {
      line(v, 'chart-ahead');
      const name = el('text', { x: X(T) + 6, y: ends[j], class: 'chart-name' }, svg);
      name.textContent = shortName(v);
      return {
        v,
        solid: el('path', { class: 'chart-line' }, svg),
        dot: el('circle', { r: 3.5, class: 'chart-dot' }, svg),
        value: on.length === 1 ? el('text', { 'text-anchor': 'end', class: 'chart-value' }, svg) : null,
      };
    });
  }

  // ns: tokens read so far by each method on stage (fractional while an entry is added)
  progress(ns) {
    const { X, Y } = this;
    this.marks.forEach((m, j) => {
      const n = ns[j] ?? 0;
      const x = X(n);
      const y = Y(memoryAt(m.v, n));
      m.solid.setAttribute('d', `M${X(0)} ${Y(memoryAt(m.v, 0))} L${x} ${y}`);
      m.dot.setAttribute('cx', x);
      m.dot.setAttribute('cy', y);
      m.dot.style.display = n > 0 ? '' : 'none';
      if (m.value) {
        m.value.setAttribute('x', x - 6);
        m.value.setAttribute('y', y - 7);
        m.value.textContent = n > 0 ? Math.round(memoryAt(m.v, n)) : '';
      }
    });
  }
}
