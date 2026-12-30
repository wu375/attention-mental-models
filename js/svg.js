// Visual primitives: value-colored vectors and a zoomable camera.
// Nothing here animates on its own; the scene sets every property each frame.

import { clamp, lerp } from './math.js';

const NS = 'http://www.w3.org/2000/svg';

export function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

// ---------- colors ----------

export const WHITE = [255, 255, 255];
export const INK = [36, 36, 42];
// Cell values use one blue ramp (low = pale, high = deep), so the only warm color
// on screen is the attention weight.
const LOW = [216, 226, 245];
const MID = [140, 168, 226];
const HIGH = [30, 56, 150];
export const WEIGHT = '#ee7a12';
export const VALUE_RANGE = 2;

export function valueRGB(v, range = VALUE_RANGE) {
  const t = (clamp(v / range, -1, 1) + 1) / 2;
  return t < 0.5 ? mixRGB(LOW, MID, t * 2) : mixRGB(MID, HIGH, (t - 0.5) * 2);
}
export const mixRGB = (a, b, t) => a.map((v, i) => Math.round(lerp(v, b[i], t)));
export const rgb = (c) => `rgb(${c})`;

// ---------- Vec: one vector drawn as a column of cells ----------
//
// A vector can be cut into heads: `seg` cells per head, with a small gap between heads.

// Live bindings: a scene sets the cell size before building its vectors
// (the head variants use smaller cells so their taller layout fits on screen).
export let CELL = 16;
export let GAP = 3;
export let SEG_GAP = 10;
const PAD = 5;

export function setCellSize(cell) {
  CELL = cell;
  GAP = cell >= 16 ? 3 : 2;
  SEG_GAP = cell >= 16 ? 10 : 8;
}
const LETTERS = { q: 'q', k: 'k', v: 'v', c: 'c' };

// Sizes default to the current cell size; a Vec keeps the sizes it was built with,
// so scenes with different cell sizes can be on screen together.
const sizes = () => ({ cell: CELL, gap: GAP, segGap: SEG_GAP });
export const cellY = (i, seg = 0, z = sizes()) => i * (z.cell + z.gap) + (seg ? Math.floor(i / seg) * z.segGap : 0);
export const vecHeight = (d, seg = 0, z = sizes()) => cellY(d - 1, seg, z) + z.cell;

export class Vec {
  constructor(parent, { d, role = 'x', seg = 0, keepLabel = false }) {
    this.d = d;
    this.keepLabel = keepLabel;
    this.z = sizes();
    this.cell = this.z.cell;
    this.seg = seg && seg < d ? seg : 0;
    this.h = vecHeight(d, this.seg, this.z);
    const CELL = this.cell;
    this.g = el('g', {}, parent);
    this.bg = el('rect', { x: -PAD, y: -PAD, width: CELL + 2 * PAD, height: this.h + 2 * PAD, rx: 8, class: 'bg' }, this.g);
    this.cells = Array.from({ length: d }, (_, i) =>
      el('rect', { x: 0, y: cellY(i, this.seg, this.z), width: CELL, height: CELL, rx: 3, class: 'cell' }, this.g)
    );
    this.segRect = el('rect', { x: -3, width: CELL + 6, rx: 5, class: 'seg-hl' }, this.g);
    this.segRect.style.display = 'none';
    this.letter = el('text', { x: CELL / 2, y: -PAD - 8, 'text-anchor': 'middle', class: 'letter' }, this.g);
    this.flags = { hl: false, current: false, cached: false, ghost: false };
    this.range = VALUE_RANGE; // value that gets the deepest color
    this.ang = 0; // 0: upright column; −90: lying flat, first number on the left
    this.x = 0;
    this.y = 0;
    this.setRole(role);
    this.set(null);
    this.pos(0, 0);
  }

  _cls() {
    const on = Object.keys(this.flags).filter((k) => this.flags[k]);
    this.g.setAttribute('class', ['vec', `role-${this.role}`, ...on].join(' '));
  }

  setRole(role) {
    if (role === this.role) return;
    this.role = role;
    this.letter.textContent = LETTERS[role] ?? '';
    this._cls();
  }

  flag(name, on) {
    if (this.flags[name] === !!on) return;
    this.flags[name] = !!on;
    this._cls();
  }

  pos(x, y) {
    this.x = x;
    this.y = y;
    this._tf();
  }

  // Uniform scale about the vector's center (used to show a value scaled by its weight).
  scale(s) {
    this.s = s;
    this._tf();
  }

  // Turn toward lying flat (−90). pos() stays the top-left of what is drawn.
  turn(a) {
    this.ang = a;
    this.letter.style.display = a && !this.keepLabel ? 'none' : '';
    this.letter.setAttribute('transform', this.keepLabel ? `rotate(${-a},${this.cell / 2},${-PAD - 8})` : '');
    this._tf();
  }

  // size on screen, after turning
  get box() {
    const f = Math.abs(this.ang) / 90;
    return { w: lerp(this.cell, this.h, f), h: lerp(this.h, this.cell, f) };
  }

  _tf() {
    const s = this.s ?? 1;
    if (this.ang) {
      const { w, h } = this.box;
      this.g.setAttribute(
        'transform',
        `translate(${this.x + w / 2},${this.y + h / 2}) rotate(${this.ang}) scale(${s}) translate(${-this.cell / 2},${-this.h / 2})`
      );
    } else if (s === 1) this.g.setAttribute('transform', `translate(${this.x},${this.y})`);
    else this.g.setAttribute('transform', `translate(${this.x + (this.cell / 2) * (1 - s)},${this.y + (this.h / 2) * (1 - s)}) scale(${s})`);
  }

  // Top-center point, accounting for scale.
  top() {
    const s = this.s ?? 1;
    return { x: this.x + this.cell / 2, y: this.y + (this.h / 2) * (1 - s) - 6 * s };
  }

  get heads() {
    return this.seg ? this.d / this.seg : 1;
  }

  // Local y range of head j (the whole vector when it has no heads).
  segRange(j) {
    if (!this.seg) return { y0: 0, y1: this.h };
    return { y0: cellY(j * this.seg, this.seg, this.z), y1: cellY((j + 1) * this.seg - 1, this.seg, this.z) + this.cell };
  }

  // World y of head j's center, at scale 1.
  segMid(j) {
    const { y0, y1 } = this.segRange(j);
    return this.y + (y0 + y1) / 2;
  }

  // Outline one head (null hides it).
  segOutline(j) {
    if (j == null) {
      this.segRect.style.display = 'none';
      return;
    }
    const { y0, y1 } = this.segRange(j);
    this.segRect.style.display = '';
    this.segRect.setAttribute('y', y0 - 3);
    this.segRect.setAttribute('height', y1 - y0 + 6);
  }

  set(vals) {
    this.vals = vals;
    this.cells.forEach((c, i) => {
      const v = vals?.[i];
      c.setAttribute('fill', v != null ? rgb(valueRGB(v, this.range)) : 'transparent');
      c.classList.toggle('empty', v == null);
    });
  }

  // Fill strength per head (a number for all heads); the cell outlines stay, so an
  // unfilled head reads as an empty slot.
  reveal(fr = 1) {
    this.cells.forEach((c, i) => {
      const a = typeof fr === 'number' ? fr : fr[this.seg ? Math.floor(i / this.seg) : 0];
      c.style.fillOpacity = a;
    });
  }

  fade(o) {
    this.opacity = o;
    this.g.style.opacity = o;
  }

  // role tint + letter strength, so a role can fade in
  tint(o) {
    this.bg.style.opacity = o;
    this.letter.style.opacity = o;
  }

  show(on) {
    this.g.style.display = on ? '' : 'none';
  }
}

// ---------- Grid: a matrix drawn as cells (a fixed-size state) ----------
//
// Rows line up with an upright vector's cells, columns with a flat one's, so a value
// written in from the right and a key from below meet in the cells they fill.

export class Grid {
  constructor(parent, rows, cols) {
    this.z = sizes();
    this.rows = rows;
    this.cols = cols;
    this.range = VALUE_RANGE;
    const p = this.z.cell + this.z.gap;
    this.w = cols * p - this.z.gap;
    this.h = rows * p - this.z.gap;
    this.g = el('g', { class: 'grid' }, parent);
    this.cells = Array.from({ length: rows }, (_, i) =>
      Array.from({ length: cols }, (_, j) =>
        el('rect', { x: j * p, y: i * p, width: this.z.cell, height: this.z.cell, rx: 3, class: 'cell' }, this.g)
      )
    );
    this.frame = el('rect', { x: -4, y: -4, width: this.w + 8, height: this.h + 8, rx: 7, class: 'grid-frame' }, this.g);
    this.frame.style.opacity = 0;
    this.pos(0, 0);
  }

  // Color is the value (same ramp as vectors); strength is its size, so an empty
  // state looks empty and a fading one fades.
  set(M) {
    this.vals = M;
    this.base = this.cells.map((row, i) =>
      row.map((c, j) => {
        const v = M?.[i]?.[j];
        c.setAttribute('fill', v != null ? rgb(valueRGB(v, this.range)) : 'transparent');
        c.classList.toggle('empty', v == null);
        return v == null ? 1 : 0.22 + 0.78 * Math.min(1, Math.abs(v) / this.range) ** 0.5;
      })
    );
    this._paint();
  }

  // fill strength per column (null: all full), e.g. how much each column counts in a read
  columns(w) {
    this.colW = w;
    this._paint();
  }

  // fill strength per row (null: all full), e.g. how much each slot counts in a read
  rowWeights(w) {
    this.rowW = w;
    this._paint();
  }

  _paint() {
    this.cells.forEach((row, i) =>
      row.forEach((c, j) => (c.style.fillOpacity = (this.base?.[i]?.[j] ?? 1) * (this.colW ? this.colW[j] : 1) * (this.rowW ? this.rowW[i] : 1)))
    );
  }

  // an outline that lights up while the matrix is written to
  flash(o) {
    this.frame.style.opacity = o;
  }

  pos(x, y) {
    this.x = x;
    this.y = y;
    this.g.setAttribute('transform', `translate(${x},${y})`);
  }

  fade(o) {
    this.g.style.opacity = o;
  }

  show(on) {
    this.g.style.display = on ? '' : 'none';
  }
}

// ---------- Net: a small two-layer network as memory (Titans) ----------
//
// Drawn the usual way, layers stacked bottom to top: input cells (where the key or query
// lands), hidden cells, output cells (where the result appears). Every weight is a
// straight line, colored by its value, as wide as its size.
//   W₁: input i → hidden j      W₂: hidden j → output r

export class Net {
  // rows: y of the input, hidden and output rows (tops), relative to the net's origin
  constructor(parent, { d, hidden, rows }) {
    this.z = sizes();
    const p = this.z.cell + this.z.gap;
    const c = this.z.cell;
    this.range = VALUE_RANGE;
    this.wRange = 1;
    this.g = el('g', { class: 'net' }, parent);
    const width = d * p - this.z.gap;
    const hx0 = (width - (hidden * p - this.z.gap)) / 2;
    const inX = (i) => i * p + c / 2;
    const hX = (j) => hx0 + j * p + c / 2;
    this.layers = [el('g', {}, this.g), el('g', {}, this.g)];
    this.pulses = [el('g', { class: 'net-pulse' }, this.g), el('g', { class: 'net-pulse' }, this.g)];
    const edge = (l, x1, y1, x2, y2) => ({
      p: el('line', { x1, y1, x2, y2, class: 'net-edge' }, this.layers[l]),
      q: el('line', { x1, y1, x2, y2, class: 'net-glow' }, this.pulses[l]),
    });
    // edges[0][j][i]: W₁[j][i]; edges[1][r][j]: W₂[r][j]
    this.edges = [
      Array.from({ length: hidden }, (_, j) =>
        Array.from({ length: d }, (_, i) => edge(0, inX(i), rows.input, hX(j), rows.hidden + c))
      ),
      Array.from({ length: d }, (_, r) =>
        Array.from({ length: hidden }, (_, j) => edge(1, hX(j), rows.hidden, inX(r), rows.output + c))
      ),
    ];
    const slot = (x, y) => el('rect', { x, y, width: c, height: c, rx: 3, fill: 'transparent', class: 'cell empty' }, this.g);
    // empty slots for the input and output cells; vectors land on them
    for (let i = 0; i < d; i++) {
      slot(i * p, rows.input);
      slot(i * p, rows.output);
    }
    this.nodes = Array.from({ length: hidden }, (_, j) => {
      const n = slot(hx0 + j * p, rows.hidden);
      n.classList.add('net-node');
      return n;
    });
    this.setHidden(null);
    this.pulse(0, 0);
    this.pulse(1, 0);
    this.pos(0, 0);
  }

  // [W₁, W₂]
  setWeights(Ws) {
    this.Ws = Ws;
    Ws.forEach((M, l) =>
      M.forEach((row, a) =>
        row.forEach((w, b) => {
          const e = this.edges[l][a][b].p;
          e.setAttribute('stroke', rgb(valueRGB(w, this.wRange)));
          e.setAttribute('stroke-width', 0.6 + 2.4 * Math.min(1, Math.abs(w) / this.wRange));
        })
      )
    );
  }

  // hidden layer values (null: empty)
  setHidden(h) {
    this.nodes.forEach((n, j) => {
      const v = h?.[j];
      n.setAttribute('fill', v != null ? rgb(valueRGB(v, this.range)) : 'transparent');
      n.classList.toggle('empty', v == null);
    });
  }

  // how strongly a layer's lines show (a signal passing through lights them up)
  layer(l, o) {
    this.layers[l].style.opacity = o;
  }

  // a second set of lines over layer l, for the correction travelling back
  pulse(l, o, gradient = null) {
    if (gradient) {
      const max = Math.max(1e-9, ...gradient.flat().map(Math.abs));
      this.edges[l].forEach((row, i) => row.forEach((edge, j) => {
        const strength = Math.abs(gradient[i][j]) / max;
        edge.q.style.strokeOpacity = strength * 0.8;
        edge.q.style.strokeWidth = 0.5 + 3 * strength;
      }));
    }
    this.edges[l].flat().forEach(edge => {
      edge.q.removeAttribute('stroke-dasharray'); edge.q.removeAttribute('stroke-dashoffset');
    });
    this.pulses[l].style.opacity = o;
    this.pulses[l].style.display = o > 0 ? '' : 'none';
  }

  // Focus a real weight without changing its value encoding.
  focus(which) {
    this.edges.forEach((M, l) => M.forEach((row, i) => row.forEach((edge, j) => {
      edge.p.style.opacity = !which || (which.layer === l && which.row === i && which.col === j) ? 1 : .3;
    })));
  }

  // A finite wave travels from the output end of each edge toward its input.
  trace(l, p, gradient) {
    this.pulse(l, p > 0 && p < 1 ? 1 : 0, gradient);
    this.edges[l].flat().forEach(edge => {
      edge.q.setAttribute('pathLength', 1);
      edge.q.setAttribute('stroke-dasharray', '.22 1.22');
      edge.q.setAttribute('stroke-dashoffset', -1 + 1.22 * p);
    });
  }

  pos(x, y) {
    this.x = x;
    this.y = y;
    this.g.setAttribute('transform', `translate(${x},${y})`);
  }
}

// ---------- Camera ----------

export class Camera {
  constructor(group, { width, height }) {
    this.g = group;
    this.W = width;
    this.H = height;
  }

  set({ cx, cy, s }) {
    this.state = { cx, cy, s };
    this.g.setAttribute('transform', `translate(${this.W / 2},${this.H / 2}) scale(${s}) translate(${-cx},${-cy})`);
  }
}

// Interpolate camera states; zoom in log space so in and out feel symmetric.
export function lerpCam(a, b, p) {
  return {
    cx: lerp(a.cx, b.cx, p),
    cy: lerp(a.cy, b.cy, p),
    s: Math.exp(lerp(Math.log(a.s), Math.log(b.s), p)),
  };
}
