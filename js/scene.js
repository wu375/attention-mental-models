// Causal softmax self-attention and its multi-head variants, drawn as a pure function of time.
//
// One layout for every variant, so switching variants changes only what really differs
// (time runs left → right; data flows bottom → top):
//
//   output   o_0 o_1 …            weighted sum of values (one slice per head)
//              ╲ │ ╱               curves: value → output, width = weight
//   ┌ KV cache ───────────┐
//   │ values  v_0 v_1 …   │      single head: scaled by weight; heads: one head at a time
//   │ weights 41%  9% …   │      single head: numbers; heads: one row of chips per head
//   │ keys    k_0 k_1 …   │      column height = numbers cached per token
//   └─────────────────────┘
//   ┌ latent cache ───────┐      MLA only: keys and values above are rebuilt from this
//   └─────────────────────┘
//            q  k  v              the current token, split
//   tokens   x_0 x_1 …
//
// draw(time) = renderState(previous beat's end) + apply<Beat>(progress p).
// renderState is the settled state after a beat; each apply function stages the
// beat with sub-phases of p (see span()), so motion reads one idea at a time.

import { el, Vec, Camera, vecHeight, setCellSize, lerpCam, WEIGHT, mixRGB, rgb } from './svg.js';
import { ease, span, buildTimeline, locate, BEAT_ORDER } from './timeline.js';
import { clamp, lerp, lerpArr } from './math.js';
import { kvHead, cachePerToken, fullName } from './model.js';

const DIM = 0.22;
let UID = 0; // ids for per-scene SVG defs (several scenes share one document)
const GROUP_GAP = 6;
const SCORE_GRAY = [128, 128, 136];
const ORANGE = [238, 122, 18];

// Base durations (ms) for the first token. Later tokens play faster: the first
// one carries the explanation, the rest show the pattern repeating.
const MS = { intro: 4800, focus: 2400, project: 3800, append: 3400, expand: 3800, softmax: 3200, mix: 5000, outro: 6000 };
const scoreMs = (t) => 1500 + 1000 * (t + 1);
const mixMs = (H) => (H > 1 ? 1800 + 1500 * H : MS.mix);
const pace = (t) => (t === 0 ? 1 : t === 1 ? 0.75 : 0.55);

// ---------- captions ----------

const FIRST = {
  single: {
    project: 'Three learned projections turn it into a query, a key and a value',
    append: 'The key and value are appended to the cache, never overwritten',
    score: 'The query is compared with every key in the cache',
    softmax: 'Softmax turns the scores into weights that add up to 100%',
    mix: 'Each value contributes to the output in proportion to its weight',
    outro: 'The cache grows by one key and value per token, and every read scans all of it',
  },
  mha: {
    project: 'The query, key and value are each cut into four heads',
    append: 'Every head keeps its own key and value in the cache',
    score: 'Each head compares its slice of the query with the same slice of every key',
    softmax: 'Each head gets its own weights',
    mix: 'Each head mixes its own value slices and fills its part of the output',
    outro: 'Four heads, four reading patterns, and four keys and values per token in the cache',
  },
  gqa: {
    project: 'Four query heads, but only two key and value heads',
    append: 'The cache holds two key and value heads: half of multi-head',
    score: 'Query heads 1 and 2 share one key head; 3 and 4 share the other',
    softmax: 'Heads that share keys still get different weights, because their queries differ',
    mix: 'Each pair of heads reads the same value slices with different weights',
    outro: 'Query heads share keys and values in groups, so the cache is half the size',
  },
  mqa: {
    project: 'Four query heads, one key and one value',
    append: 'The cache holds a single key and value per token',
    score: 'All four query heads compare with the same key',
    softmax: 'Same keys, different queries: the weights still differ per head',
    mix: 'All heads read the same values, each with its own weights',
    outro: 'One shared key and value: the smallest cache, but heads differ only through their queries',
  },
  mla: {
    project: 'The token becomes a query and a small latent vector',
    append: 'Only the latent is cached',
    expand: 'To read, each latent is expanded into keys and values for every head',
    score: 'Each head compares with its rebuilt keys, as in multi-head',
    softmax: 'Each head gets its own weights',
    mix: 'Each head mixes its rebuilt value slices',
    outro: 'A cache about as small as multi-query, with full per-head keys and values rebuilt on read',
  },
};

const LATER = {
  project: 'Query, key, value',
  append: 'Append the key and value',
  expand: 'Rebuild keys and values',
  score: 'Compare the query with every key',
  softmax: 'Softmax: scores become weights',
  mix: 'Weighted sum of the values',
};
const LATER_HEADS = { score: 'Each head compares', softmax: 'Softmax per head', mix: 'Each head writes its slice' };
const LATER_MLA = { project: 'Query and latent', append: 'Append the latent' };

function caption(spec, id, t, word) {
  if (id === 'intro') return 'A sequence of token vectors';
  if (id === 'focus') return t === 0 ? 'Tokens are processed one at a time' : `Next: “${word}”`;
  const first = FIRST[spec.id];
  if (id === 'outro') return first.outro;
  if (t === 0) return first[id];
  return (spec.latent && LATER_MLA[id]) || (spec.H > 1 && LATER_HEADS[id]) || LATER[id];
}

const fmtScore = (s) => (s < 0 ? `−${Math.abs(s).toFixed(2)}` : s.toFixed(2));
// Keep tiny, nonzero attention shares distinct from a masked-out position.
export function fmtPct(w, decimals = 0) {
  const value = (100 * w).toFixed(decimals);
  if (w > 0 && +value === 0) return decimals ? '<0.1%' : '<1%';
  if (w < 1 && +value === 100) return decimals ? '>99.9%' : '>99%';
  return value + '%';
}

// Each head takes a turn during the output mix. Guides can pause before
// the active slice fades without guessing the timing of the other heads.
export function headPhase(heads, index) {
  const width = .87 / heads, start = .1 + index * width;
  return { start, width, active: start + .18 * width, filled: start + .78 * width };
}

export class Scene {
  // width/height: the world the camera frames (the full stage is 1200 × 900; a compare
  // panel is narrower).
  constructor(svg, { onHover, canInspect, onPick, redraw, width = 1200, height = 900 } = {}) {
    this.W = width;
    this.H = height;
    this.onHover = onHover || (() => {});
    this.canInspect = canInspect || (() => true);
    this.onPick = onPick || (() => {});
    this.redraw = redraw || (() => {});
    this.world = el('g', {}, svg);
    this.camera = new Camera(this.world, { width: this.W, height: this.H });
    this.steps = [];
    this.hoverCol = null;
  }

  get T() {
    return this.steps.length;
  }

  // ---------- build ----------

  load(steps, spec) {
    this.steps = steps;
    this.spec = spec;
    const { H, G, dh, latent } = spec;
    this.multi = H > 1;
    this.mla = !!latent;
    this.beats = this.mla
      ? ['focus', 'project', 'append', 'expand', 'score', 'softmax', 'mix']
      : ['focus', 'project', 'append', 'score', 'softmax', 'mix'];
    this.BI = Object.fromEntries(this.beats.map((b, i) => [b, i]));
    this.LAST = this.beats.length - 1;

    // sizes: the head variants use smaller cells so the whole layout fits on screen
    setCellSize(this.multi ? 12 : 16);
    this.cell = this.multi ? 12 : 16;
    this.chip = this.multi ? 10 : 12;
    this.chipPitch = this.chip + 3;
    const d = H * dh;
    const seg = this.multi ? dh : 0;
    this.kvd = this.mla ? d : G * dh; // the key/value rows (rebuilt ones, for MLA)
    this.hx = vecHeight(d);
    this.ho = vecHeight(d, seg);
    this.hkv = vecHeight(this.kvd, seg);
    this.hc = latent ? vecHeight(latent) : 0;
    this.laneH = this.multi ? (H - 1) * this.chipPitch + this.chip + (G - 1) * GROUP_GAP : 0;
    this.qdx = this.multi ? -40 : -30; // where q parks, left of the key it is compared with

    // layout (the single-head numbers reproduce the original explainer)
    const Y = {};
    Y.out = 20;
    Y.v = Y.out + this.ho + (this.multi ? 84 : 119);
    Y.lane = Y.v + this.hkv + (this.multi ? 24 : 27);
    Y.k = this.multi ? Y.lane + this.laneH + 24 : Y.lane + 44;
    let below = Y.k + this.hkv;
    if (this.mla) {
      Y.c = below + 52;
      below = Y.c + this.hc;
    }
    Y.split = below + (this.multi ? 62 : 57);
    this.splitH = this.multi ? this.ho : this.hx;
    Y.tok = Y.split + this.splitH + (this.multi ? 44 : 29);
    Y.word = Y.tok + this.hx + (this.multi ? 25 : 27);
    this.Y = Y;

    this.world.replaceChildren();
    this.world.setAttribute('class', this.multi ? 'heads' : '');
    const T = steps.length;
    this.pitch = clamp((this.W - 220 - (this.W < 1200 ? 50 : 0)) / Math.max(T, 1), this.W < 1200 ? 60 : 84, 130);
    this.x0 = this.W / 2 - ((T - 1) * this.pitch) / 2 - this.cell / 2;

    const L = (cls) => el('g', { class: cls }, this.world);
    const titleLayer = L('title');
    const posterLayer = L('poster');
    const labelLayer = L('labels');
    const boxLayer = L('box-layer');
    const threadLayer = L('threads');
    const laneLayer = L('lane');
    const wireLayer = L('wires');
    const cacheLayer = L('cache');
    const outLayer = L('outputs');
    const tokLayer = L('tokens');
    const flyLayer = L('flyers');
    const floatLayer = L('floaters');

    // title card
    this.title = titleLayer;
    const tt = el('text', { x: this.W / 2, y: Y.tok - 120, 'text-anchor': 'middle', class: 'title-main' }, titleLayer);
    tt.textContent = spec.name;
    const ts = el('text', { x: this.W / 2, y: Y.tok - 84, 'text-anchor': 'middle', class: 'title-sub' }, titleLayer);
    ts.textContent = spec.sub;

    // cache container. Its right end fades out over an empty slot, where the next
    // token's entry will go; its name says how fast it grows (hover: the details).
    const fid = `cache-fade-${++UID}`;
    const defs = el('defs', {}, boxLayer);
    this.fadeGrad = el('linearGradient', { id: `${fid}-g`, gradientUnits: 'userSpaceOnUse' }, defs);
    el('stop', { offset: 0, 'stop-color': '#fff' }, this.fadeGrad);
    el('stop', { offset: 1, 'stop-color': '#000' }, this.fadeGrad);
    const mask = el('mask', { id: fid, maskUnits: 'userSpaceOnUse', x: -5000, y: -5000, width: 10000, height: 10000 }, defs);
    this.fadeRect = el('rect', { fill: `url(#${fid}-g)` }, mask);
    this.boxG = el('g', { mask: `url(#${fid})` }, boxLayer);
    this.box = el('rect', { class: 'cache-box', rx: 14 }, this.boxG);
    this.nextSlot = (this.mla ? [[latent, 0, Y.c]] : [[this.kvd, seg, Y.k], [this.kvd, seg, Y.v]]).map(([dim, sg, y]) => {
      const v = new Vec(boxLayer, { d: dim, role: this.mla ? 'c' : 'k', seg: sg });
      v.flag('cached', true);
      v.bg.style.display = 'none';
      v.y0 = y;
      return v;
    });
    this.boxLabel = el('text', { class: 'row-label box-name' }, boxLayer);
    this.boxLabel.textContent = this.mla ? 'latent cache' : 'KV cache';
    this.rateLabel = el('tspan', { class: 'box-rate', dx: 12 }, this.boxLabel);
    this.rateLabel.textContent = `(grows ${cachePerToken(spec)} per token)`;

    const lx = this.colX(0) - 34;
    const label = (txt, y, h) => {
      const t = el('text', { x: lx, y: y + h / 2 + 4, 'text-anchor': 'end', class: 'row-label' }, labelLayer);
      t.textContent = txt;
      return t;
    };
    this.labels = {
      out: label('output', Y.out, this.ho),
      v: label(this.mla ? 'rebuilt values' : 'values', Y.v, this.hkv),
      k: label(this.mla ? 'rebuilt keys' : 'keys', Y.k, this.hkv),
    };
    if (this.mla) this.labels.c = label('latents', Y.c, this.hc);
    // "scores" during scoring, "weights" after softmax
    const wy = this.multi ? Y.lane + this.laneH / 2 + 4 : Y.lane;
    this.labels.w = el('text', { x: lx, y: wy, 'text-anchor': 'end', class: 'row-label' }, labelLayer);

    const hover = (node, info) => {
      node.addEventListener('mouseenter', (e) => this._hover(info, e));
      node.addEventListener('mousemove', (e) => this._hover(info, e, true));
      node.addEventListener('mouseleave', () => this._unhover(info));
    };
    hover(this.box, { kind: 'box' });
    hover(this.boxLabel, { kind: 'box' });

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

    const column = (layer, dim, role, kind, key, y, ghost = false) =>
      steps.map((s, i) => {
        const v = new Vec(layer, { d: dim, role, seg: role === 'c' ? 0 : seg });
        v.set(s[key]);
        v.pos(this.colX(i), y);
        v.flag('cached', true); // row labels name them; no per-vector letters
        v.flag('ghost', ghost);
        hover(v.g, { kind, i });
        return v;
      });
    // for MLA, the key and value rows are rebuilt from the latent cache on every read
    this.K = column(cacheLayer, this.kvd, 'k', this.mla ? 'rk' : 'k', 'k', Y.k, this.mla);
    this.V = column(cacheLayer, this.kvd, 'v', this.mla ? 'rv' : 'v', 'v', Y.v, this.mla);
    this.C = this.mla ? column(cacheLayer, latent, 'c', 'c', 'c', Y.c) : [];
    this.O = column(outLayer, d, 'o', 'o', 'o', Y.out);

    // single head: per-entry score / weight number, between the value and the key
    this.wl = this.multi
      ? []
      : steps.map((_, i) => {
          const t = el('text', { x: this.colX(i) + this.cell / 2, y: Y.lane, 'text-anchor': 'middle', class: 'wlabel' }, laneLayer);
          hover(t, { kind: 'w', i });
          return t;
        });

    // heads: one row of chips per query head (score, then weight), grouped by key/value head
    this.chips = this.multi
      ? Array.from({ length: H }, (_, h) =>
          steps.map((_, i) => {
            const r = el(
              'rect',
              { x: this.colX(i) + this.cell / 2 - this.chip / 2, y: Y.lane + this._chipRowY(h), width: this.chip, height: this.chip, rx: 3, class: 'chip' },
              laneLayer
            );
            hover(r, { kind: 'hw', h, i });
            return r;
          })
        )
      : [];

    // value → output curves
    this.threads = steps.map((_, i) => {
      const p = el('path', { class: 'thread', fill: 'none', stroke: WEIGHT, 'stroke-linecap': 'round', pathLength: 1 }, threadLayer);
      if (this.multi) p.style.pointerEvents = 'none';
      else hover(p, { kind: 'w', i });
      return p;
    });

    // query head → key head wiring, while the query sits next to a key
    this.wires = this.multi
      ? Array.from({ length: H }, () => el('path', { class: 'wire', fill: 'none' }, wireLayer))
      : [];

    // single head: copies of values travelling along the curves during the weighted sum
    this.flyers = this.multi
      ? []
      : steps.map(() => {
          const f = new Vec(flyLayer, { d, role: 'v' });
          f.flag('cached', true);
          return f;
        });

    // the current token's projections
    this.fq = new Vec(floatLayer, { d, role: 'q', seg });
    hover(this.fq.g, { kind: 'q' });
    if (this.mla) {
      this.fc = new Vec(floatLayer, { d: latent, role: 'c' });
      hover(this.fc.g, { kind: 'fc' });
      this.split = [this.fq, this.fc];
      this.splitKeys = ['q', 'c'];
      this.splitOff = [-24, 24];
    } else {
      this.fk = new Vec(floatLayer, { d: G * dh, role: 'k', seg });
      this.fv = new Vec(floatLayer, { d: G * dh, role: 'v', seg });
      hover(this.fk.g, { kind: 'fk' });
      hover(this.fv.g, { kind: 'fv' });
      this.split = [this.fq, this.fk, this.fv];
      this.splitKeys = ['q', 'k', 'v'];
      this.splitOff = [-34, 0, 34];
    }
    // copies of x that rise and then turn into the projections (when the shapes differ)
    this.morph = !this.multi;
    this.xcopies = this.morph ? [] : this.split.map(() => new Vec(floatLayer, { d, role: 'x' }));

    this._buildPoster(posterLayer, spec);

    // timeline
    const list = [{ id: 'intro', t: 0, dur: MS.intro }];
    steps.forEach((_, t) =>
      this.beats.forEach((id) => {
        const base = id === 'score' ? scoreMs(t) : id === 'mix' ? mixMs(H) : MS[id];
        list.push({ id, t, dur: base * pace(t) });
      })
    );
    list.push({ id: 'outro', t: T - 1, dur: MS.outro });
    this.tl = buildTimeline(list);
    return this.tl;
  }

  colX(i) {
    return this.x0 + i * this.pitch;
  }

  // The overview: one static frame with every part of the method on screen, titled,
  // with links to the paper(s). Built once per load; placed by drawOverview().
  _buildPoster(layer, spec) {
    this.poster = layer;
    const cx = this.W / 2;
    const top = this.Y.out - 104;
    const name = el('text', { x: cx, y: top, 'text-anchor': 'middle', class: 'poster-title' }, layer);
    name.textContent = fullName(spec);
    const sub = el('text', { x: cx, y: top + 30, 'text-anchor': 'middle', class: 'poster-sub' }, layer);
    sub.textContent = spec.sub;
    const papers = el('text', { x: cx, y: top + 56, 'text-anchor': 'middle', class: 'poster-papers' }, layer);
    spec.papers.forEach((pp, i) => {
      const a = el('a', { href: pp.url, target: '_blank', rel: 'noopener' }, papers);
      const ts = el('tspan', { dx: i ? 18 : 0 }, a);
      ts.textContent = pp.label;
    });

    const arrow = () => el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, layer);
    // faded copies of the current token's projections, where they were split off
    this.trails = this.split.map((f) => {
      const v = new Vec(layer, { d: f.d, role: f.role, seg: f.seg });
      v.g.style.pointerEvents = 'none';
      return v;
    });
    this.flowUp = this.split.map(arrow); // token → each projection
    this.flowTo = this.split.map(arrow); // each projection → where it went
    this.flowLatent = this.mla ? this.steps.map(arrow) : []; // latent → rebuilt key and value
  }

  _flow(p, a, b, mode = 'straight') {
    let d;
    if (mode === 'turn') d = `M${a.x} ${a.y} C${a.x} ${b.y} ${a.x} ${b.y} ${b.x} ${b.y}`;
    else {
      const my = (a.y + b.y) / 2;
      d = `M${a.x} ${a.y} C${a.x} ${my} ${b.x} ${my} ${b.x} ${b.y}`;
    }
    p.setAttribute('d', d);
  }

  // How spread out token t's read is (mean entropy of its weights over heads).
  spread(t) {
    const ent = (w) => -w.reduce((a, x) => a + (x > 0 ? x * Math.log(x) : 0), 0);
    return this.steps[t].w.reduce((a, w) => a + ent(w), 0) / this.steps[t].w.length;
  }

  // The token the overview shows: the most spread-out read (at least the third token),
  // so the weights land on several entries rather than one. `also` adds other scenes'
  // spreads, so two methods side by side show the same token.
  posterToken(also = []) {
    let best = this.T - 1;
    let score = -1;
    for (let t = Math.min(2, this.T - 1); t < this.T; t++) {
      const e = [this, ...also].reduce((a, sc) => a + sc.spread(t), 0);
      if (e >= score - 1e-9) {
        score = e;
        best = t;
      }
    }
    return best;
  }

  // cam: optional camera override (side by side, both overviews share one zoom)
  drawOverview(t = this.posterToken(), cam = null) {
    const s = this.steps[t];
    const Y = this.Y;
    this.inspecting = null;
    this.renderState(t, this.BI.softmax);
    this.cur = { id: 'overview', t };
    this.camera.set(cam ?? this.camPoster());
    this.poster.style.display = '';

    // the read, as it looks part-way through the weighted sum
    const o = this.O[t];
    o.show(true);
    o.flag('current', true);
    this.labels.out.style.opacity = 1;
    const w = s.w[0];
    if (this.multi) {
      const g = kvHead(this.spec, 0);
      for (let i = 0; i <= t; i++) {
        this._setValueLook(i, this._vLook(w, i));
        this.V[i].segOutline(g);
        for (let r = 1; r < this.spec.H; r++) this._chip(r, i, this._weightLook(s, r, i), 0.4);
      }
      o.segOutline(0);
    }
    for (let i = 0; i <= t; i++) this._setThread(i, t, w[i], 1);

    // where the current token's projections came from, and where they went
    const tok = this.tokens[t];
    const mid = (v) => v.x + this.cell / 2;
    this.trails.forEach((v, j) => {
      const sp = this._splitPos(t, j);
      v.set(s[this.splitKeys[j]]);
      v.pos(sp.x, sp.y);
      v.fade(0.4);
      this._flow(this.flowUp[j], { x: mid(tok), y: Y.tok - 8 }, { x: sp.x + this.cell / 2, y: sp.y + v.h + 7 });
    });
    const start = (j) => ({ x: mid(this.trails[j]), y: this.trails[j].y - 8 });
    const right = (v, y) => ({ x: v.x + this.cell / 2 + (this.cell / 2 + 8) * (v.s ?? 1), y });
    this._flow(this.flowTo[0], start(0), { x: mid(this.fq), y: this.fq.y + this.fq.h + 8 });
    if (this.mla) {
      this._flow(this.flowTo[1], start(1), right(this.C[t], Y.c + this.hc / 2), 'turn');
      this.flowLatent.forEach((p, i) => {
        p.style.display = i <= t ? '' : 'none';
        this._flow(p, { x: this.colX(i) + this.cell / 2, y: Y.c - 7 }, { x: this.colX(i) + this.cell / 2, y: Y.k + this.hkv + 8 });
      });
    } else {
      this._flow(this.flowTo[1], start(1), { x: mid(this.K[t]), y: Y.k + this.hkv + 8 });
      this._flow(this.flowTo[2], start(2), right(this.V[t], Y.v + this.hkv / 2), 'turn');
    }
    return { caption: '', captionOpacity: 0 };
  }

  _chipRowY(h) {
    return h * this.chipPitch + kvHead(this.spec, h) * GROUP_GAP;
  }

  // ---------- cameras ----------

  camIntro() {
    const w = (this.T - 1) * this.pitch + this.cell;
    return { cx: this.W / 2, cy: this.Y.tok + (this.multi ? -20 : 22), s: clamp(1000 / (w + 260), 1, 1.8) };
  }
  // Frame every word and leave room for the projections at both ends.
  camTokenRow() {
    const width = (this.T - 1) * this.pitch + 230;
    const s = Math.min(1.8, this.W / width);
    return { cx: this.W / 2, cy: (this.Y.split + this.Y.word) / 2, s };
  }
  camFocus(t) {
    // The narrow comparison panel would cut through the cache label when
    // centering a late token. Keep the row aligned with the other method.
    if (this.W < 1200 && this.spec.group === 'softmax') return t ? this.camOverview() : this.camTokenRow();
    const cx = this.colX(t) + this.cell / 2;
    if (!this.multi) return { cx, cy: 725, s: t < 2 ? 1.8 : 1.45 };
    return { cx, cy: (this.Y.split + this.Y.word) / 2 + 10, s: t < 2 ? 1.75 : 1.45 };
  }
  camPoster() {
    const top = this.posterTop();
    const bottom = this.Y.word + 30;
    const w = (this.T - 1) * this.pitch + this.cell + 320;
    return { cx: this.W / 2, cy: (top + bottom) / 2, s: Math.min(1.2, 880 / (bottom - top), this.W / w) };
  }
  posterTop() {
    return this.Y.out - 140;
  }
  // the overview camera at zoom s, with the title at the top of the frame
  camPosterAt(s) {
    return { cx: this.W / 2, cy: this.posterTop() + this.H / (2 * s), s };
  }
  camOverview() {
    if (!this.multi) return { cx: this.W / 2, cy: 452, s: 1 };
    // One camera for every head variant, anchored at the output row, so cache sizes
    // compare at the same scale when switching. Sized so the tallest layout (MLA),
    // tokens included, fits whole: nothing sits half outside the frame.
    const s = 0.78;
    return { cx: this.W / 2, cy: this.Y.out - 30 + this.H / (2 * s), s };
  }
  camFor(t, b) {
    if (b === -1) return this.camIntro();
    if (b === this.BI.focus || b === this.BI.project) return this.camFocus(t);
    return this.camOverview();
  }

  // ---------- helpers ----------

  _splitPos(t, j) {
    const f = this.split[j];
    return { x: this.colX(t) + this.splitOff[j], y: this.Y.split + (this.splitH - f.h) / 2 };
  }

  // where q sits while it is compared with key i
  _qPark(i) {
    const y = this.multi ? this.Y.k + this.hkv / 2 - this.fq.h / 2 : this.Y.k;
    return { x: this.colX(i) + this.qdx, y };
  }

  // how a value looks once weighted: size and strength relative to the largest weight
  _vLook(w, i) {
    const r = w[i] / Math.max(...w);
    return { s: 0.4 + 0.6 * Math.sqrt(r), o: 0.25 + 0.75 * r };
  }

  _setValueLook(i, look) {
    this.V[i].scale(look.s);
    this.V[i].fade(look.o);
  }

  _label(i, text, kind, opacity = 1) {
    const t = this.wl[i];
    if (!t) return;
    if (!text) {
      t.style.display = 'none';
      return;
    }
    t.style.display = '';
    t.setAttribute('y', this.Y.lane);
    t.textContent = text;
    t.setAttribute('class', `wlabel ${kind}`);
    t.style.opacity = opacity;
  }

  _rowLabel(text, opacity = 1) {
    const l = this.labels.w;
    if (!text || opacity <= 0) {
      l.style.opacity = 0;
      return;
    }
    l.textContent = text;
    l.style.opacity = opacity;
  }

  // chips: gray for scores (darker = higher, within the head), orange for weights
  _scoreLook(s, h, i) {
    const sc = s.scores[h];
    const lo = Math.min(...sc);
    const hi = Math.max(...sc);
    const r = hi > lo ? (sc[i] - lo) / (hi - lo) : 1;
    return { c: SCORE_GRAY, o: 0.12 + 0.6 * r };
  }
  _weightLook(s, h, i) {
    return { c: ORANGE, o: 0.06 + 0.94 * Math.sqrt(s.w[h][i]) };
  }
  _mixLook(a, b, e) {
    return { c: mixRGB(a.c, b.c, e), o: lerp(a.o, b.o, e) };
  }
  _chip(h, i, look, opacity = 1) {
    const r = this.chips[h][i];
    if (!look || opacity <= 0) {
      r.style.display = 'none';
      return;
    }
    r.style.display = '';
    r.setAttribute('fill', rgb(look.c));
    r.style.opacity = look.o * opacity;
  }
  _chipsOff() {
    this.chips.forEach((row) => row.forEach((r) => (r.style.display = 'none')));
  }

  // query head h → key head g(h), from q's right edge to key i's left edge
  _setWires(i, opacity) {
    this.wires.forEach((p, h) => {
      if (opacity <= 0) {
        p.style.display = 'none';
        return;
      }
      const q = this.fq;
      const k = this.K[i];
      const a = { x: q.x + this.cell + 3, y: q.segMid(h) };
      const b = { x: k.x - 3, y: k.segMid(kvHead(this.spec, h)) };
      const mx = (a.x + b.x) / 2;
      p.style.display = '';
      p.setAttribute('d', `M${a.x} ${a.y} C${mx} ${a.y} ${mx} ${b.y} ${b.x} ${b.y}`);
      p.style.opacity = opacity;
    });
  }

  // cubic curve from value i (top) to output o (bottom)
  _curve(i, o) {
    const a = this.V[i].top();
    const b = { x: this.colX(o) + this.cell / 2, y: this.Y.out + this.ho + 8 };
    const dy = (a.y - b.y) * 0.55;
    return [a, { x: a.x, y: a.y - dy }, { x: b.x, y: b.y + dy }, b];
  }

  _setThread(i, o, w, drawn = 1, opacity = 1) {
    const p = this.threads[i];
    if (drawn <= 0 || opacity <= 0) {
      p.style.display = 'none';
      return;
    }
    const [a, c1, c2, b] = this._curve(i, o);
    p.style.display = '';
    p.setAttribute('d', `M${a.x} ${a.y} C${c1.x} ${c1.y} ${c2.x} ${c2.y} ${b.x} ${b.y}`);
    p.setAttribute('stroke-width', 1 + 9 * w);
    p.style.opacity = (0.25 + 0.75 * Math.min(1, w * 2.5)) * opacity;
    p.style.strokeDasharray = 1;
    p.style.strokeDashoffset = 1 - drawn;
  }

  _boxRect() {
    const Y = this.Y;
    if (this.mla) return { y0: Y.c - 18, y1: Y.c + this.hc + 18 };
    return { y0: Y.v - 26, y1: Y.k + this.hkv + 18 };
  }

  // The cache after nf tokens (fractional while an entry is being added): box, next
  // slot and name. memN feeds the memory chart in the box's hover card.
  _setGrowth(nf, opacity = 1) {
    const on = opacity > 0;
    this.memN = on ? nf : 0;
    for (const n of [this.boxG, this.boxLabel, ...this.nextSlot.map((v) => v.g)]) {
      n.style.display = on ? '' : 'none';
      n.style.opacity = opacity;
    }
    if (!on) return;
    const n = Math.max(nf, 1);
    const x = this.colX(0) - 22;
    const { y0, y1 } = this._boxRect();
    const slot = this.colX(n);
    const right = slot + this.cell + Math.min(36, this.pitch * 0.4);
    const solid = this.colX(n - 1) + this.cell + 12;
    for (const r of [this.box, this.fadeRect]) {
      r.setAttribute('x', x);
      r.setAttribute('y', y0);
      r.setAttribute('width', right - x);
      r.setAttribute('height', y1 - y0);
    }
    this.fadeGrad.setAttribute('x1', solid);
    this.fadeGrad.setAttribute('x2', right);
    this.nextSlot.forEach((v) => {
      v.pos(slot, v.y0);
      v.fade(0.55 * opacity);
    });
    // below the box: the value → output curves leave through the top edge
    const ly = y1 + 20;
    this.boxLabel.setAttribute('x', x + 12);
    this.boxLabel.setAttribute('y', ly);
  }

  // ---------- draw ----------

  draw(time) {
    const { seg, p } = locate(this.tl, time);
    return this.drawBeat(seg.id, seg.t, p);
  }

  // Draw beat `id` of token t at progress p. A beat this method does not have (when
  // two methods play side by side on one timeline) holds the end of its previous beat.
  drawBeat(id, t, p) {
    this.cur = { id, t };
    this.inspecting = null;
    if (id !== 'intro' && id !== 'outro' && !(id in this.BI)) {
      const prev = BEAT_ORDER.slice(0, BEAT_ORDER.indexOf(id)).filter((b) => b in this.BI).pop();
      this.renderState(t, this.BI[prev]);
      return { caption: '', captionOpacity: 0 };
    }
    if (id === 'intro') {
      this.renderState(0, -1);
      this.applyIntro(p);
    } else if (id === 'outro') {
      this.renderState(this.T - 1, this.LAST);
      this.applyOutro(p);
    } else {
      const b = this.BI[id];
      if (b === 0) this.renderState(t === 0 ? 0 : t - 1, t === 0 ? -1 : this.LAST);
      else this.renderState(t, b - 1);
      this[`apply_${id}`](t, p);
    }
    return { caption: this.caption(id, t), captionOpacity: span(p, 0, 0.12, ease.linear) };
  }

  caption(id, t) {
    return caption(this.spec, id, t, this.steps[t].word);
  }

  // Settled state after beat b of token t (b = -1: after the intro).
  renderState(t, b) {
    const s = this.steps[t];
    const BI = this.BI;
    const Y = this.Y;
    const intro = b === -1;
    this.poster.style.display = 'none';
    this.camera.set(this.camFor(t, b));
    this.title.style.opacity = intro ? 1 : 0;

    this.tokens.forEach((v, i) => {
      v.pos(this.colX(i), Y.tok);
      v.fade(intro ? 1 : i > t ? DIM : 1);
      v.flag('current', !intro && i === t);
    });

    const n = b >= BI.append ? t + 1 : t; // cached entries
    // keys and values on screen: the cache itself, or (MLA) the ones rebuilt for this read
    const nkv = this.mla ? (b >= BI.expand ? t + 1 : 0) : n;
    const weighted = !this.multi && b >= BI.softmax;
    this.K.forEach((v, i) => {
      v.show(i < nkv);
      v.pos(this.colX(i), Y.k);
      v.scale(1);
      v.fade(1);
      v.segOutline(null);
    });
    this.V.forEach((v, i) => {
      v.show(i < nkv);
      v.pos(this.colX(i), Y.v);
      v.segOutline(null);
      this._setValueLook(i, weighted && i <= t ? this._vLook(s.w[0], i) : { s: 1, o: 1 });
    });
    this.C.forEach((v, i) => {
      v.show(i < n);
      v.fade(1);
    });
    this.O.forEach((v, i) => {
      v.show(i < t || (i === t && b >= BI.mix));
      v.fade(1);
      v.reveal(1);
      v.segOutline(null);
      v.flag('current', i === t && b >= BI.mix);
    });
    this._setGrowth(n, n > 0 ? 1 : 0);

    this.split.forEach((f, j) => {
      f.set(s[this.splitKeys[j]]);
      f.tint(1);
      f.fade(1);
      f.scale(1);
      const sp = this._splitPos(t, j);
      f.pos(sp.x, sp.y);
      f.show(b === BI.project);
    });
    this.xcopies.forEach((x) => x.show(false));
    if (b >= BI.append && b < BI.score) this.fq.show(true);
    const parked = b === BI.score || b === BI.softmax;
    if (parked) {
      this.fq.show(true);
      const pk = this._qPark(t);
      this.fq.pos(pk.x, pk.y);
    }
    this._setWires(t, parked ? 1 : 0);

    if (this.multi) {
      for (let h = 0; h < this.spec.H; h++)
        this.chips[h].forEach((_, i) => {
          if (i > t || b < BI.score) this._chip(h, i, null);
          else this._chip(h, i, b === BI.score ? this._scoreLook(s, h, i) : this._weightLook(s, h, i));
        });
    } else {
      this.wl.forEach((_, i) => {
        if (i > t || b < BI.score) this._label(i, null);
        else if (b === BI.score) this._label(i, fmtScore(s.scores[0][i]), 'score');
        else this._label(i, fmtPct(s.w[0][i]), 'weight');
      });
    }
    this.threads.forEach((_, i) =>
      this._setThread(i, t, s.w[0][i] ?? 0, !this.multi && b >= BI.mix && i <= t ? 1 : 0)
    );
    this.flyers.forEach((f) => f.show(false));

    this.labels.k.style.opacity = nkv > 0 ? 1 : 0;
    this.labels.v.style.opacity = nkv > 0 ? 1 : 0;
    if (this.labels.c) this.labels.c.style.opacity = n > 0 ? 1 : 0;
    this.labels.out.style.opacity = t > 0 || b >= BI.mix ? 1 : 0;
    this._rowLabel(b === BI.score ? 'scores' : b >= BI.softmax ? 'weights' : null);

    for (const v of this._columns()) v.flag('hl', false);
    if (this.hoverCol != null) this._highlightColumn(this.hoverCol, true);
  }

  _columns() {
    return [...this.tokens, ...this.K, ...this.V, ...this.C, ...this.O];
  }

  // ---------- beats ----------

  applyIntro(p) {
    this.title.style.opacity = span(p, 0.0, 0.25);
    const T = this.T;
    this.tokens.forEach((v, i) => {
      const a = 0.25 + (i * 0.4) / T;
      const e = span(p, a, a + 0.22, ease.out);
      v.fade(e);
      v.pos(this.colX(i), this.Y.tok + 26 * (1 - e));
    });
    const c = this.camIntro();
    this.camera.set(lerpCam({ ...c, s: c.s * 1.08 }, c, span(p, 0, 0.8)));
  }

  // fade out what the previous read left on screen (e: 0 → 1)
  _closeRead(t, e) {
    const prev = this.steps[t];
    this._rowLabel('weights', 1 - e);
    for (let i = 0; i <= t; i++) {
      if (this.multi) {
        for (let h = 0; h < this.spec.H; h++) this._chip(h, i, this._weightLook(prev, h, i), 1 - e);
      } else {
        this._label(i, fmtPct(prev.w[0][i]), 'weight', 1 - e);
        this._setThread(i, t, prev.w[0][i], 1, 1 - e);
        const look = this._vLook(prev.w[0], i);
        this._setValueLook(i, { s: lerp(look.s, 1, e), o: lerp(look.o, 1, e) });
      }
      if (this.mla) {
        // rebuilt keys and values are not kept
        this.K[i].fade(1 - e);
        this.V[i].fade(1 - e);
      }
    }
    if (this.mla) {
      this.labels.k.style.opacity = 1 - e;
      this.labels.v.style.opacity = 1 - e;
    }
  }

  apply_focus(t, p) {
    if (t > 0) {
      this._closeRead(t - 1, span(p, 0, 0.3));
      this.O[t - 1].flag('current', false);
      this.tokens[t - 1].flag('current', false);
    } else {
      this.title.style.opacity = 1 - span(p, 0, 0.3);
    }
    const e = span(p, 0.1, 0.6);
    this.tokens.forEach((v, i) => {
      const from = t === 0 ? 1 : i >= t ? DIM : 1;
      const to = i > t ? DIM : 1;
      v.fade(lerp(from, to, e));
    });
    this.tokens[t].flag('current', p > 0.2);
    const from = t === 0 ? this.camIntro() : this.camOverview();
    this.camera.set(lerpCam(from, this.camFocus(t), span(p, 0.15, 0.85)));
  }

  apply_project(t, p) {
    const s = this.steps[t];
    const tok = this.tokens[t];
    this.split.forEach((f, j) => {
      const d = j * 0.05;
      const rise = span(p, 0.02 + d, 0.32 + d);
      const sp = this._splitPos(t, j);
      const change = span(p, 0.45 + d, 0.8 + d);
      const val = s[this.splitKeys[j]];
      if (this.morph) {
        // copies of x first; then each is transformed by its own matrix
        f.show(true);
        f.pos(lerp(tok.x, sp.x, rise), lerp(tok.y, sp.y, rise));
        f.set(lerpArr(s.x, val, change));
        f.tint(span(p, 0.42 + d, 0.58 + d, ease.linear));
      } else {
        // a copy of x rises, then turns into the projection (which may be shorter, and cut into heads)
        const x = this.xcopies[j];
        const xy = this.Y.split + (this.splitH - x.h) / 2;
        x.show(change < 1);
        x.set(s.x);
        x.pos(lerp(tok.x, sp.x, rise), lerp(tok.y, xy, rise));
        x.fade(1 - change);
        f.show(change > 0);
        f.pos(sp.x, sp.y);
        f.fade(change);
        f.tint(span(p, 0.5 + d, 0.75 + d, ease.linear));
      }
    });
  }

  apply_append(t, p) {
    const Y = this.Y;
    this.camera.set(lerpCam(this.camFocus(t), this.camOverview(), span(p, 0, 0.55)));
    const grow = lerp(t, t + 1, span(p, 0.12, 0.5));
    this._setGrowth(grow, t === 0 ? span(p, 0.1, 0.4) : 1);
    const moves = this.mla
      ? [[this.fc, 1, Y.c, span(p, 0.15, 0.7)]]
      : [
          [this.fk, 1, Y.k, span(p, 0.2, 0.7)],
          [this.fv, 2, Y.v, span(p, 0.12, 0.68)],
        ];
    for (const [f, j, y, e] of moves) {
      const sp = this._splitPos(t, j);
      f.show(true);
      f.pos(lerp(sp.x, this.colX(t), e), lerp(sp.y, y, e));
    }
    this.fq.show(true);
    if (t === 0) {
      const e = span(p, 0.6, 0.85);
      if (this.mla) this.labels.c.style.opacity = e;
      else {
        this.labels.k.style.opacity = e;
        this.labels.v.style.opacity = e;
      }
    }
  }

  // MLA: every cached latent unfolds into a key and a value for every head
  apply_expand(t, p) {
    const Y = this.Y;
    const n = t + 1;
    const stagger = Math.min(0.08, 0.4 / n);
    const fromY = Y.c + this.hc / 2 - this.hkv / 2;
    for (let i = 0; i < n; i++) {
      const a = 0.05 + i * stagger;
      const uk = span(p, a, a + 0.42);
      const uv = span(p, a + 0.06, a + 0.5);
      this.C[i].flag('hl', uk > 0 && uv < 1);
      for (const [v, u, y] of [
        [this.K[i], uk, Y.k],
        [this.V[i], uv, Y.v],
      ]) {
        v.show(u > 0);
        v.pos(this.colX(i), lerp(fromY, y, u));
        v.scale(lerp(0.3, 1, u));
        v.fade(u);
      }
    }
    const e = span(p, 0.3, 0.6);
    this.labels.k.style.opacity = e;
    this.labels.v.style.opacity = e;
  }

  apply_score(t, p) {
    const s = this.steps[t];
    const n = t + 1;
    const pre = 0.2;
    const per = (1 - pre - 0.06) / n;
    const q = this.fq;
    const sp = this._splitPos(t, 0);
    q.show(true);
    // the row label arrives with the first score
    this._rowLabel('scores', span(p, pre + 0.38 * per, pre + 0.62 * per));
    if (p < pre) {
      const e = span(p, 0, pre);
      const pk = this._qPark(0);
      q.pos(lerp(sp.x, pk.x, e), lerp(sp.y, pk.y, e));
      return;
    }
    const i = Math.min(n - 1, Math.floor((p - pre) / per));
    const local = clamp((p - pre - i * per) / per, 0, 1);
    const pk = this._qPark(i);
    q.pos(i > 0 ? lerp(this._qPark(i - 1).x, pk.x, span(local, 0, 0.4)) : pk.x, pk.y);
    this.K[i].flag('hl', local > 0.3 && local < 0.97);
    if (this.multi) {
      const leave = i === n - 1 ? 1 : 1 - span(local, 0.9, 1);
      this._setWires(i, Math.min(span(local, 0.3, 0.42), leave));
    }
    for (let j = 0; j <= i; j++) {
      const e = j < i ? 1 : span(local, 0.38, 0.62);
      if (this.multi) {
        for (let h = 0; h < this.spec.H; h++) this._chip(h, j, e > 0 ? this._scoreLook(s, h, j) : null, e);
      } else {
        this._label(j, e > 0 ? fmtScore(s.scores[0][j]) : null, 'score', e);
        if (j === i) this.wl[j].setAttribute('y', this.Y.lane + 8 * (1 - e));
      }
    }
  }

  apply_softmax(t, p) {
    const s = this.steps[t];
    const out = span(p, 0.06, 0.24);
    const inn = span(p, 0.26, 0.44);
    if (inn > 0) this._rowLabel('weights', inn);
    else this._rowLabel('scores', 1 - out);
    if (this.multi) {
      const e = span(p, 0.2, 0.7);
      for (let h = 0; h < this.spec.H; h++)
        for (let i = 0; i <= t; i++) this._chip(h, i, this._mixLook(this._scoreLook(s, h, i), this._weightLook(s, h, i), e));
      return;
    }
    const e = span(p, 0.3, 0.8);
    s.w[0].forEach((w, i) => {
      // the score turns into a weight...
      if (inn > 0) this._label(i, fmtPct(w), 'weight', inn);
      else this._label(i, fmtScore(s.scores[0][i]), 'score', 1 - out);
      // ...and the value is scaled by it
      const look = this._vLook(s.w[0], i);
      this._setValueLook(i, { s: lerp(1, look.s, e), o: lerp(1, look.o, e) });
    });
  }

  apply_mix(t, p) {
    if (this.multi) return this._mixHeads(t, p);
    const s = this.steps[t];
    const w = s.w[0];
    const n = t + 1;
    const qa = span(p, 0, 0.1);
    this.fq.fade(1 - qa);
    this.fq.show(qa < 1);
    const stagger = Math.min(0.04, 0.16 / n);
    const vanish = 1 - span(p, 0.86, 0.95);
    for (let i = 0; i <= t; i++) {
      // the curve draws on, then a copy of the weighted value travels along it
      const d = span(p, 0.1 + i * stagger, 0.38 + i * stagger);
      this._setThread(i, t, w[i], d);
      const f = this.flyers[i];
      const a = 0.36 + i * stagger;
      const u = span(p, a, a + 0.42);
      const look = this._vLook(w, i);
      f.show(u > 0 && vanish > 0);
      if (u > 0) {
        const [b0, b1, b2, b3] = this._curve(i, t);
        const pt = bezier(b0, b1, b2, b3, u);
        const sc = look.s * lerp(1, 0.6, u);
        f.set(this.steps[i].v);
        f.scale(sc);
        // pt is the top-center of the copy; place it so the vector hangs below the point
        f.pos(pt.x - this.cell / 2, pt.y - (f.h / 2) * (1 - sc) + 6 * sc);
        f.fade(look.o * vanish);
      }
    }
    const o = this.O[t];
    const oa = span(p, 0.78, 0.92);
    o.show(oa > 0);
    o.fade(oa);
    o.flag('current', oa > 0);
    if (t === 0) this.labels.out.style.opacity = span(p, 0.85, 1);
  }

  // Heads take turns: each one picks out the value slices it reads, scales them by its
  // own weights, draws its curves, and fills its own slice of the output.
  _mixHeads(t, p) {
    const s = this.steps[t];
    const H = this.spec.H;
    const n = t + 1;
    const qa = span(p, 0, 0.08);
    this.fq.fade(1 - qa);
    this.fq.show(qa < 1);
    this._setWires(t, 1 - qa);

    const o = this.O[t];
    o.show(true);
    o.fade(span(p, 0.02, 0.1));
    o.flag('current', true);
    if (t === 0) this.labels.out.style.opacity = span(p, 0.02, 0.12);

    const { start, width: hw } = headPhase(H, 0);
    const fills = [];
    let active = -1;
    let amt = 0;
    let local = 0;
    for (let h = 0; h < H; h++) {
      const lh = clamp((p - start - h * hw) / hw, 0, 1);
      fills.push(span(lh, 0.5, 0.75));
      if (p >= start + h * hw) {
        active = h;
        local = lh;
      }
    }
    o.reveal(fills);
    if (active < 0) return;

    const h = active;
    const g = kvHead(this.spec, h);
    const w = s.w[h];
    const leave = 1 - span(local, 0.84, 1);
    amt = Math.min(span(local, 0, 0.18), leave);
    const stagger = Math.min(0.04, 0.16 / n);
    for (let i = 0; i <= t; i++) {
      const look = this._vLook(w, i);
      this._setValueLook(i, { s: lerp(1, look.s, amt), o: lerp(1, look.o, amt) });
      this.V[i].segOutline(amt > 0.05 ? g : null);
      this._setThread(i, t, w[i], span(local, 0.12 + i * stagger, 0.45 + i * stagger), leave);
    }
    o.segOutline(amt > 0.05 ? h : null);
    // the weights being used stand out; the other heads' rows step back
    for (let r = 0; r < H; r++)
      for (let i = 0; i <= t; i++) this._chip(r, i, this._weightLook(s, r, i), r === h ? 1 : lerp(1, 0.3, amt));
    return h; // the slice currently being filled, for per-head readouts
  }

  applyOutro(p) {
    const T = this.T;
    this._closeRead(T - 1, span(p, 0, 0.3));
    this.O[T - 1].flag('current', p < 0.05);
    this.tokens[T - 1].flag('current', p < 0.05);
    const c = this.camOverview();
    this.camera.set(lerpCam(c, { ...c, s: c.s * 0.95 }, span(p, 0.2, 1)));
  }

  // ---------- hover ----------

  _hover(info, evt, moveOnly = false) {
    if (!moveOnly) {
      this.hoverCol = info.i ?? null;
      this._highlightColumn(info.i, true);
      if (info.kind === 'o' && this.canInspect(info.kind)) this._inspect(info.i);
    }
    this.onHover({ ...this.describe(info), clientX: evt.clientX, clientY: evt.clientY });
  }

  _unhover(info) {
    this._highlightColumn(info.i, false);
    this.hoverCol = null;
    const wasInspecting = this.inspecting != null;
    this.inspecting = null;
    if (wasInspecting || this.canInspect()) this.redraw();
    this.onHover(null);
  }

  _highlightColumn(i, on) {
    if (i == null || this.inspecting != null) return;
    for (const v of [this.tokens[i], this.K[i], this.V[i], this.C[i], this.O[i]]) v?.flag('hl', on);
  }

  // Hovering an output (while paused) redraws the read that produced it.
  _inspect(i) {
    const s = this.steps[i];
    this.inspecting = i;
    this._rowLabel('weights');
    const cached = this.mla ? this.C : this.K;
    this.steps.forEach((_, j) => {
      const visible = j <= i && cached[j].g.style.display !== 'none';
      if (this.multi) {
        for (let h = 0; h < this.spec.H; h++) this._chip(h, j, visible ? this._weightLook(s, h, j) : null);
        this._setThread(j, i, 0, 0);
        return;
      }
      this._label(j, visible ? fmtPct(s.w[0][j]) : null, 'weight');
      this._setThread(j, i, s.w[0][j] ?? 0, visible ? 1 : 0);
      if (visible) this._setValueLook(j, this._vLook(s.w[0], j));
      else this._setValueLook(j, { s: 1, o: 0.15 });
    });
    this.flyers.forEach((f) => f.show(false));
  }

  // Hover card text. `html` may contain <sub>/<sup>; words are escaped.
  describe({ kind, i, h }) {
    const t = this.cur?.t ?? 0;
    const { H, G, dh, latent } = this.spec;
    const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
    const word = (j) => `“${esc(this.steps[j].word)}”`;
    const pct = (w) => `${(w * 100).toFixed(w < 0.1 ? 1 : 0)}%`;
    const proj = (r, j) =>
      `${r} = W<sub>${r}</sub> x, where x is the token vector of ${word(j)} and W<sub>${r}</sub> is a learned matrix.`;
    const kvHeads =
      !this.multi
        ? ''
        : G === H
          ? ` It is cut into ${H} heads of ${dh} numbers, one per query head.`
          : G === 1
            ? ` It is a single head of ${dh} numbers, shared by all ${H} query heads.`
            : ` It is cut into ${G} heads of ${dh} numbers, each shared by ${H / G} query heads.`;
    const rebuilt = (r, j) =>
      `${r} = W<sub>u${r}</sub> c, rebuilt for this read from the cached latent c of ${word(j)}, then thrown away.`;

    switch (kind) {
      case 'x':
        return { title: `Token vector of ${word(i)}`, html: 'The input to this layer: the embedding of the word.' };
      case 'box': {
        const per = cachePerToken(this.spec);
        const n = Math.round(this.memN ?? 0);
        const what = {
          single: 'its key and value, 6 numbers each',
          mha: 'its key and value for each of the 4 heads',
          gqa: 'its key and value for 2 heads, each shared by 2 query heads',
          mqa: 'one key and one value, shared by all 4 query heads',
          mla: `only its ${latent}-number latent; keys and values are rebuilt from it on each read`,
        }[this.spec.id];
        return {
          title: `${this.mla ? 'Latent cache' : 'KV cache'}: grows ${per} numbers per token`,
          html: `Each token adds ${what}. Nothing is removed, so memory grows with the length of the text. So far: ${n} token${n === 1 ? '' : 's'}, ${n * per} numbers.`,
          chart: true,
        };
      }
      case 'k':
      case 'fk': {
        const j = kind === 'k' ? i : t;
        return {
          title: `Key vector of ${word(j)}`,
          html: `${proj('k', j)}${kvHeads} It stays in the cache so that later queries can be compared with it.`,
        };
      }
      case 'v':
      case 'fv': {
        const j = kind === 'v' ? i : t;
        return {
          title: `Value vector of ${word(j)}`,
          html: `${proj('v', j)}${kvHeads} It stays in the cache and is what gets passed on when a query matches this entry's key.`,
        };
      }
      case 'c':
      case 'fc': {
        const j = kind === 'c' ? i : t;
        return {
          title: `Latent vector of ${word(j)}`,
          html: `c = W<sub>c</sub> x, a compressed summary of the token. Only this is cached; every head's key and value are rebuilt from it when reading. DeepSeek-V3 caches 512 numbers here (plus a 64-number position key) instead of 32,768 for full keys and values.`,
        };
      }
      case 'rk':
        return {
          title: `Rebuilt key of ${word(i)}`,
          html: `${rebuilt('k', i)} In practice W<sub>uk</sub> is folded into the query, so this key is never built explicitly.`,
        };
      case 'rv':
        return {
          title: `Rebuilt value of ${word(i)}`,
          html: `${rebuilt('v', i)} In practice W<sub>uv</sub> is folded into the output projection.`,
        };
      case 'q':
        return {
          title: `Query vector of ${word(t)}`,
          html: this.multi
            ? `${proj('q', t)} It is cut into ${H} heads; each head compares its slice with the keys on its own. Then it is discarded.`
            : `${proj('q', t)} It is compared with every key in the cache, then discarded.`,
        };
      case 'o': {
        const s = this.steps[i];
        if (this.multi) {
          return {
            title: `Output for ${word(i)}`,
            html: `Each of the ${H} heads fills its own slice: a weighted sum of the value slices it reads, with its own weights. The slices are joined, then mixed by an output matrix (not shown).`,
          };
        }
        const parts = s.w[0]
          .map((w, j) => [w, j])
          .sort((a, b) => b[0] - a[0])
          .slice(0, 3)
          .map(([w, j]) => `${pct(w)} of the value of ${word(j)}`);
        const rest = s.w[0].length > 3 ? ', and less of the others' : '';
        return {
          title: `Output for ${word(i)}`,
          html: `A weighted sum of value vectors: ${parts.join(', ')}${rest}. The weights come from comparing its query with each key.`,
        };
      }
      case 'w': {
        const q = this.inspecting ?? t;
        const s = this.steps[q];
        const score = fmtScore(s.scores[0][i]);
        if (this.inspecting == null && this.cur?.id === 'score') {
          return {
            title: `Score for ${word(i)}: ${score}`,
            html: `q<sup>T</sup>k / √d: how well the query of ${word(q)} matches the key of ${word(i)}. Higher means a better match.`,
          };
        }
        return {
          title: `Weight on ${word(i)}: ${pct(s.w[0][i])}`,
          html: `The share of the value of ${word(i)} that goes into the output for ${word(q)}. It is the softmax of the score q<sup>T</sup>k / √d = ${score}, so all weights add up to 100%.`,
        };
      }
      case 'hw': {
        const q = this.inspecting ?? t;
        const s = this.steps[q];
        const g = kvHead(this.spec, h);
        const sharers = Array.from({ length: H }, (_, r) => r).filter((r) => kvHead(this.spec, r) === g);
        const share =
          latent || sharers.length === 1
            ? ''
            : ` Key head ${g + 1} is shared by query heads ${sharers.map((r) => r + 1).join(' and ').replace(/ and (?=.* and )/g, ', ')}.`;
        const slot = latent ? `its rebuilt key slice of ${word(i)}` : `key head ${g + 1} of ${word(i)}`;
        if (this.inspecting == null && this.cur?.id === 'score') {
          return {
            title: `Head ${h + 1} score for ${word(i)}: ${fmtScore(s.scores[h][i])}`,
            html: `Head ${h + 1} of the query of ${word(q)} compared with ${slot}. Darker means a better match within this head.${share}`,
          };
        }
        return {
          title: `Head ${h + 1} weight on ${word(i)}: ${pct(s.w[h][i])}`,
          html: `The share of head ${h + 1}'s output for ${word(q)} that comes from the value of ${word(i)}. It is the softmax over this head's scores, so each head's row adds up to 100%.${share}`,
        };
      }
    }
    return { title: '' };
  }
}

function bezier(a, b, c, d, u) {
  const v = 1 - u;
  const k0 = v * v * v;
  const k1 = 3 * v * v * u;
  const k2 = 3 * v * u * u;
  const k3 = u * u * u;
  return { x: k0 * a.x + k1 * b.x + k2 * c.x + k3 * d.x, y: k0 * a.y + k1 * b.y + k2 * c.y + k3 * d.y };
}
