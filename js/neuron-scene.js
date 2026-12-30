// Neuron-level recurrence: the Continuous Thought Machine (CTM) and the Continuous Memory
// Machine (CMM). The rows are the shared ones (outputs on top, memory in the middle, the
// input near the bottom, tokens last); only the memory differs:
//
//   output   y¹ y² …                          CTM: one per internal tick;  CMM: one per token
//                      ┌ neuron state (fixed size) ─────────────────────────────┐
//   CMM only:          │ attention between memory tokens (orange)               │
//                      │ [sink | long-term B | window A]  ▸ models ▸ z ▸ sync S │ ▸ S ▸ y
//                      └──────────────▲────────────────────────────────────────┘
//                                  synapse([o; z]) → a, the newest pre-activation
//   CTM: keys and values of the whole input, read every tick by q = W_in S_action
//   CMM: o, this token's embedding
//   tokens   x_0 x_1 …
//
// The window A has one row per neuron and one column per recent tick (newest on the right).
// Each neuron's own small model reads its row and gives z. Synchronization S is the
// decayed running product z_i z_j of chosen neuron pairs, shown in a neuron × neuron grid.

import { Scene } from './scene.js';
import { el, Vec, Grid, vecHeight, setCellSize, lerpCam, WEIGHT } from './svg.js';
import { span, buildTimeline, ease } from './timeline.js';
import { clamp, lerp, lerpArr, lerpMat } from './math.js';
import { stateSize } from './model.js';
import { CTM_SIZE, CMM_SIZE, PCTM_SIZE } from './neuron-model.js';

const DIM = 0.22;
const PITCH = 19; // cell + gap
const MS = { intro: 4800, focus: 2400, project: 3400, plastic: 6500, sync: 6000, attend: 7000, synapse: 7000, memory: 8000, neurons: 6500, mix: 6000, outro: 5000 };
const pace = (t) => (t < 2 ? 1 : 0.6);
const pct = (x) => `${Math.round(x * 100)}%`;
const f2 = (x) => x.toFixed(2).replace('-', '−');
const T_ = (M) => M[0].map((_, j) => M.map((row) => row[j])); // transpose

const FIRST = {
  ctm: {
    intro: 'A thought machine reads a fixed input over internal ticks, not one token at a time',
    sync: 'Pairs of neurons that fire together: their running synchronization becomes the query',
    attend: 'The query attends to the whole input; the keys and values are the same every tick',
    synapse: 'The synapse mixes what was read with z; the new pre-activation enters, the oldest leaves',
    neurons: 'Each neuron has its own small model, reading only its own recent history',
    mix: 'The output pairs’ synchronization is read out as this tick’s prediction',
    outro: 'The input never changed; the neurons’ timing did. Memory stays fixed in size',
  },
  cmm: {
    intro: 'A thought machine with memory: one element per tick, a short window, a few long-term tokens',
    focus: 'Each tick takes one element of the sequence',
    project: 'The element is embedded into an input vector',
    synapse: 'The synapse turns the input and z into a new pre-activation for the window',
    memory: 'Long-term memory and the window attend to each other; long-term memory is rewritten',
    neurons: 'Each neuron reads its row of the transformed window, which is then discarded',
    mix: 'Neuron pairs synchronize; their synchronization is read out as this tick’s output',
    outro: 'Memory never grows: a 3-tick window and 3 long-term tokens, rewritten every tick',
  },
  pctm: {
    intro: 'A thought machine whose synapse weights change with its neurons’ synchronization',
    focus: 'Each tick takes one element of the sequence',
    project: 'The element goes in as it is',
    plastic: 'Last tick’s synchronization grid is added to the synapse’s fixed weights',
    synapse: 'With those weights, the synapse makes a new pre-activation for the window',
    neurons: 'Each neuron reads its own recent history',
    mix: 'Every pair synchronizes; row 1 is read out, and the grid becomes next tick’s weights',
    outro: 'The synchronization is both the memory and a fast-changing part of the weights',
  },
};
const LATER = {
  ctm: { sync: 'Synchronization makes the next query', attend: 'Attend to the same input again', synapse: 'New pre-activations enter the window', neurons: 'Each neuron updates from its own history', mix: 'Read out this tick’s prediction' },
  pctm: { project: 'The element goes in', plastic: 'Synchronization joins the weights', synapse: 'A new pre-activation', neurons: 'Neurons update', mix: 'Synchronize and read out' },
  cmm: { project: 'Embed the element', synapse: 'Push a new pre-activation into the window', memory: 'Rewrite long-term memory', neurons: 'Neurons read the transformed window', mix: 'Synchronize and read out' },
};

export class NeuronScene extends Scene {
  load(steps, spec) {
    this.steps = steps;
    this.spec = spec;
    const kind = (this.kind = spec.kind);
    const ctm = (this.ctm = kind === 'ctm');
    const plastic = (this.plastic = kind === 'pctm');
    const cmm = (this.cmm = kind === 'cmm');
    this.multi = false;
    this.mla = false;
    this.beats = ctm ? ['sync', 'attend', 'synapse', 'neurons', 'mix'] : plastic ? ['focus', 'project', 'plastic', 'synapse', 'neurons', 'mix'] : ['focus', 'project', 'synapse', 'memory', 'neurons', 'mix'];
    this.BI = Object.fromEntries(this.beats.map((b, i) => [b, i]));
    this.LAST = this.beats.length - 1;
    this.K = [];
    this.V = [];
    this.C = [];
    setCellSize(16);
    this.cell = 16;
    const D = (this.D = ctm ? CTM_SIZE.D : plastic ? PCTM_SIZE.D : CMM_SIZE.D);
    this.M = ctm ? CTM_SIZE.M : plastic ? PCTM_SIZE.M : CMM_SIZE.MS;
    this.hx = vecHeight(D);
    this.ho = this.hx;
    this.splitH = this.hx;
    const Y = (this.Y = { out: 20, split: 600, tok: 740, word: 878 });
    this.words = ctm ? steps[0].words : steps.map((s) => s.word);
    const N = this.words.length;
    this.N = N;

    this.world.replaceChildren();
    this.world.setAttribute('class', '');
    const wide = this.W >= 1000;
    // tokens: the input row. (For CTM the steps are ticks, so the columns come from the words.)
    this.pitch = clamp((this.W - 220 - (wide ? 0 : 50)) / Math.max(N, 1), wide ? 84 : 60, 130);
    this.x0 = this.W / 2 - ((N - 1) * this.pitch) / 2 - this.cell / 2;
    const cx = (this.cx = wide ? this.W / 2 - 110 : this.W / 2 + 20);
    const MY = (this.MY = ctm ? 300 : 330);

    // ---- geometry of the memory ----
    const P = (this.P = {});
    if (ctm) {
      P.A = { x: cx - 220, y: MY };
    } else if (plastic) {
      P.A = { x: cx - 200, y: MY };
    } else {
      P.sink = { x: cx - 330, y: MY };
      P.B = { x: cx - 278, y: MY };
      P.A = { x: cx - 194, y: MY };
    }
    P.slot = { x: P.A.x + this.M * PITCH + 3, y: MY }; // where the next pre-activation waits
    P.nlm = P.slot.x + 16 + 34; // the neurons' models
    P.z = { x: P.nlm + 28, y: MY };
    P.sync = { x: P.z.x + 24, y: MY };
    P.zTop = { x: P.sync.x, y: MY - 30 };
    P.S = { x: P.sync.x + D * PITCH + 38, y: ctm ? MY - 20 : MY };
    P.y = { x: P.S.x + 44, y: P.S.y };
    P.synapse = { x: P.slot.x + 8 - 50, y: MY + this.hx + 84, w: 100, h: 36 };
    P.Sact = { x: P.sync.x, y: MY + this.hx + 30 };
    P.qBelow = { x: P.sync.x, y: P.Sact.y + 34 };
    P.qPark = { x: this.colX(0) - 64, y: Y.split };
    P.oPark = ctm ? { x: P.A.x - 90, y: MY + 10 } : null;
    const colXs = !cmm ? [] : [P.sink.x, ...[0, 1, 2].map((j) => P.B.x + j * PITCH), ...[0, 1, 2].map((j) => P.A.x + j * PITCH)];
    this.memCols = colXs;
    const boxTop = cmm ? MY - 136 : MY - 58;
    this.boxR = { x0: (cmm ? P.sink.x : P.A.x) - 18, y0: boxTop, x1: P.sync.x + D * PITCH + 18, y1: MY + this.hx + (ctm ? 56 : 30) };

    const L = (cls) => el('g', { class: cls }, this.world);
    const titleLayer = L('title');
    const posterLayer = L('poster');
    const threadLayer = L('threads');
    const boxLayer = L('box-layer');
    const memLayer = L('mem-layer');
    const inLayer = L('inputs');
    const outLayer = L('outputs');
    const tokLayer = L('tokens');
    const floatLayer = L('floaters');
    this.memLayer = memLayer;
    this.boxG = boxLayer;
    this.inLayer = inLayer;

    const hover = (node, info) => {
      node.addEventListener('mouseenter', (e) => this._hover(info, e));
      node.addEventListener('mousemove', (e) => this._hover(info, e, true));
      node.addEventListener('mouseleave', () => this._unhover(info));
    };
    this._hoverFn = hover;
    const text = (parent, x, y, str, cls = 'row-label', anchor = 'start') => {
      const n = el('text', { x, y, 'text-anchor': anchor, class: cls }, parent);
      n.textContent = str;
      return n;
    };

    // title
    this.title = titleLayer;
    text(titleLayer, this.W / 2, Y.tok - 120, spec.name, 'title-main', 'middle');
    text(titleLayer, this.W / 2, Y.tok - 84, spec.sub, 'title-sub', 'middle');

    // box with its name and size
    const { x0, y0, x1, y1 } = this.boxR;
    const boxRect = el('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: 14, class: 'cache-box' }, boxLayer);
    this.boxLabel = text(boxLayer, x0 + 12, y0 - 12, ctm ? 'neuron state' : 'memory', 'row-label box-name');
    const rate = el('tspan', { class: 'box-rate', dx: 12 }, this.boxLabel);
    rate.textContent = '(fixed size)';
    hover(boxRect, { kind: 'box' });
    hover(this.boxLabel, { kind: 'box' });

    // color ranges from the data
    const top = (f) => Math.max(1e-6, ...steps.flatMap((s) => f(s).flat(Infinity).map(Math.abs)));
    const R = (this.R = {
      A: 0.8 * top((s) => [s.A, s.A0, ...(cmm ? [s.At] : [])]),
      B: cmm ? 0.8 * top((s) => [s.B, s.B0]) : 1,
      z: top((s) => [s.z, s.zPrev]),
      S: top((s) => (ctm ? [s.Sout, s.Sact, s.SoutPrev] : plastic ? [s.S, s.SPrev] : [s.S])),
      y: top((s) => [s.y]),
      o: top((s) => [s.o]),
      q: ctm ? top((s) => [s.q]) : 1,
      k: ctm ? top((s) => s.K) : 1,
      v: ctm ? top((s) => s.V) : 1,
      x: 1,
    });

    // ---- memory: window (and CMM's sink and long-term memory) ----
    const grid = (rows, cols, pos, range, info) => {
      const g = new Grid(memLayer, rows, cols);
      g.pos(pos.x, pos.y);
      g.range = range;
      if (info) hover(g.g, info);
      return g;
    };
    this.win = grid(D, this.M, P.A, R.A, { kind: 'window' });
    if (cmm) {
      this.sinkG = grid(D, 1, P.sink, R.B, { kind: 'sink' });
      this.ltm = grid(D, CMM_SIZE.ML, P.B, R.B, { kind: 'ltm' });
      // attention between the 7 memory tokens: rows are queries, columns keys
      const ay = MY - 102;
      this.attnG = el('g', { class: 'mem-attn' }, memLayer);
      this.attnCells = colXs.map((_, i) => colXs.map((x, j) => el('rect', { x: x + 2, y: ay + i * 12, width: 12, height: 10, rx: 2, fill: WEIGHT }, this.attnG)));
      hover(this.attnG, { kind: 'attn' });
      this.attnLabel = text(memLayer, P.sink.x, ay - 9, 'attention between memory tokens', 'mem-note');
      text(memLayer, P.sink.x + 8, MY + this.hx + 16, 'sink', 'mem-note', 'middle');
      text(memLayer, P.B.x + 27, MY + this.hx + 16, 'long-term', 'mem-note', 'middle');
    }
    this.winLabel = text(memLayer, P.A.x + (this.M * PITCH) / 2 - 2, MY + this.hx + 16, ctm ? 'pre-activation' : 'window', 'mem-note', 'middle');
    if (ctm) el('tspan', { x: P.A.x + (this.M * PITCH) / 2 - 2, dy: 17 }, this.winLabel).textContent = 'history';
    this.tildeLabel = text(memLayer, P.A.x + (this.M * PITCH) / 2 - 2, MY - 10, 'Ã: used once', 'mem-note', 'middle');

    // the next pre-activation, waiting beside the window
    this.aVec = new Vec(memLayer, { d: D, role: 'o' });
    this.aVec.range = R.A;
    hover(this.aVec.g, { kind: 'a' });

    // neuron-level models: one small model per row
    this.nlmG = el('g', { class: 'nlm' }, memLayer);
    this.nlm = Array.from({ length: D }, (_, i) => {
      const y = MY + i * PITCH + 8;
      const line = el('path', { d: `M${P.slot.x + 18} ${y} H${P.z.x - 4}`, class: 'nlm-line' }, this.nlmG);
      const dot = el('rect', { x: P.nlm - 8, y: y - 6, width: 16, height: 12, rx: 6, class: 'nlm-unit' }, this.nlmG);
      return { line, dot };
    });
    hover(this.nlmG, { kind: 'nlm' });

    this.zVec = new Vec(memLayer, { d: D, role: 'o' });
    this.zVec.range = R.z;
    this.zVec.pos(P.z.x, P.z.y);
    hover(this.zVec.g, { kind: 'z' });
    this.zTop = new Vec(memLayer, { d: D, role: 'o' });
    this.zTop.range = R.z;
    this.zTop.turn(-90);
    this.zTop.pos(P.zTop.x, P.zTop.y);
    this.zTop.g.style.pointerEvents = 'none';
    text(memLayer, P.z.x + 8, MY - 12, 'z', 'memory-part-label', 'middle');

    // synchronization: only the chosen pairs are cells
    this.syncG = grid(D, D, P.sync, R.S, { kind: 'sync' });
    if (!plastic) {
      this.pairCells = ctm ? [...steps[0].outPairs.map((p) => ['out', p]), ...steps[0].actPairs.map((p) => ['act', p])] : steps[0].pairs.map((p) => ['out', p]);
      const isPair = new Set(this.pairCells.map(([, [i, j]]) => `${Math.min(i, j)},${Math.max(i, j)}`));
      this.syncG.cells.forEach((row, i) => row.forEach((c, j) => { if (!isPair.has(`${i},${j}`)) c.style.display = 'none'; }));
    }
    text(memLayer, P.sync.x + (D * PITCH) / 2, MY - 40, 'synchronization', 'mem-note', 'middle');

    // read-outs of the synchronization
    const vec = (layer, role, range, info) => {
      const v = new Vec(layer, { d: D, role });
      v.range = range;
      if (info) hover(v.g, info);
      return v;
    };
    this.Sv = vec(memLayer, 'o', R.S, { kind: ctm ? 'Sout' : 'S' });
    this.Sv.pos(P.S.x, P.S.y);
    this.Slabel = text(memLayer, P.S.x + 8, P.S.y - 12, ctm ? 'S out' : plastic ? 'row 1' : 'S', 'mem-note', 'middle');
    this.yv = vec(floatLayer, 'o', R.y, { kind: 'y' });
    this.ylabel = text(memLayer, P.y.x + 8, P.y.y - 12, 'y', 'mem-note', 'middle');
    if (ctm) {
      this.Sa = vec(memLayer, 'o', R.S, { kind: 'Sact' });
      this.Sa.turn(-90);
      this.Sa.pos(P.Sact.x, P.Sact.y);
      this.SaLabel = text(memLayer, P.Sact.x - 10, P.Sact.y + 13, 'S action', 'mem-note', 'end');
      this.syncLabelY = P.Sact.y;
    }

    // synapse
    const sp = P.synapse;
    this.synG = el('g', { class: 'synapse' }, boxLayer);
    this.synRect = el('rect', { x: sp.x, y: sp.y, width: sp.w, height: sp.h, rx: 10, class: 'synapse-box' }, this.synG);
    text(this.synG, sp.x + sp.w / 2, sp.y + sp.h / 2 + 5, 'synapse', 'synapse-label', 'middle');
    hover(this.synG, { kind: 'synapse' });
    if (plastic) {
      // the synchronization grid, on its way into the synapse as plastic weights
      this.plasticG = new Grid(floatLayer, D, D);
      this.plasticG.range = R.S;
      this.plasticG.g.style.pointerEvents = 'none';
      this.synNote = text(boxLayer, sp.x - 12, sp.y + sp.h / 2 + 5, '', 'mem-note', 'end');
      // row 1 of the grid is what is read out
      this.row1 = el('rect', { x: P.sync.x - 4, y: MY - 4, width: D * PITCH + 5, height: PITCH + 5, rx: 6, class: 'grid-frame' }, memLayer);
    }
    this.synIn = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, boxLayer);
    this.synOut = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, boxLayer);
    this.zIn = el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, boxLayer);

    // ---- input ----
    this.tokens = this.words.map((w, i) => {
      const v = new Vec(tokLayer, { d: D, role: 'x' });
      v.set(ctm ? steps[0].xs[i] : steps[i].x);
      const label = el('text', { x: this.cell / 2, y: Y.word - Y.tok, 'text-anchor': 'middle', class: 'word' }, v.g);
      label.textContent = w;
      if (!ctm) {
        v.g.style.cursor = 'pointer';
        v.g.addEventListener('click', () => this.onPick(i));
      }
      hover(v.g, { kind: 'x', i });
      v.pos(this.colX(i), Y.tok);
      return v;
    });
    if (ctm) {
      // the whole input's keys and values, computed once and read on every tick
      this.K = this.words.map((_, i) => {
        const k = vec(inLayer, 'k', R.k, { kind: 'k', i });
        k.set(steps[0].K[i]);
        k.pos(this.colX(i) - 11, Y.split);
        k.flag('cached', true);
        return k;
      });
      this.V = this.words.map((_, i) => {
        const v = vec(inLayer, 'v', R.v, { kind: 'v', i });
        v.set(steps[0].V[i]);
        v.pos(this.colX(i) + 11, Y.split);
        v.flag('cached', true);
        return v;
      });
      text(inLayer, this.colX(0) - 40, Y.split + this.hx + 26, 'input keys and values (the same every tick)', 'mem-note');
      this.chips = this.words.map((_, i) => {
        const g = el('g', {}, inLayer);
        const r = el('rect', { x: this.colX(i) - 13, y: Y.split - 30, width: 42, height: 20, rx: 6, fill: WEIGHT }, g);
        const n = el('text', { x: this.colX(i) + 8, y: Y.split - 15, 'text-anchor': 'middle', class: 'chip-text' }, g);
        hover(g, { kind: 'w', i });
        return { g, r, n };
      });
      this.threads = this.words.map(() => el('path', { class: 'thread', fill: 'none', stroke: WEIGHT }, threadLayer));
      this.threadLayer = threadLayer;
      this.qv = new Vec(floatLayer, { d: D, role: 'q', keepLabel: true });
      this.qv.range = R.q;
      hover(this.qv.g, { kind: 'q' });
    }
    this.ov = vec(floatLayer, 'o', R.o, { kind: 'oin' });
    this.oLabel = text(floatLayer, 0, 0, 'o', 'mem-note', 'middle');
    this.zc = vec(floatLayer, 'o', R.z, null); // a copy of z on its way into the synapse
    this.zc.g.style.pointerEvents = 'none';

    // outputs: one per tick (CTM) or per token (CMM)
    this.outX = (t) => (ctm ? this.W / 2 - ((steps.length - 1) * 64) / 2 + t * 64 - (wide ? 0 : 0) : this.colX(t));
    this.outputLabel = text(outLayer, this.outX(0) - 28, Y.out + this.ho / 2 + 4, 'output', 'row-label', 'end');
    this.O = steps.map((s, t) => {
      const v = vec(outLayer, 'o', R.y, { kind: 'so', i: t });
      v.set(s.y);
      v.pos(this.outX(t), Y.out);
      v.flag('cached', true);
      if (ctm) {
        const n = el('text', { x: this.cell / 2, y: this.ho + 20, 'text-anchor': 'middle', class: 'mem-note' }, v.g);
        n.textContent = `tick ${t + 1}`;
      }
      return v;
    });

    // overview bubble (wide stage only)
    this.bubble = el('foreignObject', { x: this.W - 330, y: 200, width: 300, height: 420, class: 'write-guide' }, L('bubble'));
    const body = document.createElementNS('http://www.w3.org/1999/xhtml', 'div');
    body.className = 'write-guide-body summary neuron-bubble';
    body.innerHTML = plastic
      ? '<div class="wg-title">Weights that change as it runs</div><div class="wg-intro">A thought machine with one element per tick. Its synchronization covers every pair of neurons, a full grid, and that grid is added to the synapse’s fixed weights at a fixed share. So the synapse itself changes with what the neurons have been doing: memory in the weights, not only in the activity.</div>'
      : ctm
      ? '<div class="wg-title">Thinking in ticks</div><div class="wg-intro">The input is read again on every internal tick. Each neuron keeps a short history and has its own small model. How pairs of neurons fire together over time, their synchronization, is what the machine attends and answers with.</div>'
      : '<div class="wg-title">Short- and long-term memory</div><div class="wg-intro">Each tick the newest pre-activation joins a short window. A small Transformer lets the window and a few long-term memory tokens attend to each other, rewriting long-term memory. Neurons read the result; their synchronization is the output.</div>';
    this.bubble.appendChild(body);
    this.bubble.style.display = 'none';

    this._buildPoster(posterLayer, spec);
    this.posterFlows = Array.from({ length: 6 }, () => el('path', { class: 'flow', fill: 'none', 'marker-end': 'url(#arrow)' }, posterLayer));

    const list = [{ id: 'intro', t: 0, dur: MS.intro }];
    steps.forEach((_, t) => this.beats.forEach((id) => list.push({ id, t, dur: MS[id] * pace(t) })));
    list.push({ id: 'outro', t: steps.length - 1, dur: MS.outro });
    this.tl = buildTimeline(list);
    return this.tl;
  }

  // Scene's poster builder expects split vectors; this scene has none.
  get split() {
    return [];
  }

  caption(id, t) {
    if (id === 'intro' || id === 'outro') return FIRST[this.kind][id];
    if (id === 'focus' && t > 0) return `Next: “${this.steps[t].word}”`;
    if (t < 2 || !LATER[this.kind][id]) return FIRST[this.kind][id];
    return LATER[this.kind][id];
  }

  _done(id, b) {
    return this.BI[id] != null && b >= this.BI[id];
  }

  // ---------- pieces ----------

  _syncCells(out, act) {
    const D = this.D;
    const M = Array.from({ length: D }, () => Array(D).fill(null));
    this.pairCells.forEach(([which, [i, j]], n) => {
      const p = which === 'out' ? n : n - this.steps[0].outPairs.length;
      const src = which === 'out' ? out : act;
      M[Math.min(i, j)][Math.max(i, j)] = src ? src[p] : null;
    });
    this.syncG.set(M);
  }

  _syncAt(t, outDone, actDone) {
    const s = this.steps[t];
    if (this.plastic) return this.syncG.set(outDone ? s.Smat : s.P);
    if (this.ctm) {
      const act = actDone ? s.Sact : t > 0 ? this.steps[t - 1].Sact : null;
      this._syncCells(outDone ? s.Sout : s.SoutPrev, act);
    } else this._syncCells(outDone ? s.S : t > 0 ? this.steps[t - 1].S : null, null);
  }

  _window(M, dx = 0, oldest = 1) {
    // CTM keeps the window as rows (neurons); CMM as columns (ticks): show both as rows
    const rows = this.cmm ? T_(M) : M;
    this.win.set(rows);
    this.win.pos(this.P.A.x + dx, this.P.A.y);
    this.win.cells.forEach((row) => row.forEach((c, j) => (c.style.opacity = j === 0 ? oldest : 1)));
  }

  _nlmGlow(e) {
    // e: 0 → 1, a wave down the neurons
    this.nlm.forEach(({ line, dot }, i) => {
      const a = span(e, i / (this.D + 2), (i + 3) / (this.D + 2), ease.linear);
      const on = a > 0 && a < 1 ? 1 : 0;
      dot.classList.toggle('on', !!on);
      line.classList.toggle('on', !!on);
    });
  }

  _chipsAndThreads(s, e, oPos) {
    const m = Math.max(...s.w);
    this.chips.forEach(({ g, r, n }, i) => {
      g.style.opacity = e;
      r.style.fillOpacity = 0.25 + 0.75 * (s.w[i] / m);
      n.textContent = pct(s.w[i]);
    });
    this.threads.forEach((th, i) => {
      if (!oPos || e <= 0) return (th.style.display = 'none');
      th.style.display = '';
      const a = { x: this.colX(i) + 11 + this.cell / 2, y: this.Y.split - 34 };
      const b = { x: oPos.x + this.cell / 2, y: oPos.y + this.hx + 8 };
      th.setAttribute('d', `M${a.x} ${a.y} C${a.x} ${(a.y + b.y) / 2} ${b.x} ${(a.y + b.y) / 2} ${b.x} ${b.y}`);
      th.style.strokeWidth = 0.8 + 6 * s.w[i];
      th.style.opacity = e * (0.25 + 0.75 * (s.w[i] / m));
    });
  }

  _flowPath(p, a, b, via = null) {
    p.style.display = '';
    p.setAttribute('d', via ? `M${a.x} ${a.y} ${via} ${b.x} ${b.y}` : `M${a.x} ${a.y} C${a.x} ${(a.y + b.y) / 2} ${b.x} ${(a.y + b.y) / 2} ${b.x} ${b.y}`);
  }

  _attn(s, o) {
    if (!this.cmm) return;
    this.attnG.style.opacity = o;
    this.attnLabel.style.opacity = o;
    if (!s) return;
    // shaded relative to each reading token's largest weight; the hover card gives the numbers
    this.attnCells.forEach((row, i) => row.forEach((c, j) => (c.style.fillOpacity = 0.08 + 0.92 * (s.attn[i][j] / Math.max(...s.attn[i])))));
  }

  // ---------- state ----------

  renderState(t, b) {
    const s = this.steps[t];
    const Y = this.Y;
    const P = this.P;
    const intro = b === -1;
    const ctm = this.ctm;
    this.poster.style.display = 'none';
    this.posterFlows.forEach((p) => (p.style.display = 'none'));
    this.bubble.style.display = 'none';
    this.camera.set(this.camFor(t, b));
    this.title.style.opacity = intro ? 1 : 0;
    for (const g of [this.boxG, this.memLayer]) g.style.opacity = intro ? 0 : 1;
    if (ctm) this.inLayer.style.opacity = this.threadLayer.style.opacity = intro ? 0 : 1;
    this.memN = ctm ? this.N : this._done('synapse', b) ? t + 1 : t;

    // tokens: all of the CTM's input is present at once
    this.tokens.forEach((v, i) => {
      v.pos(this.colX(i), Y.tok);
      v.fade(ctm || intro ? 1 : i > t ? DIM : 1);
      v.flag('current', !ctm && !intro && i === t);
    });
    this.outputLabel.style.opacity = t > 0 || b >= this.BI.mix ? 1 : 0;
    this.O.forEach((v, i) => {
      v.show(i < t || (i === t && b >= this.BI.mix));
      v.fade(1);
      v.flag('current', i === t && b >= this.BI.mix);
    });

    // memory after beat b
    const pushed = this._done('synapse', b);
    this._window(pushed ? s.A : s.A0);
    const tilde = !ctm && this._done('memory', b) && !this._done('neurons', b);
    if (tilde) this.win.set(T_(s.At));
    this.tildeLabel.style.opacity = tilde ? 1 : 0;
    if (this.cmm) {
      this.sinkG.set(Array.from({ length: this.D }, () => [0]));
      this.ltm.set(T_(this._done('memory', b) ? s.B : s.B0));
      this.ltm.flash(0);
      this._attn(null, 0);
    }
    this.aVec.show(false);
    const zNow = this._done('neurons', b) ? s.z : s.zPrev;
    this.zVec.set(zNow);
    this.zTop.set(zNow);
    this._nlmGlow(0);
    this._syncAt(t, this._done('mix', b), this._done('sync', b));
    this.syncG.flash(0);
    this.win.flash(0);
    const read = this._done('mix', b);
    this.Sv.set(read ? (ctm ? s.Sout : this.plastic ? s.Srow : s.S) : null);
    if (this.plastic) {
      this.plasticG.show(false);
      this.synNote.style.opacity = 0;
      this.row1.style.opacity = read ? 1 : 0;
    }
    this.Sv.show(true);
    this.Sv.flag('ghost', !read);
    this.yv.show(false);
    this.ylabel.style.opacity = 0;
    if (ctm) {
      const made = this._done('sync', b) && !this._done('attend', b);
      this.Sa.set(this._done('sync', b) ? s.Sact : null);
      this.qv.show(made);
      this.qv.set(s.q);
      this.qv.turn(-90);
      this.qv.pos(P.qBelow.x, P.qBelow.y);
      this.qv.fade(1);
      this._chipsAndThreads(s, 0, null);
    }
    const oShown = ctm ? this._done('attend', b) && !this._done('synapse', b) : this._done('project', b) && !this._done('synapse', b);
    this.ov.set(s.o);
    this.ov.scale(1);
    this.zc.scale(1);
    this.ov.show(oShown);
    this.ov.fade(1);
    const oPos = ctm ? P.oPark : this._splitPos(t, 0);
    this.ov.pos(oPos.x, oPos.y);
    this._oLabelAt(oPos, oShown ? 1 : 0);
    this.zc.show(false);
    this.synRect.classList.remove('on');
    [this.synIn, this.synOut, this.zIn].forEach((p) => (p.style.display = 'none'));
  }

  _oLabelAt(pos, o) {
    this.oLabel.setAttribute('x', pos.x + this.cell / 2);
    this.oLabel.setAttribute('y', pos.y - 12);
    this.oLabel.style.opacity = o;
  }

  _splitPos(t) {
    return { x: this.colX(t), y: this.Y.split };
  }

  // ---------- cameras ----------

  camIntro() {
    const w = (this.N - 1) * this.pitch + this.cell;
    return { cx: this.W / 2, cy: this.Y.tok + 22, s: clamp(1000 / (w + 260), 1, 1.8) };
  }
  camFocus(t) {
    return { cx: this.colX(t) + this.cell / 2, cy: 700, s: t < 2 ? 1.6 : 1.4 };
  }
  camOverview() {
    return { cx: this.W / 2, cy: 452, s: 1 };
  }
  camFor(t, b) {
    if (b === -1) return this.camIntro();
    if (!this.ctm && (b === this.BI.focus || b === this.BI.project)) return this.camFocus(t);
    return this.camOverview();
  }
  camPoster() {
    const top = this.posterTop();
    const bottom = this.Y.word + 30;
    return { cx: this.W / 2, cy: (top + bottom) / 2, s: Math.min(1.2, 880 / (bottom - top), this.W / (this.W + 40)) };
  }
  spread() {
    return 0;
  }
  posterToken(also = []) {
    const other = also.find((sc) => !(sc instanceof NeuronScene));
    if (other && !this.ctm) return other.posterToken([]);
    return Math.min(2, this.T - 1);
  }

  // ---------- beats ----------

  applyIntro(p) {
    this.title.style.opacity = span(p, 0, 0.25);
    this.tokens.forEach((v, i) => {
      const a = 0.25 + (i * 0.4) / this.N;
      const e = span(p, a, a + 0.22, ease.out);
      v.fade(e);
      v.pos(this.colX(i), this.Y.tok + 26 * (1 - e));
    });
    const c = this.camIntro();
    this.camera.set(lerpCam({ ...c, s: c.s * 1.08 }, c, span(p, 0, 0.8)));
  }

  _enter(p) {
    // the first beat after the intro brings in the memory
    const e = span(p, 0.1, 0.5);
    this.title.style.opacity = 1 - e;
    for (const g of [this.boxG, this.memLayer]) g.style.opacity = e;
    if (this.ctm) this.inLayer.style.opacity = this.threadLayer.style.opacity = e;
    this.camera.set(lerpCam(this.camIntro(), this.camOverview(), span(p, 0, 0.45)));
  }

  _closeOutput(t, p) {
    if (t === 0) return;
    this.O[t - 1].flag('current', p < 0.2);
  }

  apply_focus(t, p) {
    if (t === 0) this._enter(p);
    else {
      this._closeOutput(t, p);
      this.tokens[t - 1].flag('current', false);
      this.camera.set(lerpCam(this.camOverview(), this.camFocus(t), span(p, 0.15, 0.85)));
    }
    if (t === 0) this.camera.set(lerpCam(this.camIntro(), this.camFocus(0), span(p, 0.15, 0.85)));
    this.tokens.forEach((v, i) => v.fade(lerp(t === 0 ? 1 : i >= t ? DIM : 1, i > t ? DIM : 1, span(p, 0.1, 0.6))));
    this.tokens[t].flag('current', p > 0.2);
    if (t === 0) for (const g of [this.boxG, this.memLayer]) g.style.opacity = span(p, 0.4, 0.9);
  }

  // CMM: the element is embedded into the input vector o
  apply_project(t, p) {
    const s = this.steps[t];
    const tok = this.tokens[t];
    const sp = this._splitPos(t);
    const rise = span(p, 0.05, 0.4);
    this.ov.show(true);
    this.ov.pos(lerp(tok.x, sp.x, rise), lerp(tok.y, sp.y, rise));
    this.ov.set(lerpArr(s.x, s.o, span(p, 0.45, 0.8)));
    this._oLabelAt(sp, span(p, 0.6, 0.8));
  }

  // Plastic CTM: last tick's synchronization grid joins the synapse's fixed weights
  apply_plastic(t, p) {
    const s = this.steps[t];
    const P = this.P;
    const sp = P.synapse;
    const g = this.plasticG;
    this.camera.set(lerpCam(this.camFocus(t), this.camOverview(), span(p, 0, 0.15)));
    const go = span(p, 0.15, 0.6);
    const k = 1 - 0.75 * go;
    const side = this.D * PITCH;
    const x = lerp(P.sync.x, sp.x + sp.w / 2 - (side * k) / 2, go);
    const y = lerp(P.sync.y, sp.y + sp.h / 2 - (side * k) / 2, go);
    g.show(p > 0.08 && p < 0.72);
    g.set(s.P);
    g.g.setAttribute('transform', `translate(${x},${y}) scale(${k})`);
    g.fade(span(p, 0.08, 0.15) * (1 - span(p, 0.62, 0.72)));
    this.syncG.flash(span(p, 0.02, 0.1) * (1 - span(p, 0.15, 0.22)));
    this.synRect.classList.toggle('on', p > 0.55 && p < 0.95);
    const empty = s.P.every((row) => row.every((v) => v === 0));
    this.synNote.textContent = empty ? 'no grid yet: fixed weights alone' : 'fixed weights + grid';
    this.synNote.style.opacity = span(p, 0.6, 0.7) * (1 - span(p, 0.94, 1));
  }

  apply_sync(t, p) {
    const s = this.steps[t];
    const P = this.P;
    if (t === 0) this._enter(p);
    else this._closeOutput(t, p);
    // z meets itself: the action pairs' running products update
    const e = span(p, 0.12, 0.45);
    const prev = t > 0 ? this.steps[t - 1].Sact : s.Sact.map(() => 0);
    this._syncCells(s.SoutPrev, lerpArr(prev, s.Sact, e));
    this.syncG.flash(span(p, 0.1, 0.18) * (1 - span(p, 0.42, 0.5)));
    this.Sa.set(p > 0.48 ? s.Sact : null);
    this.Sa.fade(p > 0.48 ? span(p, 0.48, 0.6) : 1);
    this.qv.show(p > 0.62);
    this.qv.fade(span(p, 0.62, 0.78));
  }

  apply_attend(t, p) {
    const s = this.steps[t];
    const P = this.P;
    // the query travels to the input, upright, and is compared with every key
    const go = span(p, 0.0, 0.3);
    this.qv.show(go < 1 || p < 0.95);
    this.qv.turn(-90 * (1 - go));
    this.qv.pos(lerp(P.qBelow.x, P.qPark.x, go), lerp(P.qBelow.y, P.qPark.y, go));
    this.qv.fade(1 - span(p, 0.88, 0.98));
    const w = span(p, 0.32, 0.5);
    const mix = span(p, 0.55, 0.85);
    this._chipsAndThreads(s, w, mix > 0 ? P.oPark : null);
    this.threads.forEach((th) => (th.style.opacity *= mix > 0 ? Math.min(1, mix * 3) : 0));
    this.ov.show(mix > 0);
    this.ov.set(lerpArr(s.o.map(() => 0), s.o, mix));
    this.ov.pos(P.oPark.x, P.oPark.y);
    this._oLabelAt(P.oPark, mix);
  }

  apply_synapse(t, p) {
    const s = this.steps[t];
    const P = this.P;
    const sp = P.synapse;
    const box = { x: sp.x + sp.w / 2 - this.cell / 2, y: sp.y + sp.h / 2 - this.hx / 2 };
    // o and a copy of z travel into the synapse
    const go = span(p, 0.05, 0.35);
    const from = this.ctm ? P.oPark : this._splitPos(t);
    this.ov.show(go < 1);
    this.ov.pos(lerp(from.x, box.x - 14, go), lerp(from.y, box.y, go));
    this.ov.scale(1 - 0.5 * go);
    this.ov.fade(1 - span(p, 0.28, 0.36));
    this._oLabelAt({ x: lerp(from.x, box.x - 14, go), y: lerp(from.y, box.y, go) }, 1 - go);
    this.zc.show(go > 0 && go < 1);
    this.zc.set(s.zPrev);
    this.zc.pos(lerp(P.z.x, box.x + 14, go), lerp(P.z.y, box.y, go));
    this.zc.scale(1 - 0.5 * go);
    this.zc.fade(1 - span(p, 0.28, 0.36));
    this.synRect.classList.toggle('on', p > 0.3 && p < 0.5);
    // the new pre-activation appears beside the window, then the window shifts one tick
    const appear = span(p, 0.42, 0.56);
    const shift = span(p, 0.62, 0.92);
    this.aVec.show(appear > 0);
    this.aVec.set(s.a);
    this.aVec.fade(appear);
    this.aVec.pos(P.slot.x - PITCH * shift - 3 * shift, lerp(sp.y - this.hx - 8, P.slot.y, span(p, 0.45, 0.6)));
    this._window(s.A0, -PITCH * shift, 1 - shift);
    this.memN = t + (this.ctm ? 0 : shift);
    if (this.ctm) this.memN = this.N;
  }

  apply_memory(t, p) {
    const s = this.steps[t];
    // memory tokens attend to each other; long-term memory and the window are rewritten
    this._attn(s, span(p, 0.08, 0.3) * (1 - span(p, 0.86, 1)));
    const e = span(p, 0.4, 0.75);
    this.ltm.set(lerpMat(T_(s.B0), T_(s.B), e));
    this.win.set(lerpMat(T_(s.A), T_(s.At), e));
    this.ltm.flash(span(p, 0.38, 0.45) * (1 - span(p, 0.75, 0.82)));
    this.tildeLabel.style.opacity = span(p, 0.6, 0.75);
  }

  apply_neurons(t, p) {
    const s = this.steps[t];
    this._nlmGlow(span(p, 0.08, 0.7, ease.linear));
    const e = span(p, 0.3, 0.75);
    this.zVec.set(lerpArr(s.zPrev, s.z, e));
    this.zTop.set(lerpArr(s.zPrev, s.z, e));
    if (this.cmm) {
      // the transformed copy is discarded; the raw window stays
      const back = span(p, 0.8, 0.95);
      this.win.set(lerpMat(T_(s.At), T_(s.A), back));
      this.tildeLabel.style.opacity = 1 - back;
    }
  }

  apply_mix(t, p) {
    const s = this.steps[t];
    const P = this.P;
    const e = span(p, 0.06, 0.36);
    if (this.ctm) this._syncCells(lerpArr(s.SoutPrev, s.Sout, e), s.Sact);
    else if (this.plastic) {
      this.syncG.set(lerpMat(s.P, s.Smat, e));
      this.row1.style.opacity = span(p, 0.36, 0.44);
    }
    else this._syncCells(lerpArr(t > 0 ? this.steps[t - 1].S : s.S.map(() => 0), s.S, e), null);
    this.syncG.flash(span(p, 0.04, 0.1) * (1 - span(p, 0.34, 0.4)));
    const S = this.ctm ? s.Sout : this.plastic ? s.Srow : s.S;
    this.Sv.flag('ghost', p < 0.38);
    this.Sv.set(p >= 0.38 ? S : null);
    // y = W_out S, then up to this tick's (or token's) output
    const appear = span(p, 0.5, 0.62);
    const fly = span(p, 0.68, 0.94);
    const o = this.O[t];
    this.yv.show(appear > 0 && p < 0.97);
    this.yv.set(s.y);
    this.yv.fade(appear);
    this.yv.pos(lerp(P.y.x, o.x, fly), lerp(P.y.y, o.y, fly));
    this.ylabel.style.opacity = appear * (1 - fly);
    o.show(p >= 0.97);
    o.flag('current', p >= 0.97);
    this.outputLabel.style.opacity = t > 0 ? 1 : span(p, 0.8, 0.97);
  }

  applyOutro(p) {
    const T = this.T;
    this.O[T - 1].flag('current', p < 0.05);
    const c = this.camOverview();
    this.camera.set(lerpCam(c, { ...c, s: c.s * 0.95 }, span(p, 0.2, 1)));
  }

  // ---------- overview ----------

  drawOverview(t = this.posterToken(), cam = null) {
    const s = this.steps[t];
    const P = this.P;
    const ctm = this.ctm;
    this.inspecting = null;
    this.renderState(t, this.cmm ? this.BI.memory : this.BI.neurons);
    this.cur = { id: 'overview', t };
    this.camera.set(cam ?? this.camPoster());
    this.poster.style.display = '';
    this.bubble.style.display = this.W >= 1000 ? '' : 'none';
    this.title.style.opacity = 0;
    this.tokens.forEach((v, i) => v.flag('current', !ctm && i === t));

    // the whole cycle at once
    this._window(s.A);
    this.zVec.set(s.z);
    this.zTop.set(s.z);
    this._syncAt(t, true, true);
    this.Sv.flag('ghost', false);
    this.Sv.set(ctm ? s.Sout : this.plastic ? s.Srow : s.S);
    this.yv.show(true);
    this.yv.set(s.y);
    this.yv.fade(1);
    this.yv.pos(P.y.x, P.y.y);
    this.ylabel.style.opacity = 1;
    const o = this.O[t];
    o.show(true);
    o.flag('current', true);
    this.outputLabel.style.opacity = 1;
    const f = this.posterFlows;
    const sp = P.synapse;
    const synMid = { x: sp.x + sp.w / 2, y: sp.y };
    // y → output
    this._flowPath(f[0], { x: P.y.x + this.cell / 2, y: P.y.y - 22 }, { x: o.x + this.cell / 2, y: this.Y.out + this.ho + (ctm ? 28 : 8) });
    // synapse → window's newest column
    this._flowPath(f[1], { x: synMid.x, y: sp.y - 4 }, { x: P.A.x + (this.M - 1) * PITCH + 8, y: P.A.y + this.hx + 22 });
    // z → synapse
    this._flowPath(f[2], { x: P.z.x + 8, y: P.z.y + this.hx + 8 }, { x: sp.x + sp.w + 6, y: sp.y + sp.h / 2 }, `C${P.z.x + 8} ${sp.y + sp.h / 2} ${P.z.x} ${sp.y + sp.h / 2}`);
    if (ctm) {
      this._attn(null, 0);
      this.Sa.set(s.Sact);
      this.qv.show(true);
      this.qv.turn(0);
      this.qv.fade(1);
      this.qv.pos(P.qPark.x, P.qPark.y);
      this._chipsAndThreads(s, 1, P.oPark);
      this.ov.show(true);
      this.ov.scale(1);
      this.ov.pos(P.oPark.x, P.oPark.y);
      this._oLabelAt(P.oPark, 1);
      // S action → q at the input;  o → synapse
      this._flowPath(f[3], { x: P.Sact.x - 4, y: P.Sact.y + 8 }, { x: P.qPark.x + this.cell / 2, y: P.qPark.y - 26 }, `C${P.qPark.x + 8} ${P.Sact.y + 8} ${P.qPark.x + 8} ${P.Sact.y + 8}`);
      this._flowPath(f[4], { x: P.oPark.x + this.cell + 8, y: P.oPark.y + this.hx / 2 }, { x: sp.x - 6, y: sp.y + sp.h / 2 }, `C${sp.x - 40} ${P.oPark.y + this.hx / 2} ${sp.x - 40} ${sp.y + sp.h / 2}`);
    } else {
      if (this.cmm) {
        this._attn(s, 1);
        this.ltm.set(T_(s.B));
      } else {
        // the grid feeds the synapse's weights
        this._flowPath(f[5], { x: P.sync.x + (this.D * PITCH) / 2, y: P.sync.y + this.D * PITCH + 4 }, { x: sp.x + sp.w + 6, y: sp.y + 8 }, `C${P.sync.x + (this.D * PITCH) / 2} ${sp.y + 8} ${P.sync.x + 20} ${sp.y + 8}`);
        this.synNote.textContent = 'fixed weights + grid';
        this.row1.style.opacity = 1;
        this.synNote.style.opacity = 1;
      }
      this._window(s.A);
      this.tildeLabel.style.opacity = 0;
      const op = this._splitPos(t);
      this.ov.show(true);
      this.ov.scale(1);
      this.ov.fade(1);
      this.ov.pos(op.x, op.y);
      this._oLabelAt(op, 1);
      const tok = this.tokens[t];
      this._flowPath(f[3], { x: tok.x + this.cell / 2, y: this.Y.tok - 8 }, { x: op.x + this.cell / 2, y: op.y + this.hx + 8 });
      this._flowPath(f[4], { x: op.x + this.cell / 2, y: op.y - 24 }, { x: sp.x + sp.w / 2, y: sp.y + sp.h + 6 }, `C${op.x + 8} ${sp.y + sp.h + 40} ${sp.x + sp.w / 2} ${sp.y + sp.h + 40}`);
    }
    return { caption: '', captionOpacity: 0 };
  }

  // ---------- hover ----------

  _describePlastic(kind, i, s, now, word) {
    const D = this.D;
    const t = this.cur?.t ?? 0;
    switch (kind) {
      case 'box':
        return { title: `Memory: fixed size, ${stateSize(this.spec)} numbers`, html: `A window of the last ${this.M} pre-activations (${D * this.M}), z (${D}), and α, β for all ${D * D} ordered neuron pairs (${2 * D * D}). The synchronization grid is the memory and also the plastic weights. Real models: 128 neurons, so 16,384 pairs, and a window of 10. Reset at the start of every sequence.`, chart: true };
      case 'x':
        return { title: `Element ${word(i)}`, html: 'Goes into the synapse as it is: the plastic cell has no embedding of its own.' };
      case 'oin':
        return { title: `Input for ${word(t)}`, html: 'The element itself, concatenated with z: [x; z].' };
      case 'synapse':
        return { title: 'Plastic synapse', html: `u = W<sub>down</sub> [x; z] + b, then a = LN(G<sup>T</sup> u) with G = (W + αP) / ‖W + αP‖. W is fixed and learned (orthogonal at the start); P is last tick’s synchronization grid; α = 0.3 ‖W‖ / ‖P‖ keeps the plastic part at a fixed share, here ${s.alphaP > 100 ? 'unused, since P is still zero' : `α = ${s.alphaP.toFixed(3)}`}. The paper’s blog writes a = G W<sub>down</sub> [z; o]; the code is as here: transposed, input first, with a bias and a LayerNorm.` };
      case 'a':
        return { title: `New pre-activations, ${now}`, html: 'One number per neuron, from the plastic synapse. It enters the window as the newest column; the oldest leaves.' };
      case 'window':
        return { title: 'Pre-activation history A', html: `Rows are neurons, columns the last ${this.M} ticks, newest on the right.` };
      case 'nlm':
        return { title: 'Neuron-level models', html: 'z<sub>d</sub> = GLU(W<sub>d</sub> A<sub>d</sub>): one linear layer per neuron with private weights and no bias, then a GLU.' };
      case 'sync':
        return { title: 'Synchronization S, all pairs', html: `For every ordered pair i, j, the diagonal included: α ← e<sup>−r</sup> α + z<sub>i</sub> z<sub>j</sub>, β ← e<sup>−r</sup> β + 1, S = RMSNorm(α / √β), each pair with its own decay r. Row 1 is read out; the whole ${D} × ${D} grid becomes the next tick’s plastic weights P. Not quite symmetric, since i, j and j, i have different decays.` };
      case 'S':
        return { title: `Row 1 of S, ${now}`, html: `Neuron 1 synchronized with every neuron: the first ${D} of the ${D * D} entries, which is what the code returns as the cell’s output.` };
      case 'y':
        return { title: `Output, ${now}`, html: 'y = W<sub>out</sub> S<sub>row 1</sub> + b.' };
      case 'so':
        return { title: `Output for ${word(i)}`, html: 'Read from row 1 of the synchronization right after this element.' };
    }
    return null;
  }

  _highlightColumn(i, on) {
    if (i == null) return;
    for (const v of [this.tokens[i], this.K[i], this.V[i], this.O[i]]) v?.flag('hl', on);
  }

  describe({ kind, i }) {
    const t = this.cur?.t ?? 0;
    const s = this.steps[t];
    const ctm = this.ctm;
    const esc = (x) => x.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
    const word = (j) => `“${esc(this.words[j])}”`;
    const now = ctm ? `tick ${t + 1}` : word(t);
    const D = this.D;
    if (this.plastic) {
      const card = this._describePlastic(kind, i, s, now, word);
      if (card) return card;
    }
    switch (kind) {
      case 'box': {
        const size = stateSize(this.spec);
        return ctm
          ? { title: `Neuron state: fixed size, ${size} numbers`, html: `A window of the last ${this.M} pre-activations for each of ${D} neurons (${D * this.M}), the post-activations z (${D}), and a running α and β for each of the 12 synchronized pairs (24). Real models: 2048 to 4096 neurons with a window of 25. Nothing grows with the input or with the number of ticks; the full history of z is never stored (Darlow et al. 2025, appendix H).`, chart: true }
          : { title: `Memory: fixed size, ${size} numbers`, html: `A window of the last ${this.M} pre-activations (${D * this.M}), ${CMM_SIZE.ML} long-term memory tokens (${D * CMM_SIZE.ML}), z (${D}) and α, β for ${CMM_SIZE.pairs} pairs (${2 * CMM_SIZE.pairs}). On copy, real models keep a window of 10 and 128 long-term tokens of 224 numbers: still fixed, whatever the length.`, chart: true };
      }
      case 'x':
        return { title: `Token vector of ${word(i)}`, html: ctm ? 'Part of the fixed input. The CTM reads all of it on every tick; in the paper the input is an image’s or a maze’s features.' : 'One element of the sequence, given to the machine on its own tick.' };
      case 'k':
        return { title: `Key of ${word(i)}`, html: 'k = W<sub>k</sub> x, computed once from the input and reused on every tick (the same keys as the vanilla layer here).' };
      case 'v':
        return { title: `Value of ${word(i)}`, html: 'v = W<sub>v</sub> x, computed once and reused on every tick.' };
      case 'w':
        return { title: `Attention weight on ${word(i)}, ${now}`, html: `${pct(s.w[i])} = softmax(q · k / √${D}). The query changes every tick, so where the machine looks changes while the input stays the same.` };
      case 'q':
        return { title: `Query, ${now}`, html: 'q = W<sub>in</sub> S<sub>action</sub>: made from the synchronization of the action neuron pairs, not from any token (Darlow et al. 2025, eq. 7).' };
      case 'oin':
        return ctm
          ? { title: `Attention output, ${now}`, html: 'o = Σ w<sub>i</sub> v<sub>i</sub>: the weighted sum of the input values (eq. 8).' }
          : { title: `Input vector of ${word(t)}`, html: 'o = W<sub>emb</sub> x: the element, linearly embedded. On the algorithmic tasks it goes straight to the synapse; there is no cross-attention.' };
      case 'synapse':
        return ctm
          ? { title: 'Synapse model', html: 'a = LN(GLU(W [o; z] + b)): what was read and the neurons’ current outputs are mixed into one new pre-activation per neuron (eq. 1). Real models use a deep U-Net here.' }
          : { title: 'Synapse model', html: 'a = LN(W<sub>2</sub> tanh(W<sub>1</sub> [o; z] + b<sub>1</sub>) + b<sub>2</sub>): the input and the neurons’ outputs make one new pre-activation per neuron (eq. 1).' };
      case 'a':
        return { title: `New pre-activations, ${now}`, html: 'One number per neuron. It enters the window as the newest column; the oldest column leaves (first in, first out).' };
      case 'window':
        return ctm
          ? { title: 'Pre-activation history A', html: `Rows are neurons, columns the last ${this.M} ticks, newest on the right (eq. 2). Each neuron’s model sees only its own row. The paper’s window is 25 ticks.` }
          : { title: 'Short-term memory A', html: `The last ${this.M} pre-activations, as ${this.M} tokens of ${D} numbers (one column each, newest on the right). The Transformer reads the raw window; its transformed copy Ã feeds the neurons once and is discarded.` };
      case 'ltm':
        return { title: 'Long-term memory B', html: `${CMM_SIZE.ML} memory tokens of ${D} numbers. Every tick, B ← LN(B̃), where B̃ is the Transformer’s output for these tokens (eqs. 5, 13). It starts from a learned value; nothing else writes it.` };
      case 'sink':
        return { title: 'Sink token', html: 'A token whose value is zeroed in every attention layer: attending to it lets a token read nothing (eq. 9).' };
      case 'attn':
        return { title: `Attention between memory tokens, ${now}`, html: 'Rows: the token that reads; columns: the token read. Sink, long-term memory and window all attend to each other, with no mask (one head here; four in the paper). Positions are added to queries and keys only.' };
      case 'nlm':
        return ctm
          ? { title: 'Neuron-level models', html: 'Every neuron has its own small network with private weights: z<sub>d</sub> = g<sub>d</sub>(A<sub>d</sub>), reading only that neuron’s own row of the window (eq. 3; two GLU layers, as in the code).' }
          : { title: 'Neuron-level models', html: 'z = LN(GLU(W<sub>d</sub> Ã<sub>d</sub>)): each neuron reads its own row of the transformed window, along time (eq. 14).' };
      case 'z':
        return { title: `Post-activations z, ${now}`, html: 'One number per neuron: what each neuron outputs now. The synapse reads it on the next tick, and every chosen pair multiplies its two numbers into the synchronization.' };
      case 'sync':
        return ctm
          ? { title: 'Synchronization S', html: `For each chosen pair of neurons i, j: α ← e<sup>−r</sup> α + z<sub>i</sub> z<sub>j</sub>, β ← e<sup>−r</sup> β + 1, S = α / √β (eqs. 16-17). Pairs whose numbers rise and fall together get large S. Top-left: output pairs (first ${CTM_SIZE.J} neurons); bottom-right: action pairs (last ${CTM_SIZE.J}). Each pair has its own learned decay r.` }
          : { title: 'Synchronization S', html: `For ${CMM_SIZE.pairs} random neuron pairs: α ← e<sup>−r</sup> α + z<sub>i</sub> z<sub>j</sub>, β ← e<sup>−r</sup> β + 1, S = RMSNorm(α / β). Unlike the CTM, β is not square-rooted.` };
      case 'Sact':
        return { title: `Action synchronization, ${now}`, html: 'The action pairs’ S, before this tick’s update of z. It becomes the query.' };
      case 'Sout':
      case 'S':
        return { title: `Output synchronization, ${now}`, html: ctm ? 'The output pairs’ S, after this tick’s z. The answer is read from it, not from z.' : 'The output is read from the synchronization, not from z.' };
      case 'y':
        return { title: `Output, ${now}`, html: ctm ? `y = W<sub>out</sub> S<sub>out</sub> (eq. 6). Certainty 1 − normalized entropy: ${pct(s.certainty)}. Training uses the tick with the lowest loss and the most certain tick.` : 'y = W<sub>out</sub> S + b, read on every tick.' };
      case 'so':
        return ctm
          ? { title: `Prediction at tick ${i + 1}`, html: `The CTM answers at every tick. Certainty ${pct(this.steps[i].certainty)}; the paper picks the most certain tick (untrained weights here, so the numbers carry no meaning).` }
          : { title: `Output for ${word(i)}`, html: 'Read from the synchronization right after this element.' };
    }
    return { title: '' };
  }
}
