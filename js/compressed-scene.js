// DeepSeek-V4 layers on the attention stage. The left bank grows one summary
// at a time, the right one slides. A single column serves as key AND value.
// An index key belongs to a summary, never to a raw token in the window.
import { Scene, fmtPct } from './scene.js';
import { el, Vec, setCellSize, vecHeight, WEIGHT, lerpCam, rgb, valueRGB } from './svg.js';
import { buildTimeline, span } from './timeline.js';
import { lerp, clamp, lerpArr } from './math.js';
import { compressedMemory } from './compressed-model.js';

const score = (x) => x.toFixed(2).replace('-', '−');
const quote = (word) => '“' + word.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;') + '”';
const range = (block) => (block.start + 1) + '–' + (block.end + 1);
const show = (el, opacity) => {
  el.style.display = opacity > 0 ? '' : 'none';
  el.style.opacity = opacity;
};
const text = (parent, x, y, str, cls = 'row-label', anchor = 'middle') => {
  const node = el('text', { x, y, 'text-anchor': anchor, class: cls }, parent);
  node.textContent = str;
  return node;
};

export class CompressedScene extends Scene {
  load(steps, spec) {
    this.steps = steps;
    this.spec = spec;
    this.csa = spec.kind === 'csa';
    this.rankLabel = null;
    this.hoverCol = this.inspecting = null;
    this.beats = ['focus', 'project', 'append', 'compress', ...(this.csa ? ['index', 'select'] : []), 'score', 'softmax', 'mix'];
    this.BI = Object.fromEntries(this.beats.map((id, b) => [id, b]));
    this.LAST = this.beats.length - 1;
    setCellSize(16);
    this.cell = 16;
    this.hx = this.ho = this.splitH = vecHeight(spec.dh);
    const Y = this.Y = { out: 20, kv: 237, lane: 377, split: 604, tok: 740, word: 878 };
    this.world.replaceChildren();
    const wide = this.W >= 1000;
    this.pitch = clamp((this.W - (wide ? 220 : 270)) / this.T, wide ? 84 : 60, 130);
    const cx = this.W / 2;
    this.x0 = cx - (this.T - 1) * this.pitch / 2 - 8;
    const layer = (cls) => el('g', { class: cls }, this.world);
    this.title = layer('title');
    text(this.title, cx, Y.tok - 120, spec.name, 'title-main');
    text(this.title, cx, Y.tok - 84, spec.sub, 'title-sub');
    const memory = this.memory = layer('cache');
    const poster = layer('poster');
    const curves = layer('threads');
    const out = this.outputLayer = layer('outputs');
    const tokens = this.tokenLayer = layer('tokens');
    this.lens = layer('compressor');
    this.floats = layer('floaters');

    const vec = (parent, role, info, size = spec.dh) => {
      const v = new Vec(parent, { d: size, role });
      if (info) this._bind(v.g, info);
      else if (parent !== this.lens) v.g.style.pointerEvents = 'none';
      return v;
    };
    const cached = (parent, role, info, size) => {
      const v = vec(parent, role, info, size);
      v.flag('cached', true);
      return v;
    };
    this.O = steps.map((s, i) => {
      const v = cached(out, 'o', { kind: 'o', i });
      v.pos(this.colX(i), Y.out);
      v.set(s.o);
      return v;
    });
    this.outLabel = text(out, this.colX(0) - 27, Y.out + 60, 'output', 'row-label', 'end');
    this.tokens = steps.map((s, i) => {
      const v = vec(tokens, 'x', { kind: 'x', i });
      v.pos(this.colX(i), Y.tok);
      v.set(s.x);
      text(v.g, 8, Y.word - Y.tok, s.word, 'word');
      text(v.g, 8, Y.word - Y.tok + 16, i + 1);
      v.g.style.cursor = 'pointer';
      v.g.addEventListener('click', () => this.onPick(i));
      return v;
    });

    // Keep the two recent slots in the same place for both methods. The small
    // index keys sit directly under their corresponding compressed vectors.
    const slots = Math.max(2, steps.at(-1).blocks.length);
    const left = this.left = cx - (wide ? 432 : 362);
    const right = cx + (wide ? 80 : 56);
    const win = right + 46;
    this.gutter = right + 23;
    const end = cx + (wide ? 326 : 282);
    const box = (x, y, width, height) => {
      const rect = el('rect', { x, y, width, height, rx: 14, class: 'cache-box' }, memory);
      this._bind(rect, { kind: 'box' });
      return rect;
    };
    this.box = box(left, 218, right - left, 203);
    this.windowBox = box(win, 218, end - win, 203);
    const label = (x, y, str, kind = 'box', anchor = 'middle') => {
      const n = text(memory, x, y, str, 'row-label box-name', anchor);
      this._bind(n, { kind });
      return n;
    };
    const lx = left + 100;
    label(lx - 9, 297, 'key = value', 'shared', 'end');
    label(lx, 404, 'tokens', 'box', 'end');
    this.row = label(lx, Y.lane, '', 'weights', 'end');
    this.boxLabel = label((left + right) / 2, 445, this.csa
      ? 'summaries (one per pair here, with overlap)' : 'summaries (one per group of three here)');
    this.windowLabel = label((win + end) / 2, 445, 'recent window (last two)', 'window');
    if (this.csa) {
      box(left, 461, right - left, 86);
      label(lx, 495, 'index keys', 'index', 'end');
      this.rankLabel = label(lx, 534, 'rank score', 'index', 'end');
    }

    this.sinkX = end + (wide ? 66 : 55);
    this.sink = el('g', {}, memory);
    this._bind(this.sink, { kind: 'sink' });
    text(this.sink, this.sinkX, 296, 'sink', 'word');
    text(this.sink, this.sinkX, 317, 'no value');
    this.sinkWeight = text(this.sink, this.sinkX, Y.lane, '', 'wlabel score');

    const gap = (right - lx - 18) / slots;
    this.bankX = (i) => lx + 16 + (i + 0.5) * gap;
    this.winX = (i) => win + 10 + (i + 0.5) * (end - win - 10) / 2;
    const entry = (info, x) => {
      const v = cached(memory, 'k', info);
      v.pos(x - 8, Y.kv);
      const number = text(memory, x, 404, '', 'word');
      this._bind(number, info);
      const w = text(memory, x, Y.lane, '', 'wlabel');
      this._bind(w, { ...info, kind: 'weight' });
      const thread = el('path', { class: 'thread', fill: 'none', stroke: WEIGHT, 'stroke-linecap': 'round', pathLength: 1 }, curves);
      this._bind(thread, { ...info, kind: 'weight' });
      const flyer = cached(this.floats, 'v');
      return { x, v, number, w, thread, flyer };
    };
    this.bank = Array.from({ length: slots }, (_, j) => {
      const e = entry({ kind: 'summary', j }, this.bankX(j));
      const block = steps.at(-1).blocks[j];
      if (block) e.number.textContent = range(block);
      if (this.csa) {
        e.key = cached(memory, 'c', { kind: 'index', j }, spec.indexDim);
        e.key.pos(e.x - 8, 472);
        e.rank = text(memory, e.x, 534, '', 'wlabel score');
        this._bind(e.rank, { kind: 'index', j });
      }
      return e;
    });
    this.local = steps.map((s, i) => {
      const e = entry({ kind: 'local', i }, this.winX(0));
      e.v.set(s.kv);
      e.number.textContent = i + 1;
      return e;
    });
    this.note = text(memory, (win + end) / 2, 498, '', 'word');
    this.detail = text(memory, (win + end) / 2, 522, '');
    this._bind(this.note, { kind: 'rule' });
    this._bind(this.detail, { kind: 'rule' });

    this.fq = vec(this.floats, 'q', { kind: 'q' });
    this.fk = vec(this.floats, 'k', { kind: 'fk' });
    this.fk.letter.textContent = 'kv';
    this.fc = vec(this.floats, 'c', { kind: 'fc' });
    this.split = [this.fc, this.fq, this.fk];
    this.splitKeys = ['c', 'q', 'kv'];
    this.splitOff = [-50, 0, 50];
    this.morph = true;
    this._buildPoster(poster, spec);
    this.trails[2].letter.textContent = 'kv';
    this.trails.forEach((v, j) => {
      v.g.style.pointerEvents = '';
      this._bind(v.g, { kind: ['fc', 'q', 'fk'][j] });
    });
    this.indexQueries = Array.from({ length: spec.indexHeads ?? 0 }, (_, h) => {
      const v = vec(this.floats, 'q', { kind: 'index' }, spec.indexDim);
      v.letter.textContent = 'q' + ['₁', '₂'][h];
      return v;
    });
    this.indexMath = text(this.floats, 0, 654, '', 'word');
    this._bind(this.indexMath, { kind: 'index' });
    this.balance = text(this.floats, cx, 627, '', 'word');
    this._bind(this.balance, { kind: 'sink' });
    this._buildLens(cached);
    const list = [{ id: 'intro', t: 0, dur: 4800 }];
    steps.forEach((s, t) => {
      const pace = t < 2 || t === this.T - 1 ? 1 : 0.72;
      const ms = {
        focus: 2400, project: 4000, append: 4300,
        compress: s.write ? 12500 : 3600, index: 2300 + 1250 * s.blocks.length,
        select: 3400, score: 1850 + 1150 * s.read.length, softmax: 3600, mix: 5300,
      };
      for (const id of this.beats) {
        if ((id === 'index' && !s.blocks.length) || (id === 'select' && s.blocks.length <= spec.topK)) continue;
        const firstWrite = s.write && (s.write.id === 0 || this.csa && s.write.id === 1);
        list.push({ id, t, dur: ms[id] * (firstWrite && id === 'compress' ? 1 : pace) });
      }
    });
    list.push({ id: 'outro', t: this.T - 1, dur: 5500 });
    this.tl = buildTimeline(list);
    return this.tl;
  }

  _bind(node, info) {
    node.addEventListener('mouseenter', (e) => this._hover(info, e));
    node.addEventListener('mousemove', (e) => this._hover(info, e, true));
    node.addEventListener('mouseleave', () => this._unhover(info));
  }

  // Rows of projected token vectors collapse into one summary. The example
  // follows one coordinate, then another, to show that the shares change.
  _buildLens(cached) {
    const g = this.lens;
    this._bind(g, { kind: 'pool' });
    this.poolLabel = text(g, 0, 0, '', 'word');
    this.poolInputs = Array.from({ length: this.spec.stride * (this.csa ? 2 : 1) }, () => {
      const v = cached(g, 'c');
      const name = text(g, 0, 0, '', 'word', 'end');
      const share = text(g, 0, 0, '', 'wlabel score');
      const amount = text(g, 0, 0, '', 'wlabel score');
      const bar = el('rect', { width: 0, height: 6, rx: 3, fill: '#8597a2' }, g);
      const moving = el('rect', { width: 15, height: 15, rx: 3 }, g);
      return { v, name, share, amount, bar, moving };
    });
    this.pooled = cached(g, 'k');
    this.poolEnd = text(g, 0, 0, '', 'word', 'end');
    this.poolStatus = text(g, 0, 0, '', 'wlabel score');
    this.poolSum = text(g, 0, 0, '', 'word');
    this.focusCell = el('rect', { width: 21, rx: 5, stroke: '#484850', fill: 'none', 'stroke-width': 1.35 }, g);
    // Contributions move above the other source rows and the destination.
    this.poolInputs.forEach(({ moving }) => g.appendChild(moving));
  }

  _lens(t, p, poster = false) {
    const s = this.steps[t];
    const block = s.write;
    const parts = block?.parts ?? s.pending.map((i) => ({ t: i, c: this.steps[i].c }));
    const count = block ? parts.length : this.spec.stride;
    // In playback choose the side away from q. The overview is always the last
    // token, and the little table stays to the left of all three projections.
    const x = !poster && this.colX(t) < this.W / 2 ? this.W / 2 + 122 : this.left + 86;
    const y = 587 + (4 - count) * 10;
    if (!poster && block) {
      const zoom = span(p, 0.1, 0.31) * (1 - span(p, 0.68, 0.88));
      this.camera.set(lerpCam(this.camOverview(), { cx: x + 65, cy: 647, s: 1.7 }, zoom));
      // Hide the surrounding rows before the camera can crop the active
      // token. Restore them as the summary flies back into its bank slot.
      const backdrop = 1 - span(p, 0.06, 0.14) * (1 - span(p, 0.85, 0.91));
      show(this.memory, backdrop);
      show(this.tokenLayer, backdrop);
      show(this.outputLayer, backdrop);
      this.fq.fade(backdrop);
    }
    const summaryY = y + count * 23 + 11;
    const at = (node, xx, yy, value) => {
      node.setAttribute('x', xx);
      node.setAttribute('y', yy);
      if (value != null) node.textContent = value;
    };
    const arrive = span(p, 0.04, 0.28);
    const fill = span(p, 0.63, 0.74);
    const normalize = span(p, 0.73, 0.78);
    const deposit = poster || !block ? 0 : span(p, 0.78, 0.94);
    const col = !poster && p >= 0.47 ? 1 : 0;
    const progress = span(p, col ? 0.48 : 0.28, col ? 0.55 : 0.36);
    const sweep = poster ? 0 : span(p, 0.44, 0.48);
    const highlight = poster ? 1 : arrive * (1 - fill);
    const title = !block ? 'next group (' + parts.length + ' of ' + count + ')'
      : poster ? 'compression shares for cell 1'
      : p < 0.63 ? 'weighted sum for cell ' + (col + 1)
      : p < 0.73 ? 'combine the other cells' : 'normalize the summary';
    at(this.poolLabel, x + 55, y - 14, title);
    show(this.poolLabel, arrive);
    this.lensY = y + (parts.length - 1) * 23 + 8;
    this.poolInputs.forEach(({ v, name, share, amount, bar, moving }, i) => {
      const part = parts[i], yy = y + i * 23;
      const a = part ? span(p, 0.02 + i * 0.018, 0.21 + i * 0.018) : 1;
      v.show(i < count);
      show(name, part ? a : 0);
      show(bar, 0);
      show(amount, 0);
      show(share, 0);
      show(moving, 0);
      if (i >= count) return;
      if (!part) {
        v.turn(-90);
        v.pos(x, yy);
        v.set(null);
        v.fade(0.6 * arrive);
        return;
      }
      const latest = part.t === t;
      const start = latest ? this._splitPos(t, 0) : { x: this.colX(part.t), y: this.Y.tok };
      v.set(latest ? part.c : lerpArr(this.steps[part.t].x, part.c, a));
      v.turn(-90 * a);
      v.pos(lerp(start.x, x, a), lerp(start.y, yy, a));
      v.fade(1);
      at(name, x - 16, yy + 13, (part.previous ? 'reuse ' : 'token ') + (part.t + 1));
      if (!block) return;
      const weight = block.shares[col][i];
      at(share, x + 145, yy + 13, fmtPct(weight));
      show(share, highlight);
      if (poster) {
        at(bar, x + 170, yy + 5);
        bar.setAttribute('width', 55 * weight);
        show(bar, highlight);
      } else {
        at(amount, x + 192, yy + 13, '× ' + score(part.c[col]));
        show(amount, highlight);
      }
      if (!poster && progress > 0 && progress < 1) {
        moving.setAttribute('fill', rgb(valueRGB(part.c[col])));
        at(moving, x + 19 * col, lerp(yy, summaryY, progress));
        show(moving, Math.sqrt(weight));
      }
    });
    this.pooled.show(!!block);
    show(this.poolSum, 0);
    show(this.poolEnd, block ? arrive * (1 - deposit) : 0);
    show(this.poolStatus, block && poster ? 1 : 0);
    show(this.focusCell, block ? highlight : 0);
    if (!block) return;
    at(this.focusCell, x - 2.5 + 19 * sweep, y - 4);
    this.focusCell.setAttribute('height', summaryY - y + 24);
    at(this.poolEnd, x - 16, summaryY + 13, 'summary');
    at(this.poolStatus, x + 145, summaryY + 13, range(block));
    if (!poster) {
      at(this.poolSum, x + 166, summaryY + 13, 'sum ≈ ' + score(block.sum[col]));
      show(this.poolSum, highlight * span(progress, 0.5, 1));
    }
    const v = this.pooled;
    v.set(lerpArr(block.sum, block.kv, normalize));
    v.turn(-90 * (1 - deposit));
    v.pos(lerp(x, this.bankX(block.id) - 8, deposit), lerp(summaryY, this.Y.kv, deposit));
    // Match the bank's fade-in in apply_compress. Easing the already
    // eased position a second time left both vectors briefly invisible.
    v.fade(poster ? 1 : arrive * (1 - span(p, 0.90, 0.94)));
    v.cells.forEach((cell, i) => {
      const start = i < 2 ? 0.32 + 0.19 * i : 0.63 + 0.02 * (i - 2);
      cell.style.fillOpacity = poster ? 1 : span(p, start, start + 0.04);
    });
  }

  _entry(item) {
    return item.id == null ? this.local[item.t] : this.bank[item.id];
  }

  _moveLocal(i, slot) {
    const e = this.local[i];
    e.x = this.winX(slot);
    e.v.pos(e.x - 8, this.Y.kv);
    e.number.setAttribute('x', e.x);
    e.w.setAttribute('x', e.x);
  }

  _labelValue(node, value, weighted, a = 1) {
    node.setAttribute('class', weighted ? 'wlabel weight' : 'wlabel score');
    node.textContent = weighted ? fmtPct(value) : score(value);
    show(node, a);
  }

  _thread(e, t, w, progress, opacity = 1) {
    const a = e.v.top();
    const x = this.colX(t) + 8, y = this.Y.out + this.ho + 8;
    const h = (a.y - y) * 0.52;
    const path = e.thread;
    path.setAttribute('d', 'M' + a.x + ' ' + a.y + ' C' + [a.x, a.y-h, x, y+h, x, y].join(' '));
    path.setAttribute('stroke-width', 1 + 9 * w);
    path.style.strokeDasharray = 1;
    path.style.strokeDashoffset = 1 - progress;
    show(path, progress ? (0.25 + 0.75 * Math.min(1, w * 2.5)) * opacity : 0);
  }

  _note(line1, line2, a = 1) {
    this.note.textContent = line1;
    this.detail.textContent = line2;
    show(this.note, a);
    show(this.detail, a);
  }

  _readNote(s, b, opacity = 1) {
    const n = s.blocks.length;
    if (!n) this._note('window only', 'no complete group yet', opacity);
    else if (this.csa && b < this.BI.select) {
      this._note(n === 1 ? 'one summary' : 'rank ' + n + ' summaries', 'the window bypasses ranking', opacity);
    } else {
      const read = n === 1 ? 'read one summary' : this.csa ? 'top 1 of ' + n + ' summaries'
        : (n === 2 ? 'read both' : 'read all ' + n) + ' summaries';
      this._note(read, 'plus the recent window', opacity);
    }
  }

  _selection(s, a = 1) {
    if (!s.index) return;
    s.blocks.forEach(({ id }) => {
      const picked = s.index.selected.includes(id), e = this.bank[id];
      e.v.fade(picked ? 1 : 1 - 0.77 * a);
      e.key.fade(picked ? 1 : 1 - 0.55 * a);
      e.rank.style.opacity = picked ? 1 : 1 - 0.48 * a;
      e.rank.style.fontWeight = picked && a > 0.5 ? 700 : 400;
    });
  }

  _read(s, weighted, opacity = 1) {
    show(this.row, opacity);
    this.row.textContent = weighted ? 'weight' : 'score';
    s.read.forEach((item, i) => {
      const e = this._entry(item);
      this._labelValue(e.w, weighted ? s.w[0][i] : s.scores[0][i], weighted, opacity);
    });
    show(this.sink, opacity);
    this._labelValue(this.sinkWeight, weighted ? s.sink.weight : s.sink.score, weighted);
  }

  renderState(t, b) {
    this.frameT = t;
    const s = this.steps[t], BI = this.BI;
    const n = b >= BI.append ? t + 1 : t;
    const blocks = b >= BI.compress ? s.blocks : this.steps[t - 1]?.blocks ?? [];
    this.activeBlocks = blocks.length;
    // The chart advances at the end of the write. A boundary token still
    // needs to deposit its summary after updating the local window.
    this.memN = s.write && b === BI.append ? t : n;
    this.poster.style.display = 'none';
    this.camera.set(this.camFor(t, b));
    show(this.title, b < 0 ? 1 : 0);
    show(this.tokenLayer, 1);
    show(this.outputLayer, 1);
    this.tokens.forEach((v, i) => {
      v.pos(this.colX(i), this.Y.tok);
      v.fade(b < 0 || i <= t ? 1 : 0.22);
      v.flag('current', b >= 0 && i === t);
      v.flag('hl', i === this.hoverCol);
      const o = this.O[i];
      o.show(i < t || i === t && b >= BI.mix);
      o.flag('current', i === t && b >= BI.mix);
      o.flag('hl', i === this.hoverCol);
      o.fade(1);
    });
    show(this.outLabel, t > 0 || b >= BI.mix ? 1 : 0);
    this.split.forEach((v, j) => {
      v.set(s[this.splitKeys[j]]);
      v.fade(1);
      v.tint(1);
      v.scale(1);
      const pos = this._splitPos(t, j);
      v.pos(pos.x, pos.y);
      v.show(b === BI.project);
    });
    this.indexQueries.forEach((v) => v.show(false));
    show(this.indexMath, 0);
    show(this.boxLabel, 1);
    show(this.windowLabel, 1);
    show(this.balance, 0);
    show(this.memory, n ? 1 : 0);
    show(this.lens, 0);
    show(this.sink, 0);
    show(this.row, 0);
    this._note('', '', 0);
    const indexed = this.csa && b >= BI.index && blocks.length > 0;
    if (this.csa) show(this.rankLabel, indexed ? 1 : 0);
    this.bank.forEach((e, j) => {
      const block = blocks[j];
      e.v.set(block?.kv);
      e.v.show(j <= blocks.length);
      e.v.fade(block ? 1 : 0.55);
      show(e.number, block ? 1 : 0);
      if (e.key) {
        e.key.flag('hl', false);
        e.key.set(block?.index.kv);
        e.key.show(j <= blocks.length);
        e.key.fade(block ? 1 : 0.55);
        e.rank.style.fontWeight = 400;
        if (block && indexed) this._labelValue(e.rank, s.index.scores[j], false);
        else show(e.rank, 0);
      }
    });
    this.local.forEach((e, i) => {
      const slot = i - Math.max(n - this.spec.window, 0);
      this._moveLocal(i, slot);
      const visible = slot >= 0 && i < n;
      e.v.show(visible);
      e.v.fade(1);
      show(e.number, visible ? 1 : 0);
    });
    for (const e of [...this.local, ...this.bank]) {
      e.v.flag('hl', false);
      e.flyer.show(false);
      show(e.thread, 0);
      show(e.w, 0);
    }
    if (b >= BI.append && b < BI.mix) this.fq.show(true);
    if (b === BI.append) this.fc.show(true);
    if (b >= BI.compress) {
      this.fq.pos(this.gutter - 8, this.Y.kv);
      this._readNote(s, b);
    }
    if (this.csa && b >= BI.select) this._selection(s);
    if (b >= BI.score) {
      this._read(s, b >= BI.softmax);
      this.fq.pos(this.local[t].x - 42, this.Y.kv);
    }
    if (b >= BI.mix) s.read.forEach((item, i) => this._thread(this._entry(item), t, s.w[0][i], 1));
  }

  posterToken() { return this.T - 1; }

  camOverview() {
    return { cx: this.W / 2, cy: 456, s: 0.97 };
  }

  camFocus(t) {
    // Once a history exists, keep both the summary bank and window in view.
    // The compressor has a separate close-up for the detailed arithmetic.
    return t ? this.camOverview() : this.camTokenRow();
  }

  camIntro() {
    const w = Math.max(660, this.pitch * this.T);
    return { cx: this.W / 2, cy: 720, s: Math.min(1.7, this.W / (w + 45)) };
  }

  drawOverview(t = this.posterToken(), cam = null) {
    this.cur = { id: 'overview', t };
    this.inspecting = null;
    this.renderState(t, this.LAST);
    this.camera.set(cam ?? this.camPoster());
    this.poster.style.display = '';
    this.fq.show(true);
    const s = this.steps[t];
    show(this.lens, 1);
    this._lens(t, 1, true);
    this.fq.pos(this.gutter - 8, this.Y.kv);
    this.trails.forEach((v, j) => {
      const pos = this._splitPos(t, j);
      v.set(s[this.splitKeys[j]]);
      v.pos(pos.x, pos.y);
      v.fade(0.65);
      const x = pos.x + 8, y = pos.y - 35;
      this._flow(this.flowUp[j], { x: this.colX(t) + 8, y: this.Y.tok - 6 }, { x, y: pos.y + v.h + 6 });
      // Come up through the gaps beside the window, clear of its labels.
      const arrow = this.flowTo[j];
      if (j === 0) {
        const dest = this.left + (s.write ? 319 : 211);
        arrow.setAttribute('d', 'M' + (x - 18) + ' 646 C' + (x - 44) + ' 646 ' + (dest + 35) + ' ' + this.lensY + ' ' + dest + ' ' + this.lensY);
      } else {
        const edge = j === 1 ? this.gutter : this.sinkX - 36;
        const end = j === 1 ? 'V359' : 'V341 Q' + edge + ' 319 ' + (edge-22) + ' 319 H' + (this.local[t].x + 19);
        arrow.setAttribute('d', 'M' + x + ' ' + y + ' C' + x + ' 545 ' + edge + ' 568 ' + edge + ' 540 ' + end);
      }
    });
    return { caption: '', captionOpacity: 0 };
  }

  caption(id, t) {
    const s = this.steps[t], n = s.blocks.length;
    switch (id) {
      case 'intro': return this.csa ? 'A small index helps each query choose among overlapping summaries.'
        : 'Each query reads every completed summary and the latest tokens.';
      case 'focus': return t ? 'Next comes “' + s.word + '”' : 'Tokens arrive one at a time.';
      case 'project': return t ? 'Project the next token' : 'Each token makes a compression input, a query and one shared key and value.';
      case 'append': return !t ? 'The window keeps the two latest tokens in full detail.'
        : t < 2 ? 'Fill the second window slot' : 'Slide the window one step';
      case 'compress':
        if (!s.write) return 'Wait for the rest of the ' + (this.csa ? 'pair' : 'group') + '. Only complete groups add a summary.';
        if (!this.csa) return `Combine tokens ${range(s.write)}. Each cell gets its own mix.`;
        return n === 1 ? 'Compress the first pair. Each cell gets its own mix.'
          : `Project tokens ${t - 2}–${t - 1} again and mix them with tokens ${t}–${t + 1}.`;
      case 'index': return n ? 'Two small queries score the index key of each summary.' : '';
      case 'select': return n > 1 ? `The summary for tokens ${range(s.read[0])} ranks first. Keep it for this read.` : '';
      case 'score':
        if (!n) return 'With no summaries yet, the query scores just the window.';
        if (this.csa) return `Score the chosen summary alongside tokens ${t} and ${t + 1}.`;
        if (n === 1) return `Score the first summary alongside tokens ${t} and ${t + 1}.`;
        return `Score ${n === 2 ? 'both' : 'all ' + n} summaries alongside tokens ${t} and ${t + 1}.`;
      case 'softmax': return !t ? 'Softmax gives some weight to a sink that returns nothing.'
        : 'One softmax includes the sink';
      case 'mix': return t ? 'Mix the weighted values' : 'The same vector that served as the key now supplies the value.';
      case 'outro': return !n ? 'Until a group is complete, the recent window supplies every value.' : this.csa ? 'The bank keeps growing. Each query reads one summary here, plus the recent window.'
        : 'Larger groups make fewer summaries, so each query can read them all.';
    }
  }

  _closeRead(t, a) {
    const s = this.steps[t];
    this._read(s, true, 1 - a);
    s.read.forEach((e, i) => this._thread(this._entry(e), t, s.w[0][i], 1, 1 - a));
    show(this.note, 1 - a);
    show(this.detail, 1 - a);
    if (this.csa && s.blocks.length) {
      this._selection(s, 1 - a);
      show(this.rankLabel, 1 - a);
      s.blocks.forEach(({ id }) => {
        const rank = this.bank[id].rank;
        rank.style.opacity *= 1 - a;
      });
    }
  }

  apply_append(t, p) {
    const Y = this.Y;
    this.camera.set(lerpCam(this.camFocus(t), this.camOverview(), span(p, 0, 0.5)));
    show(this.memory, t ? 1 : span(p, 0.18, 0.45));
    const shift = span(p, 0.28, 0.55);
    const passing = span(p, 0.36, 0.53) * (1 - span(p, 0.72, 0.86));
    show(this.windowLabel, 1 - passing);
    show(this.boxLabel, 1 - passing);
    if (t >= 2) {
      const old = this.local[t - 2];
      old.v.fade(1 - shift);
      show(old.number, 1 - shift);
      this._moveLocal(t - 2, -0.36 * shift);
      this._moveLocal(t - 1, 1 - shift);
    }
    const target = this.local[t];
    this._moveLocal(t, Math.min(1, t));
    const move = span(p, 0.36, 0.81);
    const settle = span(p, 0.81, 0.91);
    const sp = this._splitPos(t, 2);
    this.fk.pos(lerp(sp.x, target.x - 8, move), lerp(sp.y, Y.kv, move));
    this.fk.fade(1 - settle);
    target.v.show(true);
    target.v.fade(settle);
    show(target.number, settle);
    if (!this.steps[t].write && settle === 1) this.memN = t + 1;
  }

  apply_compress(t, p) {
    const s = this.steps[t], block = s.write;
    this.fc.show(false);
    const sp = this._splitPos(t, 1);
    const rise = span(p, 0.02, 0.24);
    this.fq.pos(lerp(sp.x, this.gutter - 8, rise), lerp(sp.y, this.Y.kv, rise));
    const leave = span(p, block ? 0.94 : 0.8, 1);
    show(this.lens, 1 - leave);
    this._lens(t, p);
    this._readNote(s, this.BI.compress, leave);
    if (block) {
      const transfer = span(p, 0.76, 0.83) * (1 - span(p, 0.9, 0.96));
      show(this.boxLabel, 1 - transfer);
      for (const { id } of s.blocks.slice(0, -1)) show(this.bank[id].number, 1 - transfer);
      const e = this.bank[block.id];
      const done = span(p, 0.90, 0.94);
      if (done > 0) {
        this.activeBlocks = s.blocks.length;
        this.memN = t + 1;
        e.v.set(block.kv);
        e.v.fade(done);
        show(e.number, done);
        if (e.key) {
          e.key.set(block.index.kv);
          e.key.fade(done);
        }
        const next = this.bank[block.id + 1];
        if (next) {
          next.v.show(true);
          next.v.fade(0.55 * done);
          if (next.key) {
            next.key.show(true);
            next.key.fade(0.55 * done);
          }
        }
      }
    }
  }

  apply_index(t, p) {
    const s = this.steps[t], n = s.blocks.length;
    if (!n) return;
    const slide = 0.64 / n;
    const active = clamp(Math.floor((p - 0.19) / slide), 0, n - 1);
    const local = clamp((p - 0.19 - active * slide) / slide, 0, 1);
    const x = lerp(this.bankX(Math.max(0, active - 1)), this.bankX(active), span(local, 0, 0.35));
    const rise = span(p, 0, 0.19), fade = 1 - span(p, 0.85, 0.98);
    this.indexQueries.forEach((v, h) => {
      v.show(true);
      v.set(s.index.heads[h]);
      v.pos(lerp(this.colX(t), x - 8 + (h - 0.5) * 38, rise), lerp(this.Y.tok, 588, rise));
      v.fade(rise * fade);
    });
    const terms = s.index.terms[active];
    this.indexMath.setAttribute('x', x);
    const operation = terms[1] < 0 ? ' − ' : ' + ';
    this.indexMath.textContent = score(terms[0]) + operation + score(Math.abs(terms[1])) + ' ≈ ' + score(s.index.scores[active]);
    show(this.indexMath, span(local, 0.32, 0.48) * fade * (active < n - 1 ? 1 - span(local, 0.88, 1) : 1));
    show(this.rankLabel, rise);
    s.blocks.forEach(({ id }) => {
      const e = this.bank[id];
      e.key.flag('hl', active === id && local > 0.25 && local < 0.94);
      this._labelValue(e.rank, s.index.scores[id], false, id < active ? 1 : id > active ? 0 : span(local, 0.41, 0.62));
    });
  }

  apply_select(t, p) {
    const s = this.steps[t], n = s.blocks.length;
    if (n <= this.spec.topK) return;
    const win = this.bank[s.index.selected[0]];
    this._selection(s, span(p, 0.24, 0.71));
    win.key.flag('hl', p > 0.11 && p < 0.6);
    win.v.flag('hl', p > 0.43 && p < 0.9);
    if (p > 0.3) this._readNote(s, this.BI.select, span(p, 0.3, 0.57));
    else this._readNote(s, this.BI.index, 1 - span(p, 0, 0.3));
  }

  apply_score(t, p) {
    const s = this.steps[t], n = s.read.length;
    const step = 0.68 / n;
    const i = clamp(Math.floor((p - 0.17) / step), 0, n - 1);
    const phase = clamp((p - 0.17 - i * step) / step, 0, 1);
    const position = (j) => this._entry(s.read[j]).x - 42;
    const x = i ? lerp(position(i - 1), position(i), span(phase, 0, 0.4))
      : lerp(this.gutter - 8, position(0), span(p, 0, 0.17));
    this.fq.pos(x, this.Y.kv);
    this._entry(s.read[i]).v.flag('hl', phase > 0.24 && phase < 0.94);
    this.row.textContent = 'score';
    show(this.row, span(p, 0.17, 0.28));
    s.read.forEach((item, j) => {
      const a = i > j ? 1 : i < j ? 0 : span(phase, 0.37, 0.62);
      this._labelValue(this._entry(item).w, s.scores[0][j], false, a);
    });
    show(this.sink, span(p, 0.84, 0.97));
    this._labelValue(this.sinkWeight, s.sink.score, false);
  }

  apply_softmax(t, p) {
    const s = this.steps[t];
    if (p < 0.33) this._read(s, false, 1 - span(p, 0.12, 0.33));
    else this._read(s, true, span(p, 0.33, 0.63));
    this.balance.textContent = fmtPct(1 - s.sink.weight) + ' to values, ' + fmtPct(s.sink.weight) + ' to the sink';
    show(this.balance, span(p, 0.42, 0.6) * (1 - span(p, 0.87, 1)));
  }

  apply_mix(t, p) {
    const s = this.steps[t];
    this.fq.fade(1 - span(p, 0, 0.15));
    this.fq.show(p < 0.15);
    const settle = span(p, 0.78, 0.95);
    s.read.forEach((item, i) => {
      const e = this._entry(item), delay = i * 0.15 / s.read.length;
      this._thread(e, t, s.w[0][i], span(p, 0.07 + delay, 0.38 + delay));
      const u = span(p, 0.35 + delay, 0.78 + delay);
      const look = this._vLook(s.w[0], i);
      const f = e.flyer;
      f.show(u > 0 && settle < 1);
      f.set(item.kv);
      f.scale(look.s * lerp(1, 0.56, u));
      f.fade(look.o * (1 - settle));
      // The control points in _thread have the same x positions as the ends.
      const x = lerp(e.x - 8, this.colX(t), u * u * (3 - 2 * u));
      const y = lerp(this.Y.kv, this.Y.out, u);
      f.pos(x, y);
    });
    this.O[t].show(settle > 0);
    this.O[t].flag('current', settle > 0);
    this.O[t].fade(settle);
    show(this.outLabel, t ? 1 : settle);
  }

  _highlightColumn(i, on) {
    if (i == null) return;
    for (const v of [this.O[i], this.tokens[i], this.local[i].v]) v.flag('hl', on);
  }

  _inspect(i) {
    const camera = this.camera.state;
    this.inspecting = i;
    this.renderState(i, this.LAST);
    this.camera.set(camera);
  }

  describe({ kind, i, j }) {
    const t = this.inspecting ?? this.frameT;
    const s = this.steps[t];
    const word = (n) => quote(this.steps[n].word);
    const block = j < this.activeBlocks ? s.blocks[j] : null;
    const item = j == null ? s.recent.find((e) => e.t === i) : block;
    switch (kind) {
      case 'x': return super.describe({ kind, i });
      case 'o': {
        const step = this.steps[i];
        return {
          title: 'Output for ' + word(i),
          html: 'Each vector contributes its own weight times its value. The sink absorbs ' +
            fmtPct(step.sink.weight) + ' without contributing a value. This shows one head before output projection.',
        };
      }
      case 'q': return {
        title: 'Query of ' + word(t),
        html: 'Two learned projections pass the token through a three-number intermediate vector to make the query q. ' +
          (this.csa ? 'The indexer shares that intermediate vector. ' : '') +
          'The main query is normalized before it scores the entries.',
      };
      case 'shared':
      case 'fk':
      case 'local': return {
        title: kind === 'shared' ? 'One vector has two jobs' : 'Key and value of ' + word(i ?? t),
        html: 'The query scores this vector as a key. The same vector supplies the value to mix into the output. ' +
          'Each recent entry is projected and normalized directly from one token.',
      };
      case 'window': return {
        title: 'A sliding window',
        html: 'Keep the two latest tokens individually, including the current one. A token can appear both here and in a summary. DeepSeek-V4 uses a window of 128 tokens.',
      };
      case 'box': {
        const n = this.memN;
        const workspace = this.steps[n - 1]?.workspace ?? 0;
        const size = this.csa ? 'six numbers and a two-number index key' : 'six numbers';
        return {
          title: 'Attention cache after ' + n + (n === 1 ? ' token' : ' tokens'),
          html: 'Each summary adds ' + size + '. The window holds up to two six-number vectors. ' +
            'The chart counts ' + compressedMemory(this.spec, n) + ' cached numbers. ' +
            'The compressor separately retains ' + workspace + ' input numbers to finish its next group.',
          chart: true,
        };
      }
      case 'index':
        if (block) return {
          title: 'Index key for tokens ' + range(block),
          html: 'A separate compressor builds this two-number key from the same inputs. Each small query scores it by a dot product clipped at zero. Two signed, token-dependent coefficients mix the results into a ranking score.',
        };
        return {
          title: 'Lightning indexer',
          html: 'A second compressor makes one short key per summary. Two small queries compare against every key. Only the top-ranked summary enters the main read here. Ties go to the earlier entry.',
        };
      case 'summary':
        if (!block) return { title: 'Next summary', html: 'This slot waits for a complete group of tokens.' };
        return {
          title: 'Summary of tokens ' + range(block),
          html: 'Inputs from ' + block.parts.map((p) => word(p.t)).join(', ') + ' are combined separately for each cell. The result is normalized. ' +
            (this.csa ? 'Each query can choose a different summary. Unselected entries stay cached.' : 'Every later query can read this entry.'),
        };
      case 'fc':
      case 'pool': return {
        title: kind === 'pool' ? 'How a summary forms' : 'Compression input for ' + word(t),
        html: 'For each cell, a learned projection of each token plus a position bias gives a score. Softmax across tokens gives their shares. Mix that cell across the projected inputs, then normalize the whole vector. ' +
          (this.csa ? 'After the first pair, the previous pair enters again through separate projections.' : 'Each token belongs to just one group.'),
      };
      case 'rule': return {
        title: this.csa ? 'Overlapping summaries' : 'Non-overlapping summaries',
        html: this.csa
          ? 'Here the compressor writes every two tokens and the indexer selects one summary. DeepSeek-V4 writes every four tokens. Flash selects up to 512 summaries and Pro up to 1,024. Its recent window also joins the read.'
          : 'Here each group of three tokens contributes one summary. DeepSeek-V4 uses groups of 128. All complete summaries and the recent window join the read.',
      };
      case 'sink': return {
        title: 'Attention sink',
        html: 'An extra learned score participates in the same softmax. Its value is zero, so it can reduce the total contribution from the cache.',
      };
      case 'weight': {
        const k = s.read.indexOf(item);
        if (k < 0) break;
        const name = block ? 'tokens ' + range(block) : word(i);
        const weighted = this._entry(item).w.getAttribute('class') === 'wlabel weight';
        return {
          title: (weighted ? 'Weight on ' : 'Score for ') + name,
          html: 'The query and this key each have six numbers. Their dot product divided by √6 gives a score of ' + score(s.scores[0][k]) + '.' +
            (weighted ? ' Softmax gives this value ' + fmtPct(s.w[0][k]) + ' of the total weight.' : ''),
        };
      }
      case 'weights': return {
        title: 'One softmax',
        html: 'The query scores each attended vector by its dot product divided by the square root of the vector length. One softmax covers the window, the summaries used in this read and the sink.',
      };
    }
    return { title: '' };
  }
}
