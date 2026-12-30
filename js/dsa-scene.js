// The MLA drawing stays in place. An additional index key sits under each
// cached latent. The two index heads choose a shared shortlist BEFORE the
// four full heads rebuild anything. The slot positions never get reordered.
import { Scene, fmtPct } from './scene.js';
import { Vec, el, lerpCam } from './svg.js';
import { buildTimeline, span } from './timeline.js';
import { clamp, lerp } from './math.js';
import { dsaMemory } from './dsa-model.js';

const fmt = n => n.toFixed(2).replace('-', '−');
const pct = n => fmtPct(n, 1);
const esc = s => s.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
const move = (v, a, b, e) => v.pos(lerp(a.x, b.x, e), lerp(a.y, b.y, e));
const label = (parent, x, y, text, cls = 'row-label', anchor = 'middle') => {
  const node = el('text', { x, y, class: cls, 'text-anchor': anchor }, parent);
  node.textContent = text;
  return node;
};

export class DsaScene extends Scene {
  load(steps, spec) {
    this.hoverCol = this.inspecting = null;
    super.load(steps, spec);
    this.beats.splice(this.beats.indexOf('expand'), 0, 'index', 'select');
    this.BI = Object.fromEntries(this.beats.map((id, i) => [id, i]));
    this.LAST = this.beats.length - 1;
    const list = [{ id: 'intro', dur: 3600, t: 0 }];
    steps.forEach((s, t) => {
      // The third token is the first genuine competition for two places.
      const explain = t === spec.topK;
      const pace = t === 0 ? 1 : explain || t === steps.length - 1 ? .83 : .52;
      const ms = { focus: 1850, project: 3600, append: 3100, index: 2750 + 830 * (t + 1),
        select: explain ? 4350 : 2750, expand: 2900, score: 1750 + 950 * s.selected.length,
        softmax: 2300, mix: 6400 };
      for (const id of this.beats) list.push({ id, t, dur: ms[id] * pace });
    });
    list.push({ id: 'outro', dur: 4800, t: steps.length - 1 });
    return this.tl = buildTimeline(list);
  }

  // Extend the base projections before it makes the overview copies.
  _buildPoster(layer, spec) {
    const Y = this.Y, x = this.colX(0) - 62;
    // Reserve a lane between the labels and the leftmost key for both queries.
    Object.values(this.labels).forEach(l => l.setAttribute('x', x));
    const hover = (node, kind, i) => {
      const info = { kind, i };
      node.addEventListener('mouseenter', e => this._hover(info, e));
      node.addEventListener('mousemove', e => this._hover(info, e, true));
      node.addEventListener('mouseleave', () => this._unhover(info));
    };
    this.fiq = new Vec(this.fq.g.parentNode, { d: spec.indexHeads * spec.indexDim, seg: spec.indexDim, role: 'q' });
    this.fik = new Vec(this.fq.g.parentNode, { d: spec.indexDim, role: 'k' });
    this.fiq.letter.textContent = 'qᵢ';
    this.fik.letter.textContent = 'kᵢ';
    hover(this.fiq.g, 'iq');
    hover(this.fik.g, 'fik');
    this.split.push(this.fiq, this.fik);
    this.splitKeys.push('iq', 'ik');
    this.splitOff = [-80, 78, -34, 26];
    for (let j = 0; j < 2; j++) this.xcopies.push(new Vec(this.fq.g.parentNode, { d: spec.H * spec.dh, role: 'x' }));
    Y.rank = Y.c + this.hc + 35;
    Y.ik = Y.rank + 25;
    const dy = Y.ik + this.fik.h - Y.c - this.hc;
    Y.split += dy + 14;
    Y.tok += dy + 14;
    Y.word += dy + 14;
    for (const title of this.title.children) title.setAttribute('y', +title.getAttribute('y') + dy + 14);
    const next = new Vec(this.nextSlot[0].g.parentNode, { d: spec.indexDim, role: 'k' });
    next.y0 = Y.ik;
    next.flag('cached', true);
    next.bg.style.display = 'none';
    this.nextSlot.push(next);
    this.boxLabel.textContent = 'latent + index cache';
    this.boxLabel.appendChild(this.rateLabel);
    this.labels.ik = label(this.labels.c.parentNode, x, Y.ik + this.fik.h / 2 + 5, 'index keys', 'row-label', 'end');
    this.labels.rank = label(this.labels.c.parentNode, x, Y.rank, 'index scores', 'row-label', 'end');
    const cache = this.C[0].g.parentNode;
    this.indexKeys = this.steps.map((s, i) => {
      const k = new Vec(cache, { d: spec.indexDim, role: 'k' });
      k.set(s.ik);
      k.pos(this.colX(i), Y.ik);
      k.flag('cached', true);
      hover(k.g, 'ik', i);
      return k;
    });
    this.ranks = this.steps.map((_, i) => {
      const cx = this.colX(i) + this.cell / 2;
      const frame = el('rect', { x: cx - 28, y: Y.rank - 19, width: 56, height: 27,
        rx: 9, fill: '#eaf7f5', stroke: '#1c9e8f', 'stroke-width': 1.5 }, cache);
      const score = label(cache, cx, Y.rank + 1, '', 'index-score');
      hover(score, 'rank', i);
      hover(frame, 'rank', i);
      return { frame, score };
    });
    // Give the routing score and the actual attention weight separate rows.
    // Keep both in their token columns so a rank reversal is easy to spot.
    this.shares = el('g', {}, this.world);
    this.headLabel = label(this.shares, x, Y.split + 64, '', 'row-label', 'end');
    this.amounts = this.steps.map((_, i) =>
      label(this.shares, this.colX(i) + this.cell / 2, Y.split + 64, '', 'wlabel'));
    // Miniature worked example, above the cache only during routing.
    this.detail = el('g', { class: 'index-detail' }, this.world);
    const cx = this.W / 2;
    this.detailTitle = label(this.detail, cx, Y.c - 144, '', 'index-heading');
    this.detailBody = label(this.detail, cx, Y.c - 106, '', 'index-formula');
    this.detailNote = label(this.detail, cx, Y.c - 68, '', 'index-explanation');
    hover(this.detail, 'detail');
    super._buildPoster(layer, spec);
    this.trails[2].letter.textContent = 'qᵢ';
    this.trails[3].letter.textContent = 'kᵢ';
  }

  _boxRect() { return { y0: this.Y.c - 18, y1: this.Y.ik + this.fik.h + 17 }; }
  posterToken() { return this.T - 1; }
  camOverview() { return { cx: this.W / 2, cy: (this.Y.word + 10) / 2, s: 870 / (this.Y.word + 36) }; }
  camIntro() {
    const c = super.camIntro();
    return { ...c, s: Math.min(c.s, this.W / Math.max(640, (this.T - 1) * this.pitch + 140)) };
  }
  camFocus(t) {
    if (!t) return this.camTokenRow();
    // Include the previous cache label and both outer projections.
    const s = Math.min(1.32, this.W / ((this.T - 1) * this.pitch + 340));
    return { cx: this.W / 2, cy: this.Y.word + 30 - this.H / (2 * s), s };
  }
  camIndex() {
    // Leave the token row completely in view. All positions stay aligned.
    const s = Math.min(1.1, this.W / ((this.T - 1) * this.pitch + 340));
    return { cx: this.W / 2, cy: this.Y.word + 30 - this.H / (2 * s), s };
  }
  camFor(t, b) { return b === this.BI.index ? this.camIndex() : super.camFor(t, b); }

  // The base score and mix phases use a complete prefix. Filter each drawing
  // operation on the active subset. No ghost chip, thread or projection for a skip.
  _chip(h, i, look, opacity) {
    super._chip(h, i, this.read?.selected.includes(i) ? look : null, opacity);
  }
  _scoreLook(s, h, i) {
    const a = s.selected.map(j => s.scores[h][j]);
    const lo = Math.min(...a), hi = Math.max(...a);
    const r = hi === lo ? 1 : (s.scores[h][i] - lo) / (hi - lo);
    return { c: [128, 128, 136], o: 0.12 + .6 * r };
  }
  _setWires(i, opacity) {
    // The inherited mix fades wires from the most recently scored position.
    // For a sparse read, the final selected key can precede the current token.
    const selected = this.read.selected;
    super._setWires(selected.includes(i) ? i : selected.at(-1), opacity);
  }
  _setThread(i, t, w, drawn, opacity) {
    super._setThread(i, t, w, this.steps[t].selected.includes(i) ? drawn : 0, opacity);
  }

  _rank(t, i, reveal, pick) {
    const s = this.steps[t], { score, frame } = this.ranks[i];
    const chosen = s.selected.includes(i);
    const strength = chosen ? 1 : 1 - .65 * pick;
    frame.style.opacity = chosen ? pick : 0;
    frame.style.display = chosen && pick > 0 ? '' : 'none';
    score.style.display = reveal > 0 ? '' : 'none';
    score.style.opacity = reveal * strength;
    score.setAttribute('y', this.Y.rank + 1 + 6 * (1 - reveal));
    score.textContent = reveal > 0 ? fmt(s.probes[i].score) : '';
    this.C[i].fade(strength);
    this.indexKeys[i].fade(strength);
  }

  renderState(t, b) {
    this.readToken = t;
    const s = this.read = this.steps[t], B = this.BI;
    super.renderState(t, b);
    const n = b >= B.append ? t + 1 : t;
    this.detail.style.display = 'none';
    this.shares.style.display = 'none';
    this.labels.ik.style.opacity = n > 0 ? 1 : 0;
    this.labels.rank.style.opacity = b >= B.index ? 1 : 0;
    this.indexKeys.forEach((k, i) => {
      k.show(i < n);
      k.flag('hl', this.hoverCol === i);
      this._rank(t, i, b >= B.index && i <= t ? 1 : 0, b >= B.select ? 1 : 0);
      const j = s.selected.indexOf(i);
      for (const [v, key] of [[this.K[i], 'k'], [this.V[i], 'v']]) {
        v.show(b >= B.expand && j !== -1);
        if (j !== -1) v.set(s.kv[j][key]);
      }
    });
    if (b === B.append) this.fiq.show(true);
    if (b === B.index) this._probe(t, t, 1);
    if (b === B.score || b === B.softmax) {
      this._shares(s, 0, b === B.softmax, 1);
      const i = s.selected.at(-1), a = this._qPark(i);
      this.fq.pos(a.x, a.y);
      this._setWires(i, 1);
    }
  }

  drawOverview(t = this.posterToken(), cam = null) {
    const result = super.drawOverview(t, cam);
    this.shares.style.display = 'none';
    const s = this.steps[t];
    this.flowLatent.forEach((a, i) => a.style.display = s.selected.includes(i) ? '' : 'none');
    const mid = v => v.x + this.cell / 2;
    // Keep the main and index queries separate, and route the latent around
    // the newly appended index key.
    const start = j => ({ x: mid(this.trails[j]), y: this.trails[j].y - 8 });
    const dest = { x: this.colX(t) + this.cell / 2, y: this.Y.ik };
    // Run the long main-query path through the gap just left of the keys.
    // A direct diagonal through the cache can be mistaken for a selection.
    const a = start(0), b = { x: mid(this.fq), y: this.fq.y + this.fq.h + 8 };
    const bend = this.Y.ik + this.fik.h + 57;
    this.flowTo[0].setAttribute('d', `M${a.x} ${a.y} C${a.x} ${bend} ${b.x} ${bend} ${b.x} ${this.Y.ik + this.fik.h} V${b.y}`);
    this._flow(this.flowTo[2], start(2), { x: dest.x - 14, y: dest.y + this.fik.h / 2 }, 'turn');
    this._flow(this.flowTo[3], start(3), { x: dest.x, y: dest.y + this.fik.h + 7 });
    this._flow(this.flowTo[1], start(1), { x: dest.x + 14, y: this.Y.c + this.hc / 2 }, 'turn');
    return result;
  }

  apply_append(t, p) {
    super.apply_append(t, p);
    const sp = this._splitPos(t, 1), end = { x: this.colX(t), y: this.Y.c };
    this.fc.pos(lerp(sp.x, end.x, span(p, .40, .79)), lerp(sp.y, end.y, span(p, .09, .67)));
    move(this.fik, this._splitPos(t, 3), { x: end.x, y: this.Y.ik }, span(p, .3, .83));
    if (!t) this.labels.ik.style.opacity = span(p, .65, .88);
  }

  _parkIndex(i) {
    return { x: this.colX(i) - 32, y: this.Y.ik + this.fik.h / 2 - this.fiq.h / 2 };
  }
  _probe(t, i, opacity) {
    const s = this.steps[t], result = s.probes[i], a = this._parkIndex(i);
    this.fiq.show(true);
    this.fiq.scale(.76);
    this.fiq.pos(a.x, a.y);
    this.indexKeys[i].flag('hl', opacity > .35);
    this.detail.style.display = '';
    this.detail.style.opacity = opacity;
    this.detailTitle.textContent = 'index score for token ' + (i + 1) + '   “' + this.steps[i].word.slice(0, 14) + '”';
    this.detailBody.textContent = result.terms.map(n => n < 0 ? '(' + fmt(n) + ')' : fmt(n)).join(' + ') + ' ≈ ' + fmt(result.score);
    this.detailNote.textContent = 'two small heads score one key and add their contributions';
  }

  apply_index(t, p) {
    this.camera.set(lerpCam(this.camOverview(), this.camIndex(), span(p, 0, .24)));
    const u = clamp((p - .19) / .75, 0, 1) * (t + 1);
    const i = Math.min(t, Math.floor(u)), f = u - i;
    this._probe(t, i, span(f, .25, .52) * (i === t ? 1 : 1 - span(f, .86, 1)));
    const prev = i === 0 ? this._splitPos(t, 2) : this._parkIndex(i - 1);
    this.fiq.scale(lerp(1, .76, span(p, .12, .22)));
    move(this.fiq, prev, this._parkIndex(i), span(f, 0, .36));
    this.labels.rank.style.opacity = i > 0 ? 1 : span(f, .4, .68);
    for (let j = 0; j <= i; j++) this._rank(t, j, j < i ? 1 : span(f, .55, .81), 0);
  }

  apply_select(t, p) {
    const s = this.steps[t];
    const change = span(p, .04, .19), finish = span(p, .74, 1);
    this.fiq.fade(1 - change);
    this.indexKeys[t].flag('hl', change < .5);
    this.detail.style.opacity = (p < .16 ? 1 - change : span(p, .16, .3)) * (1 - finish);
    if (p >= .16) {
      this.detailTitle.textContent = t < this.spec.topK ? 'all entries fit' : 'choose the two highest scores';
      this.detailBody.textContent = s.selected.length + ' of ' + (t + 1) + ' selected';
      this.detailNote.textContent = t < this.spec.topK ? 'each index key has a matching latent above it' : 'the other entries stay cached for future queries';
    }
    for (let i = 0; i <= t; i++) {
      const a = s.ranked.indexOf(i) === 0 ? .2 : .4;
      this._rank(t, i, 1, span(p, a, a + .17));
    }
    this.camera.set(lerpCam(this.camIndex(), this.camOverview(), finish));
  }

  apply_expand(t, p) {
    super.apply_expand(t, p);
    const s = this.steps[t];
    for (let i = 0; i <= t; i++) {
      if (s.selected.includes(i)) continue;
      this.C[i].flag('hl', false);
      this.K[i].show(false);
      this.V[i].show(false);
    }
  }

  apply_score(t, p) {
    const s = this.steps[t], choices = s.selected;
    const u = clamp((p - .1) / .83, 0, 1) * choices.length;
    const j = Math.min(choices.length - 1, Math.floor(u)), f = u - j;
    const i = choices[j];
    const start = j ? this._qPark(choices[j - 1]) : this._splitPos(t, 0);
    move(this.fq, start, this._qPark(i), span(f, 0, .35));
    const glow = span(f, .34, .47) * (j === choices.length - 1 ? 1 : 1 - span(f, .87, 1));
    this._setWires(i, glow);
    this.K[i].flag('hl', glow > .5 && f < .92);
    this._rowLabel('scores', j ? 1 : span(f, .44, .68));
    if (j === choices.length - 1) this._shares(s, 0, false, span(f, .62, .92));
    for (let k = 0; k <= j; k++) {
      for (let h = 0; h < this.spec.H; h++) {
        this._chip(h, choices[k], this._scoreLook(s, h, choices[k]), k < j ? 1 : span(f, .46, .68));
      }
    }
  }

  _shares(s, h, weights, opacity) {
    this.shares.style.display = opacity > 0 ? '' : 'none';
    this.shares.style.opacity = opacity;
    this.headLabel.textContent = 'head ' + (h + 1) + (weights ? ' share' : ' score');
    this.amounts.forEach((amount, i) => {
      amount.setAttribute('class', 'wlabel ' + (weights ? 'weight' : 'score'));
      amount.style.fontSize = '18px';
      amount.textContent = !s.selected.includes(i) ? '' :
        weights ? pct(s.w[h][i]) : fmt(s.scores[h][i]);
    });
  }

  apply_softmax(t, p) {
    super.apply_softmax(t, p);
    const weights = p >= .36;
    this._shares(this.steps[t], 0, weights, weights ? span(p, .36, .61) : 1 - span(p, .13, .36));
  }

  _mixHeads(t, p) {
    const h = super._mixHeads(t, p);
    this._shares(this.steps[t], h ?? 0, true, 1 - span(p, .93, 1));
  }

  _closeRead(t, e) {
    super._closeRead(t, e);
    this.labels.rank.style.opacity = 1 - e;
    for (let i = 0; i <= t; i++) this._rank(t, i, 1 - e, 1 - e);
  }

  _highlightColumn(i, on) {
    super._highlightColumn(i, on);
    if (i != null) this.indexKeys?.[i]?.flag('hl', on);
  }

  _inspect(i) {
    const cam = this.camera.state, poster = this.cur.id === 'overview';
    this.drawOverview(i, cam);
    this.poster.style.display = poster ? '' : 'none';
    this.inspecting = i;
  }

  caption(id, t) {
    const n = t + 1;
    const text = {
      intro: 'A small index chooses which tokens the attention heads will read',
      focus: t === 0 ? 'Start with the first token' : 'Next word, new selection',
      project: 'Make a main query and latent, plus a smaller index query and key',
      append: 'Store the latent and its index key together at this position',
      index: 'The small query scores every index key, including the new one',
      select: n <= 2 ? 'Up to two entries fit, so every token so far is selected' : 'Only the two highest scores pass. The other latents stay cached',
      expand: 'Rebuild keys and values only from the selected latents',
      score: 'All four heads use the same selection and compute their own scores',
      softmax: 'Each head normalizes its scores over the selected positions',
      mix: 'Each head mixes its chosen values into one slice of the output',
      outro: 'The index scans the whole cache. Full attention reads at most two positions here.',
    };
    if (!t || id === 'outro' || (t === 2 && ['index','select','expand'].includes(id))) return text[id];
    if (id === 'score' && t >= 2) {
      const [a, b] = this.steps[t].selected;
      return `Every head scores positions ${a + 1} and ${b + 1} using its own query.`;
    }
    return ({ project: 'Make both queries and both cache entries', append: 'Append the latent and index key',
      index: 'Rank all ' + n + ' positions', select: n === 2 ? 'Both entries fit' : 'Select the top two',
      expand: 'Rebuild just those two', score: 'Score both selected keys', softmax: 'Each head turns its own scores into shares',
      mix: 'The positions stay the same as each head changes the weights' })[id] ?? text[id];
  }

  describe(info) {
    const { kind, i, h } = info, t = this.readToken, s = this.read;
    const word = j => '“' + esc(this.steps[j].word) + '”';
    if (kind === 'box') {
      const n = Math.round(this.memN);
      return { title: 'Latent and index cache', chart: true, html: `Each position stores four latent numbers and three index key numbers. After ${n} token${n === 1 ? '' : 's'} this is ${dsaMemory(this.spec, n)} numbers. Only the main read is sparse. The small index still checks the entire prefix.` };
    }
    if (kind === 'iq' || kind === 'detail') return { title: 'Lightning indexer', html: 'Two small query heads compare their three numbers with each index key. Each head clips its dot product at zero, then multiplies by a learned signed coefficient for this token. Add both terms to rank a position. These scores decide eligibility only.' };
    if (kind === 'ik' || kind === 'fik') return { title: 'Index key of ' + word(i ?? t), html: 'Project the token and normalize the three coordinates. Both index heads use this key. Its matching latent holds the information used in the main read.' };
    if (kind === 'rank') {
      const r = s.probes[i];
      return { title: 'Index score for position ' + (i + 1), html: r.terms.map((term, j) =>
        'Head ' + (j+1) + ' gives ' + fmt(s.coeff[j]) + ' × max(0, ' + fmt(r.products[j]) + ') ≈ ' + fmt(term)).join('. ') +
        '. The total is ' + fmt(r.score) + '. ' + (s.selected.includes(i) ? 'Selected for this read.' : 'Skipped for this read.') + ' Ties go to earlier positions.' };
    }
    if (kind === 'hw') {
      return { title: 'Head ' + (h + 1) + ' on ' + word(i),
        html: `Its main score is ${fmt(s.scores[h][i])}. Normalizing over the selected positions gives this value ${pct(s.w[h][i])} of the weight. The index score only decides which positions enter the read.` };
    }
    if (kind === 'q') return { title: 'Main query for ' + word(t), html: 'All four heads compare their own slices with the keys of the same selected positions. The index scores have already served their purpose.' };
    if (kind === 'c' || kind === 'fc') return { title: 'Latent for ' + word(i ?? t), html: 'Four numbers represent the main keys and values of this position. The demo shows their expansion only if this position is selected.' };
    if (kind === 'o') {
      const st = this.steps[i];
      return { title: 'Output for ' + word(i), html: 'All four heads read ' + st.selected.map(j => word(j) + ' (#' + (j+1) + ')').join(' and ') +
        '. In the first head their shares are ' + st.selected.map(j => pct(st.w[0][j])).join(' and ') + '. Other entries contribute zero.' };
    }
    if (kind === 'rk' || kind === 'rv') {
      const row = kind === 'rk' ? 'key' : 'value';
      return { title: 'Rebuilt ' + row + ' for ' + word(i), html: 'Only selected latents are expanded in the demo. Each pair of numbers belongs to one of the four heads. The first head assigns this position ' + pct(s.w[0][i]) + ' of its weight.' };
    }
    return super.describe(info);
  }
}
