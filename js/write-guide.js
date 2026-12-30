// On-stage explanations of a write. Snapshots use the same computed data and
// primitives as the main memory; text changes only at token/beat boundaries.
import { el, Grid, Vec } from './svg.js';

const pct = (x) => `${Math.round(x * 100)}%`;
const num = (x) => Math.abs(x) < 0.01 && x !== 0 ? x.toExponential(1) : x.toFixed(2).replace('-', '−');
const magnitude = (a) => Math.max(1e-6, ...a.flat(Infinity).map(Math.abs));

export class WriteGuide {
  constructor(parent, { x, y, width, d, kind }) {
    this.kind = kind;
    this.g = el('foreignObject', { x, y, width, height: 560, class: 'write-guide' }, parent);
    this.body = document.createElementNS('http://www.w3.org/1999/xhtml', 'div');
    this.body.className = `write-guide-body${width < 400 ? ' compact' : ''}`;
    this.g.appendChild(this.body);
    this.body.innerHTML = '<div class="wg-title"></div><div class="wg-intro"></div><div class="wg-rule"></div><svg class="wg-diagram" viewBox="0 0 480 108"></svg><div class="wg-equations"></div><div class="wg-detail"></div><div class="wg-read"></div>';
    this.title = this.body.querySelector('.wg-title');
    this.intro = this.body.querySelector('.wg-intro');
    this.rule = this.body.querySelector('.wg-rule');
    this.read = this.body.querySelector('.wg-read');
    this.diagram = this.body.querySelector('.wg-diagram');
    this.equations = this.body.querySelector('.wg-equations');
    this.detail = this.body.querySelector('.wg-detail');
    this.items = [0, 1, 2].map((i) => {
      const x = 80 + i * 160;
      const label = el('text', { x, y: 19, 'text-anchor': 'middle', class: 'wg-label' }, this.diagram);
      const gridGroup = el('g', { transform: `translate(${x - 31},35) scale(.56)` }, this.diagram);
      const grid = new Grid(gridGroup, d, d);
      const vecGroup = el('g', { transform: `translate(${x - 47},35) scale(.85)` }, this.diagram);
      const vec = new Vec(vecGroup, { d, role: i === 0 ? 'v' : 'x' });
      vec.turn(-90); vec.pos(0, 22); vec.tint(0);
      return { label, grid, vec, gridGroup, vecGroup };
    });
    this.symbols = [160, 320].map((x) => el('text', { x, y: 69, 'text-anchor': 'middle', class: 'wg-symbol' }, this.diagram));
  }

  show(on) { this.g.style.display = on ? '' : 'none'; }

  set(s, phase = 'overview') {
    const key = `${phase}:${s.word}:${s.loss ?? s.den ?? s.a}:${s.o.join(',')}`;
    if (this.key === key) return;
    this.key = key;
    const kind = this.kind;
    let title, intro, equations, detail, labels, data, symbols;
    let vectorDiagram = kind === 'gdn' || kind === 'titans';
    if (kind === 'linear') {
      title = 'Update the context memory';
      intro = 'Keep the old memory and add a value–key product.';
      labels = ['old memory', 'value × key', 'updated memory'];
      data = [s.S0, s.dS, s.S]; symbols = ['+', '='];
      equations = 'S<sub>new</sub> = S<sub>old</sub> + v k<sup>T</sup><br>z<sub>new</sub> = z<sub>old</sub> + k';
      detail = 'Each grid cell receives value × key. Here q and k are already feature-mapped; z is the sum of keys.';
    } else if (kind === 'mamba2') {
      title = phase === 'decay' ? 'Make earlier writes weaker' : 'Retain, then add';
      intro = `Keep ${pct(s.a)} of every stored number, then add this token’s value–key product.`;
      labels = ['old memory', `retain ${pct(s.a)}`, 'after the new write'];
      data = [s.S0, s.Sd, s.S]; symbols = ['→', '→'];
      equations = 'h<sub>retained</sub> = a h<sub>old</sub><br>h<sub>new</sub> = h<sub>retained</sub> + Δ x B<sup>T</sup>';
      const old = s.S0.flat().reduce((a, b) => Math.abs(b) > Math.abs(a) ? b : a, 0);
      detail = old === 0 ? 'The memory starts at zero; there is nothing to weaken yet.' : `One cell: ${num(old)} → ${num(old * s.a)}. One retention factor scales every cell in this head. `;
      detail += ` a = ${num(s.a)} retains old context; Δ = ${num(s.dt)} scales the write. Both depend on this token. B is the key; x is the value.`;
    } else if (kind === 'gdn') {
      title = phase === 'decay' ? 'Make earlier writes weaker' : 'Retain, predict, correct';
      intro = `Keep ${pct(s.a)} of each number, then correct the prediction for this key.`;
      labels = ['value target v', 'prediction S′k', 'error e'];
      data = [s.v, s.pred, s.err]; symbols = ['−', '='];
      if (phase === 'decay') {
        vectorDiagram = false;
        labels = ['old memory', `retain ${pct(s.a)}`, 'after correction'];
        data = [s.S0, s.Sd, s.S]; symbols = ['→', '→'];
      }
      equations = 'S′ = α S<sub>old</sub>, &nbsp; e = v − S′k<br>S<sub>new</sub> = S′ + β e k<sup>T</sup>';
      detail = `α shrinks stored numbers toward zero. β = ${num(s.beta)} closes ${pct(s.beta)} of the gap for this unit-length key. A correct prediction adds no correction; similar keys can also be affected.`;
    } else {
      title = { predict: 'Predict a value from its key', loss: 'The value supplies the target', gradient: 'Differentiate the prediction loss', append: 'Update the memory weights', mix: 'Read without another update' }[phase] || 'Train the context memory';
      intro = 'Self-supervision: the same token supplies the key and the value target.';
      labels = ['value target v', 'prediction M(k)', 'residual e'];
      data = [s.v, s.pred, s.err]; symbols = ['−', '='];
      const loss = 'ℓ<sub>t</sub> = ‖M<sub>Wₜ₋₁</sub>(k<sub>t</sub>) − v<sub>t</sub>‖²';
      const gd = 'W ← W − θ ∇<sub>W</sub>ℓ';
      const actual = 'm<sub>t</sub> = η<sub>t</sub>m<sub>t−1</sub> − θ<sub>t</sub>∇<sub>W</sub>ℓ<sub>t</sub><br>W<sub>t</sub> = (1 − α<sub>t</sub>)W<sub>t−1</sub> + m<sub>t</sub>';
      equations = phase === 'gradient' ? `${loss}<br>${gd}` : phase === 'predict' || phase === 'loss' ? loss : `${loss}<br>${actual}`;
      detail = phase === 'mix'
        ? 'The query q now runs through the updated network: output = M(q). Only the memory weights learn during this sequence; the projection weights stay fixed.'
        : phase === 'gradient'
          ? `∇Wℓ tells how each weight changes the loss. The new gradient step has size θ‖∇Wℓ‖ = ${num(s.gradientStepNorm)} (θ = ${num(s.theta)}). Larger errors often give larger steps; sensitivity and θ also matter. Momentum and decay follow.`
          : phase === 'append' || phase === 'overview'
            ? `∇Wℓ is the loss gradient; θ scales its step. η retains momentum m; α decays weights. Loss: ${num(s.loss)} → ${num(s.lossAfter)}. Momentum and decay can move weights even at zero error; loss need not decrease.`
            : `The value v is a target vector, not a word label. Squared error ℓ = ${num(s.loss)}. A close prediction gives a small residual; a poor prediction gives a large one. The loss gradient is the new learning signal.`;
    }
    const context = {
      linear: 'Vanilla attention appends each key and value to a growing cache. Linear attention adds their outer product to S and the key to z, keeping memory size fixed.',
      mamba2: 'Vanilla appends separate key/value pairs. Mamba-2 keeps a fixed-size context summary: it scales down the old state before adding a new write.',
      gdn: 'Like Mamba-2, this fixed-size memory first retains part of its context. It then predicts the value from the key and writes a correction to that prediction.',
      titans: 'Instead of appending key–value pairs to a cache or adding their products to a matrix, Titans encodes context in a neural network’s weights. Self-supervised gradient descent updates those weights at test time: predict the value from the key, using that token’s value as the target.',
    };
    const update = {
      linear: 'Update: add this token’s value–key product to the grid; add its key to the normalizing row.',
      mamba2: `Update: keep ${pct(s.a)} of each stored number, then add this token’s value–key product.`,
      gdn: `Update: keep ${pct(s.a)} of each number, predict the value from its key, then correct the mismatch.`,
      titans: 'Self-supervised update: predict the value from its key, using this same token’s value as the target.',
    };
    const read = {
      linear: 'Read: the query q combines grid columns, normalized by the summed keys: output = S q / (zᵀq).',
      mamba2: 'Read: C acts as a query, combining the updated grid’s columns: output = h C.',
      gdn: 'Read: the query q combines the updated grid’s columns: output = S q.',
      titans: 'Read: pass query q through the updated network: output = M(q). Reading does not train it again.',
    };
    this.body.classList.toggle('summary', kind === 'titans' && phase === 'overview');
    this.title.textContent = phase === 'overview'
      ? kind === 'titans' ? 'Neural memory that learns at test time' : 'Fixed-size memory for context'
      : title;
    this.intro.textContent = phase === 'overview' ? context[kind] : intro;
    this.rule.textContent = update[kind];
    this.read.textContent = read[kind];
    this.equations.innerHTML = equations;
    this.detail.textContent = detail;
    const range = magnitude(data);
    this.items.forEach(({ label, grid, vec, gridGroup, vecGroup }, i) => {
      label.textContent = labels[i];
      gridGroup.style.display = vectorDiagram ? 'none' : '';
      vecGroup.style.display = vectorDiagram ? '' : 'none';
      const shape = vectorDiagram ? vec : grid;
      shape.range = range; shape.set(data[i]);
    });
    this.symbols.forEach((n, i) => { n.textContent = symbols[i]; });
  }
}
