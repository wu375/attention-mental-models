import { chapter, hold, link, number, tokenName, view } from './parts.js';
import { fmtPct } from '../scene.js';

// Sakana AI, https://pub.sakana.ai/cmm/ §§3–4. Follow the algorithmic CMM
// and the plastic cell in models/cells/{cmm,ctm}.py of the linked repos.
export function cmmPctm(a, b, t = a.steps.length - 1) {
  const c = a.steps[t], plastic = b.steps[t];
  const input = s => s.ov;
  const push = (s, p) => p < .28 ? [s.ov, p < .08 ? s.zVec : s.zc] : p < .48 ? s.synRect : s.aVec;
  const neurons = (s, p) => p < .22 ? s.win.g : p < .65 ? s.nlmG : s.zVec;
  const sync = (s, p) => p < .38 ? s.syncG.g : s.Sv;
  const output = (s, p) => p < .56 ? s.Sv : p < .97 ? s.yv : s.cmm ? s.ltm.g : s.syncG.g;

  // Track the largest absolute plastic contribution before normalization.
  const strengths = plastic.SPrev.map(Math.abs);
  const k = strengths.indexOf(Math.max(...strengths));
  const i = Math.floor(k / plastic.P.length), j = k % plastic.P.length;
  const change = plastic.alphaP * plastic.P[i][j];
  const synapse = (s, p) => {
    if (p < .15) return t ? s.syncG.cells[i][j] : s.syncG.g;
    return p < .6 ? s.plasticG.g : s.synRect;
  };

  // Last query = newest window column. Key 0 is the sink, then come B and A.
  const row = c.attn.length - 1;
  const weights = c.attn[row].slice(1, 1 + c.B.length);
  const m = weights.indexOf(Math.max(...weights));
  const memory = (s, p) => p < .2 ? [s.ltm.g, s.win.g] : s.attnCells[row][m + 1];

  // Follow a pair that both predictions use. CMM packs it by selection
  // order, while Plastic CTM reads the first grid row in column order.
  const pair = c.pairs.findIndex(([r]) => r === 0);
  const [, d] = c.pairs[pair];
  const newest = s => s.win.cells[d][s.M - 1];
  const column = (s, u) => u < .28 ? s.ov : u < .48 ? s.synRect : s.aVec;
  const neuron = (s, u) => u < .3 ? newest(s) : u < .6 ? s.nlm[d].dot : s.zVec.cells[d];
  const product = (s, u) => u < .38 ? s.syncG.cells[0][d] : s.Sv.cells[s.cmm ? pair : d];

  return [
    chapter('Follow one tick',
      `Both take one token per tick. For ${tokenName(a.steps, t)}, watch when each model uses memory beyond its short window.`,
      view('project', 'Embed the input token', input),
      view('project', 'Use the input directly', input),
      link(['embedded', 'raw'], input, input, 'different')),

    chapter('What sets the synapse weights?',
      t === 0
        ? 'CMM starts with three long-term tokens. Plastic CTM starts with a zero synchronization grid, so only fixed weights apply.'
        : 'CMM keeps its synapse fixed. Plastic CTM adds the scaled synchronization grid from the last tick to W, then normalizes.',
      hold('synapse', 'Long-term tokens wait for now', s => s.ltm.g, 0),
      view('plastic', t ? `Pair (${i + 1}, ${j + 1}) adds ${number(change)} to W` : 'No plastic contribution yet', synapse, 0, .9),
      link(t ? ['fixed', 'adjusted'] : 'Fixed weights only', s => s.synRect, synapse, t ? 'different' : 'compare')),

    chapter('Slide both windows',
      'Each synapse combines the input with neuron state z. A new column of pre-activations enters and the oldest slides out.',
      view('synapse', `Window holds ${c.A.length} columns`, push),
      view('synapse', `Window holds ${plastic.A[0].length} columns`, push),
      link('New window column', column, column)),

    chapter('Where does the newest column look?',
      'CMM’s Transformer updates the long-term tokens and a copy of the window together. Follow the newest column’s attention.',
      view('memory', `Long-term token ${m + 1} gets ${fmtPct(weights[m], 1)}`, memory, 0, .84),
      hold('neurons', 'Use the window directly', s => s.win.g, 0), 7800,
      link('Only CMM attends', (s, u) => u < .2 ? newest(s) : s.attnCells[row][m + 1], newest, 'different')),

    chapter('Read one row per neuron',
      'Each neuron reads its own row to update z. CMM then discards the transformed copy. Both keep the raw window.',
      view('neurons', 'Read the transformed copy once', neurons),
      view('neurons', 'Read the raw history', neurons),
      link(`Neuron ${d + 1} update`, neuron, neuron)),

    chapter('Update synchronization',
      'Each grid entry tracks the product of two neuron outputs over time. Older products gradually lose weight.',
      view('mix', `Track ${c.pairs.length} selected pairs`, sync, 0, .46),
      view('mix', `Track all ${plastic.S.length} ordered pairs`, sync, 0, .46),
      link(`Both use (1, ${d + 1})`, product, product)),

    chapter('What carries into the next tick?',
      'Both make a prediction. CMM keeps its rewritten tokens. Plastic CTM uses the full grid to adjust next tick’s synapse weights.',
      view('mix', 'Predict from the selected pairs', output, .46),
      view('mix', 'Predict from row 1 only', output, .46), 7600,
      link(['tokens', 'grid'], s => s.ltm.g, s => s.syncG.g, 'different')),
  ];
}
