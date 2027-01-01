import { fmtPct } from '../scene.js';
import { tokenName } from './parts.js';

// Track one position from the growing cache to its contribution to the mix.
// The newest entry is still a moving vector at the end of the append beat.
// Use the second word across the lessons when the prefix includes it.
export function vanilla(scene, t, i = Math.min(1, t)) {
  const step = scene.steps[t], n = t + 1;
  const weight = step.w[0][i];
  const key = s => s.K[i], value = s => s.V[i];
  const cached = s => i === t ? [s.fk, s.fv] : [key(s), value(s)];
  const chip = s => s.wl[i];
  const score = (s, u) => u < .2 + (i + .62) * .74 / n ? key(s) : chip(s);
  const share = (s, u) => u < .5 ? value(s) : chip(s);
  const launch = .36 + i * Math.min(.04, .16 / n);
  const mix = (s, u) => u <= launch ? value(s) : u < .85 ? s.flyers[i] : s.O[t];
  return { i, n, word: tokenName(scene.steps, i), weight, percent: fmtPct(weight, 1),
    cached, key, value, score, share, chip, mix };
}
