// A guided chapter can run different beats (or hold a frame) on its two sides.
// Selectors return one item or a list. Use the scene's actual SVG nodes or Vecs.
export function view(beat, label, focus, from = 0, to = 1) {
  return { beat, label, focus, from, to };
}

export function hold(beat, label, focus, at = 1) {
  return view(beat, label, focus, at, at);
}

export function chapter(title, caption, left, right, dur = 6500) {
  return { title, caption, views: [left, right], dur };
}

// Preserve the sign and magnitude of small contributions in the compact labels.
export function number(x, precision = 3) {
  const tiny = x !== 0 && Math.abs(x) < .5 * 10 ** -precision;
  return (tiny || Math.abs(x) >= 1000 ? x.toExponential(1) : x.toFixed(precision)).replaceAll('-', '−');
}

export function tokenName(steps, i) {
  const word = steps[i].word;
  return word.length <= 12 ? `“${word}” (#${i + 1})` : `token ${i + 1}`;
}
