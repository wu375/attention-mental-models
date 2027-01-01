import { normalizedWord } from '../engram-model.js';

// Compare actual phrases. Distinct phrases can collide in the tiny hash tables.
function previous(words, t, size) {
  const suffix = words.slice(t + 1 - size, t + 1);
  for (let i = t - 1; i >= size - 1; i--) {
    if (suffix.every((word, j) => words[i + 1 - size + j] === word)) return i;
  }
  return -1;
}

// Prefer a repeat that reproduces all four rows, then one that repeats two.
export function repeatedSuffix(tokens) {
  const words = tokens.map(normalizedWord);
  for (const size of [3, 2]) {
    for (let t = words.length - 1; t >= size; t--) {
      if (previous(words, t, size) >= 0) return t;
    }
  }
  return words.length - 1;
}

export function earlierPhrase(steps, t) {
  const words = steps.map(s => s.window[2].name);
  for (const size of [3, 2]) {
    const i = previous(words, t, size);
    if (i >= 0) return { i, size };
  }
  return { i: -1, size: 0 };
}
