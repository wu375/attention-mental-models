// Tiny vector math. Every number on screen is computed with these.

export function rng(seed) {
  // mulberry32
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Standard normal from a uniform rng (Box–Muller).
export function gauss(r) {
  const u = Math.max(r(), 1e-9);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}

export function hash(str) {
  let h = 2166136261;
  for (const c of str) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return h >>> 0;
}

export const dot = (a, b) => a.reduce((s, ai, i) => s + ai * b[i], 0);
export const matvec = (M, x) => M.map((row) => dot(row, x));
export const add = (a, b) => a.map((v, i) => v + b[i]);
export const scale = (a, s) => a.map((v) => v * s);
export const zeros = (n) => new Array(n).fill(0);

export function softmax(s) {
  const m = Math.max(...s);
  const e = s.map((v) => Math.exp(v - m));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / z);
}

export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const lerpArr = (a, b, t) => a.map((v, i) => lerp(v, b[i], t));

// ---------- for the recurrent methods ----------

export const sub = (a, b) => a.map((v, i) => v - b[i]);
export const mul = (a, b) => a.map((v, i) => v * b[i]);
export const sigmoid = (x) => 1 / (1 + Math.exp(-x));
export const softplus = (x) => (x > 20 ? x : Math.log1p(Math.exp(x)));
export const silu = (x) => x * sigmoid(x);
export const dsilu = (x) => sigmoid(x) * (1 + x * (1 - sigmoid(x)));
export const elu1 = (x) => (x > 0 ? x + 1 : Math.exp(x)); // elu(x) + 1
export const l2norm = (a) => scale(a, 1 / Math.max(1e-6, Math.sqrt(dot(a, a))));

// Matrices are arrays of rows.
export const zerosMat = (r, c) => Array.from({ length: r }, () => zeros(c));
export const outer = (a, b) => a.map((ai) => b.map((bj) => ai * bj)); // a bᵀ
export const matAdd = (A, B) => A.map((row, i) => add(row, B[i]));
export const matScale = (A, s) => A.map((row) => scale(row, s));
export const matTvec = (M, x) => M[0].map((_, j) => M.reduce((s, row, i) => s + row[j] * x[i], 0)); // Mᵀ x
export const lerpMat = (A, B, t) => A.map((row, i) => lerpArr(row, B[i], t));
export const maxAbs = (A) => Math.max(...A.flat().map(Math.abs));
