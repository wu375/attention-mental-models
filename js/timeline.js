// Time is the only state. The scene is drawn as a pure function of a time cursor,
// so play, pause, step, scrub and (later) frame-by-frame video export all agree.
//
// A timeline is a list of segments laid end to end. Each segment is one beat:
//   { id, t, b, start, end, dur }
// Inside a segment, the scene sees local progress p ∈ [0, 1] and splits it into
// sub-phases with `span(p, a, b)` to stage what moves first, what follows, and
// where the holds are.

// Every beat any method has, in playing order. Side by side, two methods play the same
// beat at the same moment; a method without a beat holds its previous frame.
//   decay: a fixed-size state fades;  predict: the memory is asked what it holds for the key
//   sync … neurons: the neuron-level machines (CTM, CMM);  vpredict, vappend: Trellis's value pass
//   hash and gate: Engram lookup and use. Index and select precede a sparse read.
//   loop2 and loop3 feed the last result through the shared block again.
export const BEAT_ORDER = [
  'focus', 'project', 'decay', 'predict', 'loss', 'gradient', 'append', 'hash', 'recheck', 'vpredict', 'vappend',
  'compress', 'index', 'select', 'expand', 'score', 'softmax', 'read', 'gate', 'waddress', 'erase', 'write',
  'sync', 'attend', 'plastic', 'synapse', 'memory', 'neurons', 'loop2', 'attend2', 'read2', 'loop3', 'attend3', 'mix',
];

export const ease = {
  linear: (t) => t,
  inOut: (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
  out: (t) => 1 - Math.pow(1 - t, 3),
  back: (t) => {
    const c = 1.7;
    return 1 + (c + 1) * Math.pow(t - 1, 3) + c * Math.pow(t - 1, 2);
  },
};

// Eased progress of the sub-interval [a, b] of p.
export function span(p, a, b, e = ease.inOut) {
  if (p <= a) return 0;
  if (p >= b) return 1;
  return e((p - a) / (b - a));
}

export function buildTimeline(list) {
  let t0 = 0;
  const segs = list.map((s) => {
    const seg = { ...s, start: t0, end: t0 + s.dur };
    t0 = seg.end;
    return seg;
  });
  return { segs, total: t0 };
}

export function locate(tl, time) {
  const { segs, total } = tl;
  if (time >= total) return { seg: segs[segs.length - 1], i: segs.length - 1, p: 1 };
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    if (time < s.end) return { seg: s, i, p: Math.max(0, (time - s.start) / s.dur) };
  }
  return { seg: segs[segs.length - 1], i: segs.length - 1, p: 1 };
}

// Condense presentation only. Scenes retain every computed token and state.
export function firstAndLastTimeline(tl) {
  const tokens = [...new Set(tl.segs.filter(s => s.id === 'focus').map(s => s.t))];
  if (tokens.length <= 2) return tl;
  const first = tokens[0], last = tokens[tokens.length - 1];
  const before = tl.segs.filter(s => s.id === 'intro' || (s.t === first && s.id !== 'outro'));
  const after = tl.segs.filter(s => s.id === 'outro' || (s.t === last && s.id !== 'intro'));
  return buildTimeline([...before,
    { id: 'skip', t: last, from: first, skipped: tokens.length - 2, dur: 2800 },
    ...after]);
}

// Both sides of a comparison use the same fade, irrespective of beat durations.
// At the midpoint only the scene underneath the fully transparent frame changes.
export function skipFrame(seg, p) {
  const incoming = p >= .5;
  return {
    id: incoming ? 'focus' : 'mix',
    t: incoming ? seg.t : seg.from,
    p: incoming ? 0 : 1,
    opacity: incoming ? span(p, .58, 1) : 1 - span(p, 0, .42),
    caption: `${seg.skipped} middle token${seg.skipped === 1 ? '' : 's'} processed; continuing with the last token`,
    captionOpacity: span(p, 0, .18) * (1 - span(p, .82, 1)),
  };
}

// Preserve the current beat when changing the viewing option. A hidden middle
// token maps to the start of the final token, never to an unrelated time fraction.
export function remapPlaybackTime(from, to, time) {
  if (time >= from.total) return to.total;
  const { seg, p } = locate(from, time);
  const same = to.segs.find(s => s.id === seg.id && s.t === seg.t);
  if (same) return same.start + p * same.dur;
  if (seg.id === 'skip') {
    const anchor = to.segs.find(s => s.id === 'focus' && s.t === seg.t);
    const previous = to.segs.find(s => s.id === 'mix' && s.t === seg.from);
    return p >= .5 ? anchor.start : previous.end;
  }
  return to.segs.find(s => s.id === 'skip')?.end ?? 0;
}

// Drives the time cursor with requestAnimationFrame.
export class Clock {
  constructor(draw, onChange = () => {}) {
    this.draw = draw;
    this.onChange = onChange;
    this.tl = { segs: [], total: 0 };
    this.time = 0;
    this.speed = 1;
    this.playing = false;
    this.stopAt = null;
    this._raf = null;
  }

  setTimeline(tl, time = 0) {
    this.tl = tl;
    this.seek(time);
  }

  seek(time) {
    this.time = Math.max(0, Math.min(time, this.tl.total));
    this.draw(this.time);
    this.onChange();
  }

  play(stopAt = null) {
    if (this.time >= this.tl.total - 1) this.time = 0;
    this.stopAt = stopAt;
    if (this.playing) return;
    this.playing = true;
    this.onChange();
    let last = performance.now();
    const frame = (now) => {
      if (!this.playing) return;
      const dt = Math.min(64, now - last);
      last = now;
      this.time += dt * this.speed;
      let stop = false;
      if (this.stopAt != null && this.time >= this.stopAt) {
        this.time = this.stopAt;
        stop = true;
      }
      if (this.time >= this.tl.total) {
        this.time = this.tl.total;
        stop = true;
      }
      this.draw(this.time);
      if (stop) this.pause();
      else {
        this.onChange();
        this._raf = requestAnimationFrame(frame);
      }
    };
    this._raf = requestAnimationFrame(frame);
  }

  pause() {
    this.playing = false;
    this.stopAt = null;
    cancelAnimationFrame(this._raf);
    this.onChange();
  }

  toggle() {
    this.playing ? this.pause() : this.play();
  }

  // Play to the end of the current beat (or the next one, if sitting on a boundary).
  forward() {
    const { seg, i } = locate(this.tl, this.time);
    let target = seg.end;
    if (target - this.time < 1 && i + 1 < this.tl.segs.length) target = this.tl.segs[i + 1].end;
    this.pause();
    this.play(target);
  }

  // Jump back to the previous beat boundary.
  back() {
    this.pause();
    const bounds = [0, ...this.tl.segs.map((s) => s.end)];
    const prev = bounds.filter((b) => b < this.time - 30).pop() ?? 0;
    this.seek(prev);
  }
}
