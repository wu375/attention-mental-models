// CSA and HCA share the same scene. A read contains completed summaries
// first and individual recent positions last, in the order the query visits.
export const range = block => `${block.start + 1}–${block.end + 1}`;
export const summaries = step => step.read.filter(item => item.id != null);

// Follow every source row into the pooled vector, then its cache slot.
export const poolSummary = block => (s, u) => {
  if (u < .36) return block.parts.map((_, j) => s.poolInputs[j].v);
  return u < .92 ? s.pooled : s.bank[block.id].v;
};

export function compressed(scene, t) {
  const step = scene.steps[t];
  const { read, blocks } = step;
  const chosen = summaries(step);
  const newest = (s, u) => u < .86 ? s.fk : s.local[t].v;
  // At the start of a softmax the score labels fade out. Keep the
  // connection on the vector until the corresponding share is visible.
  const share = (s, u) => {
    const e = s._entry(read[0]);
    return u < .48 ? e.v : e.w;
  };
  const withSink = (s, u) => u < .48 ? share(s, u) : [share(s, u), s.sinkWeight];
  const mix = (s, u) => {
    const e = s._entry(read[0]);
    return u < .36 ? e.v : u < .85 ? e.flyer : s.O[t];
  };
  return { step, blocks, chosen, newest, share, withSink, mix };
}
