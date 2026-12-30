# Adding an architecture

**Classify → ground → compute → spec → draw → words → overview → verify → document.** Review a static frame early when introducing a new visual treatment.

## 0. Classify it in the memory / write / read frame

Answer three questions before touching code:

1. **What is the memory?** A growing list, a capped list, a fixed matrix, a network, or something new?
2. **What does a write do?** Append, add, decay then add, correct the error, or take a gradient step?
3. **What does a read do?** Softmax over entries, a matrix-vector product, or a forward pass?

Then choose the path:

| path | when | touch |
|---|---|---|
| A. spec only | attention with a different head layout or cached entry, expressible with `H`, `G`, `dh`, `latent` | `VARIANTS`, captions, box hover text, README |
| B. new fixed-size kind | a matrix state with a new write rule (RetNet, GLA, DeltaNet variants, mLSTM…) | `computeState`, `stateSize`, StateScene beats, notes, captions, `describe` |
| C. new memory shape or behavior | eviction or capping (sliding window, sinks), selection (NSA, MoBA), a new memory object | a Scene/StateScene extension or subclass, maybe a new primitive in svg.js, new beats in `BEAT_ORDER` |

If a method needs a different layout, discuss how to preserve comparisons across methods before building it.

## 1. Ground it in the paper

- Find the original paper (arXiv) and read the equations that define the recurrence or attention pattern. If the paper skips a practical step (Mamba-2's discretization), read the official reference code and say so in the comment.
- Record in the comment block above `computeState` (or above `compute`):
  - The paper and the equation numbers.
  - The exact update you implement, in one or two lines.
  - What you leave out (short convolutions, output gates, norms, D·x skips, chunking).
- Apply the activations the paper uses (SiLU on q, k, v; L2-normalized keys and queries; elu + 1 feature maps; softplus/sigmoid gates). Skipping them can blow the numbers up: Mamba-2 without SiLU produced huge outputs.
- Reuse the d = 6 projections (`makeWeights`, H = 1 → seed 7), so only the memory differs from its neighbors. New data-dependent gates use the `rng(41)` gate vectors (`wa`, `wb`, `we`, `wt`; add more the same way).
- Add a `papers` entry for every paper the method rests on (the label is "Author et al., year"; a predecessor can be labeled "DeltaNet: Yang et al., 2024").

## 2. Compute (`js/model.js`)

Return one step per token with **everything the animation will interpolate**. Scenes never compute math.

Path B template (a matrix state):

```js
case 'mykind': {
  q = l2norm(q.map(silu));            // per paper
  k = l2norm(k.map(silu));
  v = v.map(silu);
  const a = Math.exp(-0.6 * softplus(g(W.wa, -0.4, x)));   // decay gate (if any)
  const beta = sigmoid(g(W.wb, 0.4, x));                    // write strength (if any)
  const Sd = matScale(S0, a);                               // after decay (Sd = S0 when none)
  const pred = matvec(Sd, k);                               // only if it predicts first
  const err = sub(v, pred);
  const dS = matScale(outer(err, k), beta);                 // what the write adds: d_v × d_k
  S = matAdd(Sd, dS);
  return { word, x, q, k, v, a, beta, S0, Sd, pred, err, dS, S, o: matvec(S, q) };
}
```

The field names are the contract with StateScene:

- `S0`, `Sd`, `dS`, `S`, `o`: always.
- `a`: gated kinds.
- `pred`, `err`: predicting kinds.
- `z0`, `z`, `den`: a normalizer.

Then update the memory accounting:

- `stateSize(spec)`: count every number kept, including normalizers and optimizer state (Titans counts its momentum).
- `cachePerToken(spec)` for lists. For a capped list, `memoryAt` must cap: `Math.min(n, window) * perToken`.
- `memoryAt(spec, n)` drives the chart and labels. Keep it honest.

## 3. Spec (`VARIANTS`)

```js
{
  id: 'mykind',                 // short, URL-safe; used by ?v= and compare
  group: 'recurrent',           // data only
  family: 'state',              // fixed-size memories only
  kind: 'mykind',               // StateScene branch
  name: 'Canonical Name',       // what ML people call it
  abbr: 'ABC',                  // '' if none; shown muted after the name
  sub: 'one plain line on what is special',
  papers: [{ label: 'Author et al., 2025', url: 'https://arxiv.org/abs/…' }],
  H: 1, G: 1, dh: 6,
}
```

The position in `VARIANTS` is the navigator order. Keep families together, roughly in publication order, so the progression reads top to bottom.

## 4. Draw

**Path A:** nothing to draw. Check that `Scene` handles it:

- Heads are slices.
- Wires show which key head each query head uses (`kvHead`).
- The cache column height is the cached numbers.

**Path B (a grid):** StateScene already places the key below and the value on the right, writes `dS` over the grid, and reads with columns weighted by |q|. Add the kind to:

- `this.gated` (has a decay beat) and/or `this.delta` (has a predict beat) in `load`.
- Notes: the `keepNote` text in `apply_decay`; the `writeNote` text in `apply_append` (`× β …`, `× Δ …`); any read note in `apply_mix` (linear's `÷ den`); the same notes in `drawOverview`.
- Letters, if the paper renames q, k, v (Mamba-2 relabels them C, B, x).
- Extra state, if any. Follow linear's `zrow` pattern: a small Grid above the main grid, with the box grown to fit (`boxR`).

**Path C:** follow these rules.

- Keep the shared rows, the box's left edge and the beat names. Put a new beat into `BEAT_ORDER` at its place in the flow, so compare stays aligned. `drawBeat` holds frames for methods without it.
- A new primitive goes in `svg.js` with the same contract as Vec, Grid and Net:
  - `constructor(parent, opts)` builds once.
  - Setters (`set`, `pos`, `fade`, `show`, plus semantic ones like `columns`, `layer`, `pulse`).
  - Never animates by itself.
  - Has a per-instance color `range`.
  - Colors values on the blue ramp.
  - Empty slots use `fill: 'transparent'`.
- Define where vectors meet the memory with slots (`kSlot`, `outSlot`, `vSlot`, `tSlot`) rather than ad hoc positions.
- `renderState(t, b)` must set every new object's full state for "after beat b". Apply functions only animate the change.
- Reset every per-method field at the top of `load`, because the scene object is reused across methods of the same class.
- For a sliding window, the following design illustrates how to show eviction.
  - The cache box keeps a fixed width of W columns.
  - On append, the oldest entry fades out as the new one lands.
  - The box's fading right edge stays, and its left edge gets a matching fade (entries leaving).
  - Label: `keeps last W`.
  - `memoryAt` is capped; the chart line bends flat at W.

## 5. Words

- **Captions:**
  - Path A adds a `FIRST[spec.id]` entry in scene.js (project, append, score, softmax, mix, outro; plus expand if used).
  - Path B/C adds `FIRST[kind]` in state-scene.js, and `LATER_KIND[kind]` overrides when the generic short phrase is wrong.
  - Write one idea per beat as a full plain sentence for the first token. Later tokens get two to five words.
  - The outro is the takeaway, contrasting with the previous architecture ("Fade, then correct: a key seen again is overwritten instead of piling up").
- **Hover cards** (`describe`): every new object kind gets a case. Box cards must stay true: Path A adds its line to the `what` table in Scene's `case 'box'`. Check the existing cards (q, k, v, S, pred, err, out, so, box) still read correctly for the new kind.
- **Box label.** Use `grows N per token` for expanding caches and `fixed size` for fixed memories. Describe other policies, such as eviction, in their own terms. See [Memory size and growth](background.md#memory-size-and-growth).
- **Style:** no italic, no uppercase, no "·". Typographic quotes around words. Real subscripts. Explain every symbol.

## 6. Overview

- `drawOverview` shows the read of the chosen token with every part visible: trails and arrows from the token to q, k, v; arrows from k and v to the memory; the query at the memory; the result and an arrow to its output.
- Arrows must not cross labels. Route the output arrow from the result's right side when the output column is to the right (see StateScene).
- Check the fit at 6 and 10 words, alone and in compare next to an attention method (it should show the same token).

## 7. Verify, then document

- Run [verification.md](verification.md) in full.
- README:
  - Add a table row (method, paper, what differs / memory, numbers here).
  - Update the grounding notes (what is left out).
  - Update any section the change touched.
- Update the [status table](background.md#status) and document new [primitives](primitives.md).
- Record reusable [design rules](design-principles.md) and [troubleshooting steps](pitfalls.md). Explain the technical reason for each rule. Omit conversation quotes, personal details and development diaries.
- Commit only when requested.

## Checklist

- [ ] Classified (memory / write / read), path chosen
- [ ] Paper(s) read; equations cited; omissions listed in model.js
- [ ] `compute`/`computeState` returns every interpolated field; numbers stay in a sane range
- [ ] `stateSize` / `cachePerToken` / `memoryAt` honest; chart line looks right
- [ ] `VARIANTS` entry: canonical name, abbr, sub, papers, placed in order
- [ ] Beats: reuse first; any new beat added to `BEAT_ORDER`
- [ ] `renderState` sets full state; `load` resets per-method fields
- [ ] Captions (first token and later tokens) and the outro; hover cards for every new object; box card true
- [ ] Overview fits at 6 and 10 words, alone and in compare, on first load and after switching
- [ ] No console errors (from this page load); nothing overflows
- [ ] README and skill updated
