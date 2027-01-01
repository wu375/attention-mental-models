# Code architecture

Plain ES modules, SVG and no dependencies. Served by `serve.py` (`Cache-Control: no-store`).

```
index.html       nav, #stage (1200×900 viewBox), #compare (two 760×900 panels), caption, bottom bar, #tip
style.css        all styling: role colors, cells, boxes, labels, nav, tooltip, chart
serve.py         local server without caching (stale modules break the page otherwise)
js/math.js       vector/matrix helpers, seeded RNG (mulberry32), activations (silu, softplus, elu1, sigmoid, l2norm…)
js/model.js      VARIANTS specs, weights, compute() / computeState(), memory accounting
js/timeline.js   BEAT_ORDER, ease, span(), buildTimeline(), locate(), Clock
js/svg.js        primitives: el(), colors, Vec, Grid, Net, Camera, lerpCam
js/scene.js      Scene: attention layout, beats, overview, hover text (describe)
js/loop-*.js     LoopScene and model, same projections with separate pass histories
js/dsa-*.js      DsaScene and model, sparse selection on the MLA path
js/compressed-*.js CompressedScene and model, shared pooling with separate CSA and HCA reads
js/engram-*.js   EngramScene and model, suffix tables and context gate
js/state-scene.js StateScene extends Scene: fixed-size memory layout and beats
js/slot-scene.js SlotScene extends Scene: Trellis's two slot memories (rows = slots)
js/neuron-model.js CTM and CMM computations, LayerNorm/RMSNorm/GLU helpers
js/neuron-scene.js NeuronScene extends Scene: CTM, CMM and Plastic CTM (window, neuron models, synchronization, synapse)
js/cell-scene.js  CellScene extends Scene: LSTM (gates, cell c, output h)
js/tape-scene.js  TapeScene extends Scene: NTM (memory rows, read and write weight columns, r)
js/ntm-model.js   NTM computation (paper eqs. 2-9, Collier & Beel step order)
js/write-motion.js WriteMotion: beat-driven outer products, signed prediction gaps, squared loss, update contributions
js/write-guide.js WriteGuide: computed write snapshots, equations and explanations alongside fixed-size memories
js/chart.js      MemoryChart: memory vs tokens read, shown in the box hover card
js/layout.js     compact and wide layouts, gallery visibility, overview bounds and touch zoom
js/guides/       one registry, shared chapter helpers and one script per supported pair
js/guide-player.js   timing, cameras and paired highlights for guided comparisons
js/guide-canvas.js   shared SVG and two live, clipped scene viewports
js/link-path.js      route each comparison through the space between views
js/main.js       method selection, compare, navigator, scrubber, keys, tooltip, window.attn
```

## Data: `js/model.js`

- **`VARIANTS`** (navigator order) holds one spec per method:

  ```js
  {
    id: 'gqa',                 // URL ?v=gqa, caption tables key on it
    group: 'softmax',          // 'softmax' | 'recurrent' | 'neurons' | 'classic' (data only; not rendered)
    family: 'state',           // fixed-size memories: 'state' (StateScene), 'slots' (SlotScene), 'neurons' (NeuronScene), 'cell' (CellScene), 'tape' (TapeScene); main.js picks the scene class from it
    kind: 'gdn',               // 'linear' | 'mamba2' | 'gdn' | 'titans' | 'trellis' | 'ctm' | 'cmm' | 'pctm' | 'lstm' | 'ntm'
    name: 'Grouped-query attention', abbr: 'GQA',
    sub: 'query heads share keys and values in groups',
    papers: [{ label: 'Ainslie et al., 2023', url: 'https://arxiv.org/abs/2305.13245' }],
    H: 4, G: 2, dh: 2,         // query heads, key/value heads, head size (d = H·dh = 6)
    latent: 4,                 // MLA: cached latent size
    hidden: 4,                 // Titans: hidden layer size
  }
  ```

- **`makeWeights(spec)`** builds seeded weights, so every method is reproducible:
  - H = 1 methods share seed 7 (the vanilla weights), so all fixed-size memories see the same q, k, v before their own activations.
  - Head variants share seed 11 (the same queries everywhere; G key/value heads sliced from the same full matrices). MLA adds seed 23.
  - Fixed-size memories add gate vectors from seed 41 (Titans also gets W1, W2).
- **`compute(words, spec, W)`** returns one step per token.
  - Attention steps: `{ word, x, q, k, v, c, scores[h][i], w[h][i], o }`.
  - The `families` registry routes loop, DSA, compressed attention and Engram to dedicated model modules. Their steps contain pass snapshots, selected indices, completed groups or hash lookups. Scene classes are registered in `SCENES` in main.js.
  - Matrix and network memories go through `computeState`. Steps carry the before/after states the beats interpolate between: `S0` (before), `Sd` (after decay), `dS` (the write), `S` (after), plus kind-specific fields (`a`, `dt`, `beta`, `pred`, `err`, `z0`, `z`, `den`, `W0`, `W`, `h`, `hq`, `eta`, `theta`, `alpha`). Titans also returns `grad`, `loss`, `lossAfter`, `gradientStepNorm`, and `updateNorm` for the learning explanation.
  - **Precompute everything the animation needs.** Scenes only interpolate between precomputed values.
- **Memory accounting:**
  - `cachePerToken(spec)` applies to constant growth. Count the DSA index key and each independent loop pass.
  - `stateSize(spec)` = d² (+ d for linear's z), or for Titans 2·(2·d·hidden).
  - `memoryAt(spec, n)` gives the context size at each integer token boundary. The chart connects consecutive samples to show completed groups and bounded windows, interpolating only the in-progress segment.
- **Other helpers:** `kvHead(spec, h)` maps a query head to its key/value head. `fullName`, `variant(id)`, `isState`, `tokenize` (up to 10 words), `embed` (seeded per word, so a repeated word repeats its vector).

## Engine: time is the only state

- `Clock` (timeline.js) owns `time`. `seek`, `play`, `forward` (to the end of the beat) and `back` (to the previous boundary) all end in `draw(time)`.
- `buildTimeline(list)` lays segments `{ id, t, dur }` end to end. `locate(tl, time)` gives `{ seg, p }`.
- The controller owns the presentation timeline. `firstAndLastTimeline()` keeps intro, first-token beats, a 2.8-second `skip`, last-token beats and outro. Scene timelines and computed steps stay complete. `skipFrame()` fades the first token’s completed read to zero, switches to the state before the last token while invisible, then fades in. Draws outside the gap reset world opacity. Comparison uses the same gap on both sides, retaining each beat’s `own` durations. `remapPlaybackTime()` preserves the current beat when changing the option.
- `Scene.draw(time)` → `drawBeat(id, t, p)`:
  - `intro` → `renderState(0, -1)` + `applyIntro(p)`.
  - Beat b of token t → `renderState(t, b - 1)` (or the previous token's last beat when b = 0) + `this['apply_' + id](t, p)`.
  - A beat id this method lacks (compare) → `renderState` at its previous beat in `BEAT_ORDER`, and no caption.
  - `outro` → `renderState(T - 1, LAST)` + `applyOutro(p)`.
  - Returns `{ caption, captionOpacity }`.
- **`renderState(t, b)` must fully reset every object it owns** (position, scale, fade, visibility, flags, notes). Apply functions then only move what the beat moves. This makes any frame reachable by seek.
- `span(p, a, b, ease)` gives eased progress of the sub-interval [a, b]. Every apply function is a set of spans: arrive, act, hold, leave.

## Scenes

- **`Scene`** (scene.js) is attention: `load(steps, spec)` builds layers, vectors, the cache box, labels, chips, wires, threads, the poster and the timeline, and returns the timeline.
  - Layout constants are in `load` (`Y.*`, `pitch`, `x0`, cell size 16 for single-head and 12 for heads).
  - Beats: `apply_focus/project/append/expand/score/softmax/mix`, `_mixHeads` for heads taking turns.
  - Overview: `_buildPoster`, `drawOverview(t, cam)`, `posterToken`, `camPoster`, `camPosterAt`.
  - Hover: `_hover` → `describe(info)` → `onHover`. Hovering an output while paused calls `_inspect(i)` (redraws that token's read).
- **`StateScene extends Scene`** (state-scene.js) is fixed-size memory. It reuses Scene's helpers (split positions, cameras, focus/project beats, poster arrows) and overrides `load`, `caption`, `renderState`, the memory beats, the overview and `describe`.
  - **The memory slots, the core of the grammar:**
    - `kSlot`: where the key or query lands (flat, below a grid, or as the network's input row).
    - `outSlot`: where a guess or the read result appears (right of a grid, upright; or the network's output row, flat).
    - `vSlot`: where a value lands to be written (= `outSlot`).
    - `tSlot`: where the real value waits beside a grid prediction, or above the network prediction.
  - `_memory(t, b)` sets the grid or network to the state after beat b. `_done(id, b)` tests "has beat id happened".
  - Beats: `apply_decay`, `apply_predict`, `apply_loss`, `apply_gradient`, `apply_append`, `apply_recheck`, `apply_mix`, plus helpers `_fly`, `_place`, `_flat`, `_settleCam`, `_colWeights`.
- `WriteMotion` is rebuilt by `load`; `draw(step, beat, progress)` resets visible panes and derives all geometry from time. `weightsDuringUpdate` is shared with StateScene so the illustrated contributions and actual network agree. `recheck` is a forward pass on the same key after writing, with no second update. GDN and Titans steps provide `predAfter`, `loss` and `lossAfter`; Titans also provides `hAfter`, `updateParts` and one `weightFocus`.
- `WriteGuide` is rebuilt by `load`, uses the same step data and Grid/Vec primitives, and changes its explanation by beat. Its three snapshots share a color range. It is shown in overviews and supplies hover details during playback. WriteMotion occupies the same region during the relevant beats.
- **Scene reuse:** `sceneFor(old, stage, spec)` in main.js keeps the scene object if the class matches and replaces it otherwise. One `StateScene` is reused across linear, Mamba-2, GDN and Titans, so **`load` must reset every per-method field** (`this.net = this.grid = this.over = this.zrow = this.rows = null`).

- **`SlotScene`** (slot-scene.js, Trellis): key memory and value memory side by side, rows aligned as slots, the slot code α between them. Beats: focus, project (q, k, v and α split off together), predict / append (key pass), vpredict / vappend (value pass), score (q → slot weights s), mix (s weighs value rows via `Grid.rowWeights`). Steps carry `kp` / `vp` (pred, err, u, retained, next, loss, lossAfter), `MK0`, `MK`, `MV0`, `MV`, `yhat`, `sw`.
- **`NeuronScene`** (neuron-scene.js, CTM and CMM): the window grid with an empty slot to its right where the synapse output waits; the window shifts left one column as it joins. Per-neuron model glyphs, z (upright and as a flat copy above the synchronization grid), a neuron × neuron synchronization grid showing only the chosen pairs. CTM steps are internal **ticks**, not tokens: its tokens row is the fixed input (all lit) with keys and values above, and its outputs sit at `outX(t)` labelled by tick. Beats: CTM sync, attend, synapse, neurons, mix; CMM focus, project, synapse, memory, neurons, mix; Plastic CTM focus, project, plastic (a copy of the full synchronization grid shrinks into the synapse), synapse, neurons, mix (row 1 of the grid, the read-out, is outlined). Flags `this.ctm`, `this.cmm`, `this.plastic`: test the one you mean, since the scene object is reused across the three. Compare with a token method is allowed but CTM's ticks do not correspond to tokens; past its last tick the shorter side holds its final frame (`drawBeatClamped` in main.js).
- **`CellScene`** (cell-scene.js, LSTM): the split makes f, i, g, o (role `gate`, neutral outline); the box holds c and h. Beats: focus, project (the previous h comes down to join x), decay (f flies beside c with its keep percentage beside each number; c ← f ⊙ c), append (i ⊙ g forms and slides into c), mix (o reads tanh(c) into h, which flies up). Steps: `h0`, `c0`, `i`, `f`, `g`, `o` (the output gate, not the output), `cf`, `ig`, `c`, `tc`, `h`.
- **`TapeScene`** (tape-scene.js, NTM): the memory Grid (rows = memory rows), an orange weight column left (write head) and right (read head) with percentages, the word that wrote each row (write weight ≥ 50%) at the far left, and r lying flat above. Both keys land flat below the grid. The split makes q (read key), k (write key), e (erase, role `gate`), a (add, role `v`). Beats: focus, project (the last r comes down to join x), score (read addressing: content → interpolate → shift → sharpen, one note per stage), read (rows dim by weight, r forms), waddress (the same four stages for the write head), erase, write, mix. Steps carry `read` / `write` with `prev`, `sim`, `wc`, `wg`, `wt`, `w`, `k`, `beta`, `g`, `s` (−1, 0, +1), `gamma`; plus `M0`, `Me`, `M`, `r`, `rPrev`, `e`, `a`, `y`.
- New beat ids in `BEAT_ORDER`: `vpredict`, `vappend` (Trellis), `read`, `waddress`, `erase`, `write` (NTM, after `score` so the read comes before the write), `plastic` (Plastic CTM) and `sync`, `attend`, `synapse`, `memory`, `neurons` (CTM/CMM), all before `mix`, so every method's output appears on the same beat in compare. LSTM reuses `decay` and `append`, so in compare its forget gate lines up with Mamba-2's retention.

## main.js

- `selectMethod(id)`: `memory.set([spec], T)` **before** `clock.setTimeline(scene.load(...))`, then `afterLoad` (ticks, nav, title, URL).
- `enterCompare(a, b)`: loads both sides, then `mergedTimeline` (per-beat `own` durations; the merged duration is the max of the two). `drawCompare` maps merged progress to each side's own progress.
- Overview mode: `overview = true` draws `scene.drawOverview()`. `walk(action)` leaves it.
- Tooltip: `showTip(info)` renders `title` + `html` and appends the chart SVG when `info.chart`. Keep it within the viewport.
- Navigator: `buildNav` / `renderNav`. The compare picking state lives in `picking`.
- `window.attn = { clock, scene, sides, walk, overview, compare }` for inspection and frame export.

## Responsive layout

The phone layout uses the same renderer. Portrait solo views select the existing 760-unit scene geometry. The overview uses the transformed world bounds, then playback restores the original viewBox. When the width changes, rebuild the solo scene from the current steps and redraw at the existing clock time. Comparison scenes stay at 760 units and change orientation through CSS. Keep the drawer controls and the quick guide switch in sync.

## Guided comparisons

- The same registry in `js/guides/index.js` powers the picker, switch and deep links. A script receives two loaded scenes in canonical order and one zero-based token index. Write captions using method names so reversing the panels only requires swapping the two views and endpoint selectors.
- `startLesson` saves the ordinary timeline, cursor and overview flag once. Choosing another token rebuilds only the chapters. Turning the switch off restores the saved state. Loading a new sentence rebuilds both sets of model steps.
- Use `chapter`, `view` and `hold` from `parts.js`. Each view samples an existing beat over a specified interval. A focus callback returns the visible SVG nodes or vectors to outline. Use the actual step values for labels, including when the prefix has just one token.
- End each chapter with `link(label, first, second, kind)` after the optional duration. The selectors receive a scene and local beat progress. Return a visible SVG node or vector, or an array when several components share a counterpart. Use `same` for matching data, `different` for a contrast, and the default `compare` for analogous roles. Use one short shared label or a pair of terms such as `['4 keys', '1 key']` to switch their order with the panels.
- `guideCanvas` moves the original stages into a single SVG while a guide plays. HTML frames still handle layout and panning. Measure pins in canvas coordinates after the views settle. Keep connector strokes separate from each method’s own data flow.
- `makePlayer` samples both beats before measuring highlights in screen coordinates. Put shared camera adjustments here, keeping the scene usable in solo playback. Recompute every frame from timeline time so direct seeks work in either direction.

## Conventions

- Comments explain why and what a block draws, often with a small ASCII diagram at the top of a scene file. Keep those diagrams current.
- Layer order in each scene: title, poster, labels, box, threads, lane, wires, cache, outputs, tokens, flyers, floaters. Later layers draw on top.
- Per-scene SVG ids (gradients, masks) must be unique (`UID`), because several scenes share one document in compare mode.
- Use distinct CSS class names for SVG layers and page elements. The `mem-layer` class keeps the memory drawing independent of card styles.

## Linear attention write/read timing

`linearWrite(p)` in `write-motion.js` supplies shared product-flight, S-addition, key-flight and z-addition progress to both the lens and `StateScene`. S changes only after the product arrives; z changes only after the key arrives. `linearSweepCell(p, d)` visits three columns in each of two rows. Completed example cells persist before the remaining product fills. The first-token append/read durations are 16/10 seconds. The linear read lens renders computed S q, zᵀq and the output; source memory frames flash at the matching stages. All phases reset correctly on reverse seek.

`Vec({ keepLabel: true })` keeps its label upright through rotation. Only linear-attention query/key vectors opt in; the lens key positions its label above the horizontal row to avoid the value label.

- Gated write walkthroughs: `WriteMotion.retentionPane` compares S0 with the animated Sd on the same color range. GDN's first 32% of append shows signed error/correction bars at a stable sentence-wide scale. `productProgress(kind,p)` is shared by the lens and main state so the correction cannot reach memory early. All grid writes sweep components before the completed matrix flies into memory. GDN append lasts 16 seconds; gated retention lasts 8.5 seconds before later-token pacing.
