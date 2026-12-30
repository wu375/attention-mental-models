# Reusable primitives

**Primitives never animate on their own.** Each frame, the scene sets every property through `renderState` and the `apply_*` functions. Use `Vec` columns for a list, `Grid` for a matrix and `Net` for a network. Add a primitive only when the memory needs a different shape.

## `el(tag, attrs, parent)` (svg.js)

Creates an SVG element; attributes with `null` values are skipped. All drawing goes through it.

## Colors (svg.js)

- `valueRGB(v, range)` maps a value onto the blue ramp: `LOW` [216,226,245] → `MID` [140,168,226] → `HIGH` [30,56,150]. `range` is the value that gets the deepest color.
- `WEIGHT = '#ee7a12'`: attention weights only.
- `mixRGB`, `rgb`, `WHITE`, `INK`.
- Role colors live in CSS variables (`--q`, `--k`, `--v`, `--o`, `--c`).

## `Vec`: a vector as a column of cells

```js
const v = new Vec(layer, { d: 6, role: 'k', seg: 2 }); // seg: cells per head (0 = no heads)
v.set(values);            // colors; null entries draw as empty dashed cells
v.range = 1.3;            // per-vector color range (default VALUE_RANGE = 2)
v.pos(x, y);              // top-left of what is drawn (also after turning)
v.scale(s);               // uniform scale about the center (values scaled by weight)
v.turn(-90 * e);          // rotate toward lying flat; −90 = flat, first number on the left
v.box                     // { w, h } on screen after turning
v.fade(o); v.show(bool);  // group opacity / display
v.tint(o);                // role outline + letter strength (a role fading in)
v.reveal(fr | [perHead]); // cell fill strength; outlines stay, so unfilled heads read as empty slots
v.segOutline(j | null);   // outline head j (the head currently reading)
v.segRange(j), v.segMid(j), v.heads, v.top()
v.flag('hl' | 'current' | 'cached' | 'ghost', on)
v.setRole('q' | 'k' | 'v' | 'o' | 'x' | 'c'); v.letter.textContent = 'C' // custom letters (Mamba-2: C, B, x)
```

- Cell size is a live module binding: `setCellSize(16 | 12)` **before** building a scene's vectors. 16 is used for single-head and fixed-size layouts, 12 for head variants. A Vec keeps the size it was built with.
- `vecHeight(d, seg)` and `cellY(i, seg)` handle layout math.
- Flags:
  - `current`: the token being processed (ink outline).
  - `hl`: hover highlight across a column.
  - `cached`: a stored entry (no outline, no letter).
  - `ghost`: dashed (rebuilt, guessed, or the empty next slot).

## `Grid`: a matrix state

```js
const g = new Grid(layer, rows, cols);  // rows line up with an upright Vec, columns with a flat Vec
g.range = 0.6 * maxAbs(...);            // per-method range so the ramp is used fully
g.set(M);                               // color = value, fill strength = 0.22 + 0.78·(|v|/range)^0.5
g.columns(w | null);                    // per-column strength (a read weighting columns by |q|)
g.rowWeights(w | null);                 // per-row strength (Trellis: slot weights on value slots)
// To show only some cells (CTM/CMM synchronization pairs), set cells[i][j].style.display = 'none' once after building.
g.flash(o);                             // outline frame while being written
g.pos(x, y); g.fade(o); g.show(bool);
```

Write pattern (StateScene `apply_append`):

1. A second Grid `over` shows `dS` outlined over the state.
2. The state interpolates `lerpMat(before, after, e)`.
3. `over` fades out.

Linear attention's normalizer z is a 1 × d Grid (`zrow`) above the main grid.

## `Net`: a network memory (Titans)

```js
const n = new Net(layer, { d, hidden, rows: { output: 14, hidden: 86, input: 158 } });
n.wRange = 0.8 * maxWeight; n.range = maxHidden;
n.setWeights([W1, W2]);   // each straight line = one weight: color by value, width 0.6 + 2.4·|w|/wRange
n.setHidden(h | null);    // hidden node colors
n.layer(l, o);            // brighten layer l's lines as a signal passes (resting 0.7, active 1)
n.pulse(l, o);            // rose overlay lines for the correction travelling back
n.pos(x, y);
```

- The input and output rows are empty slot rects (`fill: 'transparent'`). Vectors land on them: the key or query flat on the input row, the guess or result flat on the output row.
- The hidden nodes are centered.

## `Camera` and `lerpCam`

- `camera.set({ cx, cy, s })` frames the world: the scene's width × height is centered on (cx, cy) at scale s.
- `lerpCam(a, b, p)` interpolates with log-space zoom.
- Scene camera presets:
  - `camIntro`.
  - `camFocus(t)`: zoomed on token t's split.
  - `camOverview`: the memory work. The head variants share one camera anchored on the output row.
  - `camPoster` / `camPosterAt(s)`: the overview.
  - `camFor(t, b)` picks the preset for a beat.

## `MemoryChart` (chart.js)

```js
const chart = new MemoryChart(svgElement);  // viewBox 220×132
chart.set(onStageSpecs, T);                 // draw all methods' memoryAt lines on one scale
chart.progress([memN, …]);                  // dot at the tokens read so far, per on-stage method
```

- It lives inside the box hover card (`info.chart = true` → main.js appends the SVG).
- New methods appear automatically through `VARIANTS` and `memoryAt`.

## Scene-level building blocks (scene.js / state-scene.js)

These are methods, not classes, but they are the reusable vocabulary:

| block | where | use |
|---|---|---|
| cache box with fading right edge, next slot, name and rate label | `Scene.load`, `_setGrowth(n, opacity)` | any growing list memory |
| closed memory box with name and `fixed size` label | `StateScene.load` | any fixed-size memory |
| row labels | `label()` in `load`, `_rowLabel(text)` | name each row once, left of the first column |
| score and weight labels | `_label(i, text, 'score' or 'weight')` | single-head numbers above keys |
| weight chips | `_chip(h, i, look)`, `_scoreLook`, `_weightLook` | per-head weights, one row per query head, grouped by key/value head |
| wires | `_setWires(i, opacity)` | which key head each query head reads (parallel, pairs, fan) |
| threads | `_setThread(i, t, w, drawn, opacity)` | orange value → output curves (width = weight) |
| flyers | `this.flyers` | weighted value copies travelling along threads |
| notes | `keepNote` (left of the box), `writeNote` (beside the value) | one scalar per beat: `× 0.83`, `× β 0.61`, `÷ 2.14`, `step 0.31` |
| slots | `kSlot`, `outSlot`, `vSlot`, `tSlot` + `_fly`, `_place`, `_flat` | where vectors meet a fixed-size memory |
| poster pieces | `_buildPoster`: title, sub, papers, trails, `flowUp`/`flowTo` arrows; `_flow(path, a, b, 'straight' or 'turn')` | the overview frame |
| hover | `hover(node, info)` in `load` → `describe(info)` | every visible object gets a card |

## CSS hooks worth knowing

- `.vec.role-*`, `.vec.cached`, `.vec.ghost`, `.vec.current`, `.vec.hl`.
- `.cache-box`, `.row-label`, `.box-name`, `.box-rate`, `.mem-note`.
- `.grid .cell`, `.grid-frame`, `.net-edge`, `.net-glow`.
- `.thread`, `.wire`, `.chip`, `.wlabel.score`, `.wlabel.weight`.
- `.flow` + `.arrow-head` (dashed arrows in overviews), `.poster-title`, `.poster-sub`, `.poster-papers`.
- `.tip`, `.tip-chart`, `.chart-*`.
- `.heads` on the world group enlarges labels for the smaller-cell head layouts.
