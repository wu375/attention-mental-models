# Design principles

## 1. One stage for every architecture

Time runs left → right (one column per token). Data flows bottom → top. Rows from the bottom up:

| row | attention (`Scene`) | fixed-size memory (`StateScene`) |
|---|---|---|
| words + token vectors x | `Y.tok`, `Y.word` | same rows (`Y.tok = 740`, `Y.word = 878`) |
| the current token, split into q, k, v | `Y.split` | `Y.split = 600` |
| memory | cache box: keys, weights lane, values (+ latents for MLA) | one closed box near the horizontal center (`gy = 337`): a grid or a network |
| output o | `Y.out = 20` | `Y.out = 20` |

- Only the memory row differs between architectures. The eye learns to look there.
- Fixed-size memory sits near the horizontal center, beside a narrow, taller explanation bubble on the right. The bubble is 460 units wide alone and 340 in comparison; overview projections stay to its left. The shared vertical rows remain aligned.
- Row labels sit to the left, right-aligned, muted serif ("output", "values", "weights", "keys", "latents", "rebuilt keys", "rebuilt values").
- The head variants share one camera anchored on the output row, so cache sizes compare at the same scale when switching.

## 2. Visual language

**Vectors** are columns of cells. The blue ramp runs from pale for low values to deep blue for high values (`valueRGB`, `VALUE_RANGE = 2`). It has no separate sign indicator. If sign needs to be shown, use a slate-to-blue scale to keep warm colors available for attention weights. The outline and letter identify each vector’s role.

| role | meaning | outline / letter color |
|---|---|---|
| x | token vector | ink when current |
| q | query | `--q` #8a63f0 |
| k | key | `--k` #1c9e8f |
| v | value (rose, distinct from orange weights and teal keys) | `--v` #c2417f |
| o | output | `--o` #3a4fd0 (current only) |
| c | MLA latent | `--c` #5f7a8c |

- **Heads** are slices of a column: groups of cells with a gap (`SEG_GAP`). Token vectors have no gaps because they have no heads.
- **Cache column height = numbers stored per token.** Smaller caches look smaller.
- **Stored** vectors (`cached` flag) drop the outline and letter. **Rebuilt or guessed** vectors (`ghost` flag) have a dashed outline: MLA's rebuilt keys and values, a memory's prediction.
- **Future tokens** are dimmed to 0.22 (`DIM`).
- **A matrix state** is a grid of cells: rows line up with an upright vector (the value side), columns with a flat vector (the key side). Cell strength (opacity) follows |value|, so an empty state looks empty and decay visibly fades it.
- **A network memory** is a plain stacked MLP: input cells at the bottom, hidden nodes in the middle, output cells at the top, straight lines for weights. Line color = weight value, line width ∝ |weight|.

## 3. Color

- **Blue ramp for every value.**
- **Orange `#ee7a12` only for attention weights:** percentages, weight chips, value→output curves.
- Draw orange curves from each value to the output. Their width shows the weight printed beside the value.
- Gray for raw scores (darker = higher within the head).
- Rose (the value color, translucent) for a backward learning pulse in the network.
- Muted gray for structure: box borders, flow arrows, labels.
- No glows, gradients or blur for decoration. The only gradient is the mask that fades the cache's right edge, which carries meaning: "continues".
- No purple for weights; purple is the query role color.
- Fixed-size memories use per-method color ranges (`range` on Vec, Grid, Net) so each uses the full ramp. Attention variants share `VALUE_RANGE`.

## 4. Text

- **Canvas font:** serif (`--serif`: Iowan Old Style, Palatino, Georgia). UI chrome uses the system sans.
- No italic, no uppercase, no "·" separators. Use typographic quotes around words: “the”.
- Use short labels where the thing is. Keep the defining write rule, equations and beginner explanation visible in recurrent overviews and relevant beats; hover cards supply additional detail.
- Canonical names: `fullName(spec)` = "Name (ABBR)". The one-line `sub` says what is special, in plain words ("query heads share keys and values in groups").
- **Captions:** one idea per beat.
  - First token: a full sentence (`FIRST[kind][beat]`).
  - Later tokens: a short phrase (`LATER`, plus per-family overrides). Recurrent methods explain the first two tokens fully: the first starts from empty memory, the second demonstrates retention.
  - Focus: "Tokens are processed one at a time", then `Next: “word”`.
  - Outro: a one-line takeaway that sets up the next architecture.
- **Hover cards** (`describe` returns `{ title, html, chart? }`):
  - Title names the object: `Key vector of “cat”`, `Weight of “the” in head 2`.
  - Body is 1–3 plain sentences: what it is, how it was computed, why it matters.
  - Equations use `<sub>`/`<sup>`, and every symbol is explained.
  - No dumps of vector numbers. Scalars that matter (a gate value, a weight) are fine.
- Number formats: scores with a real minus sign `−0.58`; weights as whole percentages `41%`; retention as a percentage (`retain 83%`), with actual before/after numbers and gate values in the write guide. Explain multiplication as moving every stored number toward zero, without deleting cells.

## 5. Motion (explainer-video rules)

- **Time is the only state.** Every frame is `renderState(previous beat end) + apply_<beat>(p)`.
- **Mechanism before words:** a highlighted value–key pair becomes a cell; the assembled product moves into the main memory. Prediction gaps retain their identities as they become loss squares. A backward wave precedes the weight update, then the same key is re-read to show its consequence.
- **One idea per beat**, with its caption. Inside a beat, `span(p, a, b)` stages sub-phases so one thing moves at a time, then holds.
- **Entrances rise and fade in; exits fade.** Objects persist and morph rather than pop. x is copied, then each copy morphs into q, k or v; a value flies to the box and fades into the write.
- **Camera:**
  - Zoom in on the current token for focus/project (`camFocus`).
  - Ease back out for memory work (`camOverview`, `_settleCam`).
  - Zoom interpolates in log space (`lerpCam`), so in and out feel symmetric.
- **Pacing:** explanation quality takes priority over equal playback lengths or synchronization. Attention keeps its existing pace; recurrent methods explain the first two tokens at full pace, then use 0.7. Titans gets separate loss and gradient beats and a longer weight-update beat. Base durations live in `MS` per scene. Skip first-token grid decay because the memory is zero.
- **Beat order is global** (`BEAT_ORDER`): focus, project, decay, predict, loss, gradient, append, recheck, expand, score, softmax, mix. Compare mode can align these beats; individual methods have their own durations and omit irrelevant beats.

## 6. Shared beats and their meaning

| beat | what happens | who has it |
|---|---|---|
| focus | next token highlighted, camera moves in | all |
| project | x copies morph into q, k, v (MLA: q, c) | all |
| decay | every stored number is multiplied by retention; show old → retained → updated snapshots and explain what changes | Mamba-2, GDN |
| predict | key into the memory; prediction appears; target value arrives (GDN also forms its error here) | GDN, Titans |
| loss | compare the predicted value to the same token’s value target; show squared-error loss | Titans |
| gradient | differentiate the loss; a backward rose pulse shows actual gradient magnitudes before any weights move | Titans |
| append | attention: key and value land in the next slot. Grid: outlined v kᵀ (or β err kᵀ) appears over the grid, then adds in. Network: update each weight using the gradient, momentum and decay | all |
| recheck | read the same key after the update; fixed target ticks and moving prediction dots show what changed; no second learning step | GDN, Titans |
| expand | latents expand into dashed per-head keys and values | MLA |
| score | the query sweeps the keys; scores appear (gray) | attention |
| softmax | scores → orange weights; values shrink and fade by weight | attention |
| mix | attention: orange curves value → output, weighted copies fly in. State: the query reads (grid columns weighted by \|q\|, or a forward pass), and the result flies up to the output | all |

Add a beat only when an idea genuinely needs its own moment. Put it in `BEAT_ORDER` where it belongs in the flow.

## 7. The overview (the poster frame)

Each method opens on a static, titled frame that shows the whole architecture at once:

- **Header:** title (`fullName`), the `sub` line, and paper links.
- **Explanation bubbles:** full reference bubbles belong in the overview. In playback, use a short callout beside an actual operation; build cells, move prediction dots, form loss squares and change weights. Equations stay visible without a paragraph competing with the animation.
- **Explanation order:** start with fixed-size memory retaining context, then show each token’s update rule and equations, then explain how the query reads it. Avoid “add an association” as an unexplained opening.
- **Defining write rule visible:** linear adds an association; Mamba retains then adds; GDN retains then corrects its prediction; Titans learns a key → value association by test-time gradient descent. Use computed snapshots, not generic repeated memory boxes.
- **Every major part visible:** projections (faded trail copies where q, k, v split off), dashed flow arrows (token → each projection → where it went), the memory, the read, and the output it produced.
- **The token shown:**
  - Attention: the most spread-out read (at least the third token), so weights land on several entries.
  - Fixed-size memory alone: the third token, so arrows stay short.
  - Next to an attention method: the same token as that method.
- **It must fit the frame** for sentences up to 10 words, on first load and after switching from any other method.
- **In compare,** both sides show the same token at the same zoom (the taller layout sets the zoom).
- Playing, stepping or scrubbing leaves the overview; `o` returns to it.

## 8. Memory indicators

- **Cache box (growing):**
  - It is solid up to the last stored column, then its right edge fades out over a half-visible empty next slot (dashed cells) where the next entry will go.
  - Its name carries a short label: `KV cache (grows 8 per token)`, or `latent cache (grows 4 per token)`.
- **State box (fixed):** a closed box with the name `memory` for linear attention and Titans, `state` for Mamba-2 and Gated DeltaNet, followed by `(fixed size)`.
- **Hover the box or its name:** a card that explains what each token adds (or why the size never changes), with the running total and the memory-vs-tokens chart.
  - All methods are on one scale.
  - Methods on stage are blue (with a dot at the tokens read so far and a dashed line ahead). Others are faint.
  - A cache is a straight line; a fixed memory is flat.
- **Memory counts.** Use the demo’s specific dimensions when displaying numbers. See [Memory size and growth](background.md#memory-size-and-growth) for how the per-token counts differ across methods.

## 9. Navigation and compare mode

- Use a single scrolling navigator with paper links beneath each method. Start with “Vanilla attention”. Keep group labels in the data and omit headings and dividers from the list.
- Pick two methods in the navigator (compare → pick two), or open `?compare=a,b`.
- One merged timeline:
  - Each beat lasts as long as the slower side needs. The faster side finishes and holds.
  - A beat only one side has holds the other side's previous frame.
- Panels are 760 wide. Layouts must work at that width (the pitch clamps lower when `W < 1200`).
