# Attention mental models

Minimal animated explainers for attention-style layers on a white canvas. Start with a token projecting to a query, key and value. Then follow how different layers store, retrieve and transform context as more tokens arrive.

Methods are listed in the floating navigator on the left, each with links to its paper(s). ↑ / ↓ move between them, or use `?v=gqa` in the URL. Selecting a method opens its **overview**: one static, titled frame with every part on screen (projections, cache, query-to-key wiring, weights, weighted sum). Play, step or scrub to start the walkthrough; press `o` or the grid button to return. Methods share a visual grammar, with method-specific beats and pacing where the explanation needs them.

**Compare**: press *compare* in the navigator, pick two methods, and they open side by side (`?compare=mha,mla`). Both overviews show the same token at the same zoom; the walkthrough plays both on one timeline, beat by beat. Each beat lasts as long as the slower side needs, and a beat only one side has (MLA's rebuild) holds the other side's frame. *close compare* or Esc returns to a single method.

**Playback**: choose **First + last** beside the play controls to show the first and final token with a short fade between them (`?playback=ends`). Middle tokens still update the memory/cache; only their repeated animation is skipped. The option also works in compare mode and stays selected across method and sentence changes. One- and two-token sentences play normally. Choose **All tokens** for the full walkthrough; clicking a middle token restores it automatically.

**Memory**: the cache box fades out at its right end over a half-visible empty slot, where the next token's entry will go. Its name carries a short label: `(grows 8 per token)` for a cache, `(fixed size)` for a fixed-size memory. Hover the box or its name for what each token adds, the running total, and a chart of memory against tokens read, on one scale for every method. The method on stage is blue (both methods when comparing), and the others are faint lines. Fixed-size memories are flat lines. `memoryAt(spec, n)` in `js/model.js` defines each method's line.

## Phone and tablet layout

On small screens the diagram gets the full width. Tap **Methods** to edit the sentence, change methods or start a comparison. Selecting a method or finishing a pair closes the drawer. Tap outside it to dismiss it. On desktop the top-left button hides or restores the navigator.

Portrait stacks the two panels and landscape puts them side by side. Rotating preserves the current token and playback time. The **Guide** switch beside the timeline controls the same lesson as the one in the drawer. Tap **Zoom** and drag within either diagram to inspect details. **Fit** restores automatic framing. During a guide, the camera brings the active rows closer as a chapter settles. If you pan an endpoint off screen, its line disappears until both endpoints are visible.

## Guided comparisons

Choose **compare**, then one method. The top of the navigator lists partners with a guide. You can still choose any second method. The **Guided comparison** switch below the navigator is enabled for the twenty pairs below, in either order.

Turn it on to play a short lesson about one token. Both diagrams share one canvas. Follow the blue line from either marked component to the short comparison in the middle. A branch can join several components to one, such as four MHA keys and one shared MQA key. Hollow endpoints flag a difference. Orange still shows attention weight. Each chapter can animate different operations together or hold one panel while the other changes. The previous and next buttons pause on each chapter’s result. Use the token menu or click a word to study the same question at another position. The full prefix is always computed.

Turn the switch off to return to the ordinary comparison at its previous position. With the [local server](#run) running, the links below open paused. Append `&token=3` to follow the third token. As elsewhere in the app, the URL leaves your sentence out.

For a first tour, choose **Vanilla attention** and keep the default sentence. Watch what happens to “cat” when the model reaches “mat”. Some chapters replay an earlier write before returning to the selected token. The token menu shows the destination of the lesson. Cache counts, head counts and compression rates use the small dimensions of this demo.

| Guide | What to follow |
|---|---|
| [Vanilla and MHA](http://localhost:8765/?compare=single,mha&guide=1) | Follow one position down four rows of weights and see how each head contributes to the output. |
| [Vanilla and Linear attention](http://localhost:8765/?compare=single,linear&guide=1) | Follow a value into the running matrix and recover its share with the key sum. |
| [Vanilla and Mamba-2](http://localhost:8765/?compare=single,mamba2&guide=1) | Compare an intact cached value with a write scaled by every subsequent retention factor. |
| [Vanilla and Gated DeltaNet](http://localhost:8765/?compare=single,gdn&guide=1) | Revisit the first repeated word and track a prediction error through the memory update. |
| [Vanilla and DSA](http://localhost:8765/?compare=single,dsa&guide=1) | See which positions the indexer admits to the main attention computation. |
| [Vanilla and CSA](http://localhost:8765/?compare=single,csa&guide=1) | Find which original positions contribute to the chosen summary alongside the recent window. |
| [Vanilla and HCA](http://localhost:8765/?compare=single,hca&guide=1) | Follow groups of three into summaries and see how the recent window can overlap them. |
| [Vanilla and Engram](http://localhost:8765/?compare=single,engram&guide=1) | Try `the cat sat then the cat sat` to compare attention over positions with a gated phrase lookup. |
| [MHA and MLA](http://localhost:8765/?compare=mha,mla&guide=1) | Compare four cached pairs with one latent and follow the rebuilt heads into the read. |
| [DSA and CSA](http://localhost:8765/?compare=dsa,csa&guide=1) | Compare a shortlist of individual positions with a selected compressed group. |
| [MLA and DSA](http://localhost:8765/?compare=mla,dsa&guide=1) | Compare the strongest weight in head 2 with the positions admitted by the indexer. |
| [Mamba-2 and Gated DeltaNet](http://localhost:8765/?compare=mamba2,gdn&guide=1) | Start with the first repeated word, if present. Watch retention, then see which part of the value each method writes. |
| [CSA and HCA](http://localhost:8765/?compare=csa,hca&guide=1) | Track overlapping and separate groups, then count the summaries joining the recent window. |
| [Vanilla attention and Looped Transformer](http://localhost:8765/?compare=single,loop&guide=1) | Freeze the identical first result while the loop reuses its projections twice. |
| [Gated DeltaNet and Titans](http://localhost:8765/?compare=gdn,titans&guide=1) | Follow a shared target through a matrix correction and a network update. Check both predictions again. |
| [MHA and MQA](http://localhost:8765/?compare=mha,mqa&guide=1) | Hold the queries constant. Count the stored keys and values, then follow two heads. |
| [MQA and MLA](http://localhost:8765/?compare=mqa,mla&guide=1) | Compare two ways of using four cached numbers per token in this example. |
| [LSTM and NTM](http://localhost:8765/?compare=lstm,ntm&guide=1) | Match forgetting and adding to the NTM’s row-weighted erase and add operations. |
| [CMM and Plastic CTM](http://localhost:8765/?compare=cmm,pctm&guide=1) | See what persists between ticks in memory tokens and in the synapse. |
| [Engram and Titans](http://localhost:8765/?compare=engram,titans&guide=1) | Compare a gated lookup with an online weight update. Try `the cat sat then the cat sat`. |

The same seeded model steps drive both modes. Matching numbers, cache sizes and rankings describe these examples. They are not benchmark results or universal properties. The individual methods link to the source papers.

## Attention methods

| method | paper | what differs | cache per token here |
|---|---|---|---|
| Vanilla attention | Vaswani et al., 2017 | the base explainer, with numbers for scores and weights | 12 |
| Multi-head attention (MHA) | Vaswani et al., 2017 | q, k, v, o cut into 4 heads; each head has its own key and value | 16 |
| Multi-query attention (MQA) | Shazeer, 2019 | all 4 query heads share 1 key/value head | 4 |
| Grouped-query attention (GQA) | Ainslie et al., 2023 | 4 query heads share 2 key/value heads in pairs | 8 |
| Multi-head latent attention (MLA) | DeepSeek-V2, 2024 | only a small latent c is cached; per-head keys and values are rebuilt from it on each read (drawn dashed) | 4 |

The head variants use the same queries and the same camera, so differences on screen come from the key/value side only.

### Recurrent depth, sparse attention and conditional lookup

The five walkthroughs below use small, deterministic examples with untrained weights. They isolate one mechanism at a time. The links in the navigator lead to the underlying papers. Use **First + last** to see the first write and then a read with a full prefix. Selecting a word takes you to its complete walkthrough.

| Method | What to watch | Persistent context after n tokens in this demo |
|---|---|---|
| Looped Transformer (`?v=loop`) | The first two hidden vectors return to the same three projections. Each visit has its own key and value history. Only pass three emits the output. | 36n numbers across three caches |
| DeepSeek sparse attention (`?v=dsa`) | Two small heads score every position. The top two latents expand, then four full heads assign different weights to the same positions. | 7n numbers, four for each latent and three for its index key |
| Compressed sparse attention (`?v=csa`) | Each completed pair makes a summary. From the second pair on, the compressor also uses the previous pair. A separate index chooses one summary to join the recent window. | 6 × min(n, 2) + 8 × floor(n/2) numbers |
| Heavily compressed attention (`?v=hca`) | A larger group of three produces one summary with no overlap. The query reads every completed summary and the recent window. | 6 × min(n, 2) + 6 × floor(n/3) numbers |
| DeepSeek Engram (`?v=engram`) | Hash the last two and three token IDs, join four retrieved rows, then use context to gate the residual update. | min(n, 2) IDs for the next lookup. The tables contain 52 fixed parameters. |

**Three comparisons to try**

- `?compare=single,loop` shows the same first pass on both sides. Watch what happens to that vector on the second visit. Sharing weights across depth still allows distinct activations per pass.
- `?compare=mla,dsa&playback=ends` uses identical latent and main-query projections. For “mat” in the default sentence, “on” wins the index ranking but the first full head gives “cat” more weight. Skipped positions remain in memory.
- `?compare=csa,hca&playback=ends` puts selection and heavier compression side by side. On token six, CSA chooses one of three summaries. HCA reads both of its summaries. Both also read tokens five and six. Try `the cat sat then the cat sat` in Engram to see the same rows retrieved with different context.

**What the calculations cover**

- [Universal Transformers](https://arxiv.org/abs/1807.03819) gives the shared-depth idea. The demo uses a single causal attention head and three visits, with the full-cache option discussed in [Geiping et al., §6](https://arxiv.org/abs/2502.05171). [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) is a larger example with three visits to two middle blocks. The demo omits its surrounding layers and gated messages, as well as residuals, feed-forward layers, normalization and adaptive stopping.
- DSA follows [DeepSeek-V3.2, equations 1–2](https://arxiv.org/html/2512.02556v1#S2.SS1) and the [reference indexer](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py). The signed sum of rectified head scores determines eligibility. Only the selected entries participate in the main softmax. The demo uses direct query projections, breaks ties by earlier position and expands the selected MLA latents explicitly for teaching.
- CSA and HCA are separate layer types in [DeepSeek-V4, §2.3](https://arxiv.org/html/2606.19348v1#S2.SS3). Each summary coordinate gets its own softmax over source tokens. The [inference code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py) allows a just-completed summary into the current read, even when its sources overlap the local window. The same vector serves as key and value. One softmax includes the summaries being read, the window and a sink with no value. The toy strides are 2 and 3 (V4 uses 4 and 128), the window is 2 and CSA keeps one summary per read. The chart measures the attention cache. Hover for the separately reported bounded compressor workspace. The sparse and compressed demos omit rotary positions, quantization and output projection.
- Engram follows [Cheng et al., equations 1–4](https://arxiv.org/html/2601.07372v1) and the [reference hash mapping](https://github.com/deepseek-ai/Engram/blob/main/engram_demo_v1.py). It uses small integer IDs and two prime-sized tables per suffix length. A projected prefix mean plus the current embedding stands in for context from earlier layers. The gate uses the paper's normalized dot product. The demo stops at the gated residual and omits the short convolution, multi-branch connections and later attention and expert layers.

The chart samples each token boundary. Compression can add entries in steps and the Engram history fills up after two IDs. Counts exclude playback snapshots, untrained model parameters and temporary arithmetic. They describe these teaching examples and do not predict production memory use.

### Fixed-size memory

The next section of the navigator lists the methods that keep one memory of fixed size instead of a cache. They use the same rows (tokens, split, outputs), cameras and beats. The cache box is replaced by a closed memory box, with its write rule explained alongside it. The key (to write) and the query (to read) come in from below. For a grid, the value comes in on the right, and the read result leaves there and flies up to its output. Additional beats explain retention, prediction, and—for Titans—loss and gradients. Retention means multiplying every stored number by a fraction, shown with before/after snapshots and actual numbers. The first two tokens run at full explanatory pace; later tokens run faster. Titans has a longer walkthrough because learning needs more steps. In compare mode, a method without a beat holds its frame.

| method | paper | memory | numbers here |
|---|---|---|---|
| Linear attention | Katharopoulos et al., 2020 | S += v φ(k)ᵀ, with φ = elu + 1, plus the normalizer z = Σ φ(k); read S φ(q) / zᵀφ(q) | 36 + 6 |
| Mamba-2 | Dao & Gu, 2024 | h = exp(−Δa) h + Δ x Bᵀ, with Δ = softplus(…) per token; read h C (C, B, x play q, k, v) | 36 |
| Gated DeltaNet | Yang, Kautz & Hatamizadeh, 2024 | S = αS, then S += β (v − S k) kᵀ: write only the error; read S q | 36 |
| Titans | Behrouz, Zhong & Mirrokni, 2024 | a 6 → 4 → 6 network M, trained while reading on ‖M(k) − v‖² with momentum and forgetting; read M(q) | 48 weights + 48 momentum |
| Trellis | Karami, Behrouz, Kacham & Mirrokni, 2025 | two 4-slot memories (keys, values), each trained by one gradient step per token toward the same slot code α = W_α x, with retention β; read: slot weights s = LN(SiLU(M_K q)), then φ(M_Vᵀ s) | 24 + 24 |

- **Grid** (`Grid` in `js/svg.js`): a d_v × d_k state, with rows lined up with an upright vector and columns with a flat one. Writing v kᵀ fills the cells where the value's row meets the key's column. The new product appears outlined over the grid, then is added in. Reading weighs each column by the query. Cell color is the value; cell strength is its size, so an empty state looks empty and decay fades it.
- **Network** (`Net`, Titans): a plain layered MLP inside the box, with input cells at the bottom (where the key or query lands), the hidden layer in the middle, and output cells at the top (where the guess or read result appears). Every straight line is one weight, colored by its value and as wide as its size. A forward pass lights the lines layer by layer. A separate gradient beat sends a rose pulse backward, with line strength showing actual gradient magnitude. Then every weight moves to its new value using momentum and decay. The value from the same token supplies the self-supervised target; the canvas shows the squared-error loss, gradient-descent core, full update equations, measured loss before/after and update magnitude. The read result turns upright and flies up to its output.
- **Animated writes** (`js/write-motion.js`): walkthroughs replace the long explanation panel with a magnified operation and a short callout. Value and key numbers build an outer product cell by cell, then the product moves into memory. Retention scales the actual grid and one highlighted calculation. GDN and Titans compare prediction dots against fixed value targets on signed number lines, then replay the same key after updating. This replay is diagnostic; it does not train the memory again.
- **Linear attention walkthrough**: the key label stays attached as it rotates. A sweep builds six example cells across two rows before completing the outer product. The labeled grid `S` receives that product, then the labeled row `z` receives the key. Their update equations appear only during those respective stages. Reading stages `S q`, the total weight `zᵀq`, and the normalized output. The matrix update takes 16 seconds and the read 10 seconds at first-token pace.
- **Learning sequence**: Titans carries the residual gaps into squares whose areas show squared errors, adds them into the loss, sends a gradient wave backward, and decomposes one update into new-gradient, carried-momentum and weight-decay contributions. One actual weight is highlighted in the network; all weights follow the same rule. The final prediction check uses computed values, so it can show either improvement or deterioration. Prediction axes, loss-square scale and weight-contribution scale stay fixed across the sentence so small and large signals remain comparable. Interpolated frames illustrate transitions between computed endpoints.
- **Write guides** (`js/write-guide.js`): linear attention adds v kᵀ; Mamba-2 retains then adds; Gated DeltaNet retains, predicts and corrects; Titans trains neural memory weights. The overview uses a narrow, taller bubble to the right of the centered memory: fixed-size context storage first, then update rules and equations, then the query read. Linear attention’s block is named “memory”. Titans’ overview bubble is deliberately simpler: only a title and description explaining neural memory and self-supervised test-time updates; playback and hover retain the detailed learning rules. During playback, a short callout accompanies the operation; hover the operation while paused for the full write rule.
- **Overview**: a fixed-size memory shows an early token (the third) when alone, so the key and value travel only a short way to the box. Next to an attention method, it shows the same token as that method.
- **Grounding**: the recurrences follow the equations cited in `js/model.js`. Mamba-2's step follows the official reference code (Δ = softplus, a = exp(Δ·A), input scaled by Δ). All four use the vanilla projections (d = 6). Short convolutions, output gates, norms and Mamba-2's D·x skip are left out. Gate weights and Titans' starting network are random, like every other weight here. Titans depicts the neural memory component, not the complete hybrid architecture with attention. A larger prediction error often yields a larger new gradient step, but sensitivity and step size matter; momentum and decay can still move weights at zero error, and loss need not decrease on every update.

### Neuron synchronization

The Continuous Thought Machine (CTM) and Continuous Memory Machine (CMM) store no keys or values. Their memory is each neuron's recent history: a window of pre-activations (rows: neurons; columns: recent ticks, newest on the right). They use the same rows (outputs on top, memory in the middle, input and tokens below), drawn by `js/neuron-scene.js`.

| method | paper and code | what is drawn | numbers here |
|---|---|---|---|
| Continuous Thought Machine (CTM) | Darlow et al., 2025; SakanaAI/continuous-thought-machines | the input is fixed and attended on every internal tick (6 ticks): synchronization of the action pairs makes the query; the synapse turns [o; z] into a new pre-activation; each neuron's own model reads its row; the output pairs' synchronization gives each tick's prediction | 24 + 6 + 24 |
| Continuous Memory Machine (CMM) | Regan et al., 2026; SakanaAI/continuous-memory-machines | one element per tick (as on the paper's algorithmic tasks): the new pre-activation joins a 3-tick window; one Transformer block lets a sink, 3 long-term memory tokens and the window attend to each other (orange weights) and rewrites long-term memory; the transformed window feeds the neurons once and is discarded | 18 + 18 + 6 + 12 |
| Plastic CTM | Regan, Arulkumaran, Risi & Jones, TMLR; SakanaAI/plastic-rnns | one element per tick: synchronization covers all 36 ordered neuron pairs, and last tick's 6 × 6 grid P is added to the synapse's fixed weights, G = (W + αP) / ‖W + αP‖ with α = 0.3 ‖W‖ / ‖P‖; one row of S is read out | 24 + 6 + 72 |

All three follow the official code's order of operations (cited in `js/neuron-model.js`): dense (first-last) pairs for CTM, random pairs and RMSNorm without the square root for CMM. Plastic CTM follows `models/cells/ctm.py` with `plastic=True` where it differs from the blog: a = LN(Gᵀ(W_down [x; z] + b)), not G W_down [z; o]; the element goes in without an embedding; the output is row 1 of S (the first 6 of 36 entries). Left out: backbones, dropout, the attention's own projections, multiple heads. `tests/neuron-and-slot-rules.mjs` checks the synchronization against its closed form, the window shifts, and Trellis's update against a finite-difference gradient.

### Earlier recurrent memory

The two baselines CMM and Plastic CTM compare against, on the same rows.

| method | paper | what is drawn | numbers here |
|---|---|---|---|
| LSTM | Hochreiter & Schmidhuber, 1997; forget gate: Gers et al., 2000 | four gates from [x; h]: forget f, input i, candidate g, output o; c = f ⊙ c + i ⊙ g (a different fraction kept for every number, unlike Mamba-2's single factor); h = o ⊙ tanh(c) is the output and goes back into the gates | 6 + 6 |
| Neural Turing Machine (NTM) | Graves, Wayne & Danihelka, 2014; stable training: Collier & Beel, 2018 | a 6 × 6 memory of rows; a read head and a write head each put an orange weight on every row: by content (β × cosine, softmax), interpolated with the last weights (g), shifted by −1/0/+1 and sharpened (γ); read r = Σ w M; erase M(1 − w eᵀ), then add w aᵀ | 36 + 6 + 12 |

The NTM uses the paper's equations (2-9) and, where the paper leaves things open, Collier & Beel's `ntm.py`: activations, reading before writing from the memory as it was, a small constant initial memory, learned initial weights. The controller is feedforward. Weights are random except for chosen biases that make the write head step along and the read head look up by content, the two modes the paper shows; the read key shares the write head's add weights, so a repeated word tends to find its earlier row (the word that wrote each row is shown beside it). Cosine similarity ignores size, so rows that hold only traces of soft writes can also draw read weight; that is faithful to the model, not a bug. The Differentiable Neural Computer is described in the NTM's hover card (allocation by usage, temporal links, no shift), not built.

`tests/classic-and-plastic-rules.mjs` recomputes the LSTM gates and cell, every NTM addressing stage (the shift as a circulant matrix), erase/add and read, and Plastic CTM's plastic weights, LayerNorm, window and closed-form synchronization.

TTT (Sun et al., 2024) is not a separate entry: updated after every token without its layer norm, TTT-Linear is the delta rule (Gated DeltaNet's hover card says so), and Titans adds momentum and forgetting to TTT's learned memory (Titans' card says so).

## Run

ES modules need a local server. Use the bundled one: it sends `Cache-Control: no-store`, so the browser never pairs a cached old `index.html` with newly edited modules (which breaks the page in confusing ways):

```bash
python3 serve.py
```

Open http://localhost:8765. Space = play/pause, → / ← = next / previous beat, drag the timeline to scrub, hover anything for details (hover an output while paused to see which entries it read from). Type a sentence in the bottom-left field and press Enter.

## How it is built

Time is the only state. `scene.draw(time)` is a pure function of a time cursor, so play, pause, step, scrub and frame-by-frame video export (`attn.clock.seek(ms)` in the console) always agree.

```
js/math.js      vector math, seeded RNG
js/model.js     variant specs and the numbers: embeddings, projections (random, untrained), per-head scores, softmax, outputs
js/timeline.js  segments laid end to end, span() for sub-phases, Clock (rAF time cursor)
js/svg.js       primitives: Vec (value-colored cell column, optionally cut into heads), Camera, color helpers
js/scene.js     shared attention layout, timeline, and one apply function per beat
js/loop-*.js    tied projections, three independent histories and feedback paths
js/dsa-*.js     per-position index, sparse latent gather and per-head read
js/compressed-*.js  shared compressor, CSA ranking and HCA full summary reads
js/engram-*.js  suffix lookup, hidden-state gate and residual
js/write-guide.js computed write snapshots, equations and beginner explanations
js/neuron-model.js CTM, CMM and Plastic CTM computations (toy sizes, official-code order)
js/ntm-model.js    Neural Turing Machine (paper equations, Collier & Beel order)
js/neuron-scene.js NeuronScene: window, neuron-level models, synchronization, synapse (CTM, CMM, Plastic CTM)
js/cell-scene.js  CellScene: LSTM's gates and cell
js/tape-scene.js  TapeScene: NTM's memory rows and soft read/write heads
js/slot-scene.js SlotScene: Trellis's key and value slot memories
js/guides/      pair registry, chapter helpers and the twenty lesson scripts
js/guide-player.js  scene timing, matched highlights and close-ups
js/guide-canvas.js  shared SVG, viewports and measured endpoints
js/link-path.js     paths between related parts in either orientation
js/layout.js    responsive stage, navigator drawer and diagram zoom
js/main.js      controls, scrubber, tooltip
skill/          how to extend this project: background, design rules, primitives, the recipe for adding an architecture, verification (a Claude skill; SKILL.md is the entry point)
```

Each beat is `renderState(previous beat) + apply<Beat>(p)`, with p ∈ [0, 1] split into sub-phases (`span(p, a, b)`) so one thing moves at a time, followed by a hold. The first token plays slowly with full captions; later tokens play faster with short ones.

## Motion rules used

- One idea per beat, with the caption tied to it.
- Entrances rise and fade; exits fade; objects persist and morph rather than pop (x is copied, then each copy morphs into q, k or v).
- Camera: zoom in on a token for the split, zoom out for the cache work.
- No glows, gradients or blur; color only carries meaning. Cell values use a single blue ramp (pale = low, deep = high), so orange means attention weight and nothing else.

## How heads are shown

- A head is a slice of the column: cells grouped with a gap. Token vectors have no gaps.
- Cache column height is the number of values stored per token, and the cache box says it in words.
- While the query sits next to a key, thin wires connect each query head to the key head it uses: parallel (multi-head), pairs (grouped-query), a fan (multi-query).
- Weights: one row of chips per query head, gray for scores (darker = higher within the head), orange for weights; rows are grouped by the key/value head they read.
- Weighted sum: heads take turns. Each outlines the value slice it reads, scales the values by its own weights, draws its curves, and fills its own slice of the output.

## How weights are shown (single head)

- Score beat: the score q<sup>T</sup>k / √d appears above each key as the query sweeps past.
- Softmax beat: each score turns into an orange percentage, and each value vector shrinks and fades by its weight.
- Mix beat: orange curves (width = weight) draw from each value to the output, and copies of the weighted values travel along them into the output.

## Motion references

The animation revision takes inspiration from [paper-motion-video’s design guidance](https://github.com/DjoFE2021/paper-motion-video/blob/main/skills/paper-motion-video/references/design.md) (one focal point, staged transitions and readable holds) and [explainroo’s scene workflow](https://github.com/vincentsch/explainroo/blob/main/AGENTS.md) (plan what appears, moves and persists at each cue). The existing local SVG engine remains the renderer.

## Retention and correction walkthroughs

Mamba-2 and Gated DeltaNet show the same old/retained grids on one color scale, with a matching highlighted cell and its actual before/after values. Retention is a scalar within the illustrated head; it scales every cell, rather than selecting individual past records. The new write arrives afterwards. Gated DeltaNet first animates all six error components and their gated corrections on a common signed scale, with the same β for all components. It then builds the correction outer product and adds it to the retained state. The recheck demonstrates the unit-key identity `S_new k = S′k + β(v − S′k)`; similar keys can also be affected.

Grounding checked against the [Mamba-2 paper, §5.1](https://arxiv.org/html/2405.21060v1#S5.SS1) and [official Mamba2.step implementation](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py): `a = exp(ΔA)`, `write = Δ x Bᵀ`, `h_new = a h_old + write`. The toy head uses A = −0.6 and seeded, untrained projections. Δ controls both retention and write scaling; it is not a prediction-error gate.

The [Gated DeltaNet paper, v1 Eq. 8 and §3.3](https://arxiv.org/html/2412.06464v1#S3) and [FLA recurrent reference](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py) give `S′ = α S_old`, `e = v − S′k`, `S_new = S′ + β e kᵀ`. This demo uses L2-normalized keys, so β closes exactly that fraction of the current key’s gap. Zero residual produces zero correction, although retention can already have changed memory. The code reference stores S transposed; this demo omits its optional query scale (equivalent to `scale=1`) as well as the convolution, output normalization/gating, output projections and Mamba’s skip path described above. These are core recurrence illustrations, not full trained model blocks.

Run the recurrence checks with `node tests/recurrent-rules.mjs`, `node tests/neuron-and-slot-rules.mjs` and `node tests/classic-and-plastic-rules.mjs` (Node.js, no dependencies). They compare Mamba with its expanded sum of decayed writes, and Gated DeltaNet with paper Eq. 8 and the unit-key gap-contraction identity.


The tests independently check the model equations. `tests/guides.mjs` checks every guide in both orders and across short, repeated and long inputs. `tests/walkthroughs.mjs` also exercises both stage widths, replay, hover text and chart samples using a small SVG stand-in. It cannot test browser layout or frame timing. Run all checks from the repository root with a recent Node.js release (tested with Node.js 24).

```bash
for test in tests/*.mjs; do node "$test" || exit 1; done
```
