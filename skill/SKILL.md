---
name: attention-mental-models
description: How to extend and maintain the attention-mental-models explainer canvas (animated SVG explainers of attention and sequence-mixing layers on one shared visual grammar). Use when adding a new architecture (an attention variant, a fixed-size memory such as a linear RNN or state-space model, test-time-training memory, sparse or windowed attention), changing visuals, primitives, beats, captions, overviews, compare mode, hover cards or the memory chart, or checking a change against the project's design and collaboration guidelines.
---

# Attention mental models

A local, dependency-free JS + SVG canvas. Each attention-style architecture is drawn as an animated explainer from one shared set of visual primitives, so architectures compare at a glance. Tokens arrive one at a time and are split into q, k and v. The key and value are written to a memory, and the query reads the memory. Only the memory, its write rule and its read rule change between architectures. Everything else stays in the same place.

The repo root is the folder containing `index.html`, `js/`, `serve.py` and this `skill/` folder. There is no build step and there are no dependencies.

## Read before working

| You are about to… | Read |
|---|---|
| Do anything in this repo for the first time | [references/background.md](references/background.md), [references/preferences.md](references/preferences.md) |
| Change anything visible (layout, color, text, motion) | [references/design-principles.md](references/design-principles.md) |
| Touch the engine, scenes, timeline, compare or hover | [references/architecture.md](references/architecture.md) |
| Draw something new or reuse a shape | [references/primitives.md](references/primitives.md) |
| Add a model or architecture | [references/adding-an-architecture.md](references/adding-an-architecture.md) |
| Check your work before reporting it | [references/verification.md](references/verification.md), [references/pitfalls.md](references/pitfalls.md) |

## Non-negotiables (short list; details in the references)

1. **One grammar for every architecture.** It shares the same rows (output at the top, memory in the middle, split q/k/v below, tokens at the bottom) and shared cameras and primitives. Use method-specific beats and durations where they clarify the mechanism. A new architecture is a spec plus, at most, one new primitive or scene subclass. It never gets a new page or a bespoke layout.
2. **Ground the math in the papers.** Read the paper (and the official code when the paper leaves a step out) before implementing. Cite equation numbers in `js/model.js`, and state what is left out (convolutions, gates, norms, skips).
3. **Real numbers, small sizes.** Every cell on screen is computed (d = 6, seeded random weights, untrained). The colors are honest.
4. **Canvas text:** concise, with defining write rules and learning equations visible; no italic, no uppercase, no "·" separators. Use canonical names ML people recognize, with paper links.
5. **Color carries meaning:** cell values use one blue ramp. Orange `#ee7a12` means attention weight and nothing else. No purple for weights, no glows or gradients for decoration.
6. **Time is the only state:** `draw(time)` is pure. Play, scrub, step, compare and frame export must agree.
7. **Verify in the browser** (overview, walkthrough beats, switching between methods, compare, hover, console). Report what was and wasn't checked.
8. **Keep work local by default.** Commit only the final changes when requested. Obtain explicit approval before uploading or publishing anything.
9. **Check technical claims.** Flag inaccuracies early and explain the correction.

## Quick start

```bash
python3 serve.py          # http://localhost:8765, no-store caching (never use a caching server)
```

- `?v=<id>` opens a method; `?compare=a,b` opens two side by side.
- Console handle: `attn.walk()` leaves the overview; `attn.clock.seek(ms)` draws an exact frame; `attn.scene`, `attn.sides`, `attn.overview()`, `attn.compare(a, b)`.
- Keys: space play/pause, → / ← next/previous beat, ↑ / ↓ previous/next method, `o` overview, Esc closes compare.

## Adding an architecture: the short version

1. Place it in the frame **memory / write / read** (see background.md) and decide which scene draws it:
   - The memory is a growing list → `Scene` (attention).
   - The memory is fixed size → `StateScene`.
   - Neither → a new `Scene` subclass that keeps the shared rows.
2. Read the paper(s). Write the recurrence into `compute` / `computeState` in `js/model.js` with cited equations, and add a `VARIANTS` entry (canonical name, abbreviation, one-line `sub`, paper links).
3. Make memory accounting honest: `cachePerToken` / `stateSize` / `memoryAt`.
4. Add beats only if the idea needs one. Insert new beat ids into `BEAT_ORDER` so compare stays aligned.
5. Write captions (a full sentence on the first token, short ones on later tokens) and hover cards (`describe`) in the house style.
6. Make the overview show every part at once and fit the frame. Check it alone and next to an attention method.
7. Update the README tables and run the verification checklist.

Full recipe with templates: [references/adding-an-architecture.md](references/adding-an-architecture.md).

To use this skill from Claude Code in another checkout, copy or symlink this folder into `.claude/skills/attention-mental-models/` (project) or `~/.claude/skills/attention-mental-models/` (personal).
