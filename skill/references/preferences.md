# Project guidelines

## Collaboration

- Flag technical errors early and explain the reasoning behind each correction.
- For a new visual treatment, review one or two static frames before animating the full sequence.
- When proposing alternatives, give one or two concrete options and recommend one.
- Commit only the final changes when requested. Use a descriptive subject and a bulleted body.
- Keep work local unless publication or upload is explicitly approved. Consult original papers and reference implementations as needed.
- Maintain the project skill in the repository’s top-level `skill/` directory.
- Reproduce visual bugs under the reported conditions. Check a second load, switching methods, compare mode and different sentence lengths to isolate the cause.

## Canvas

- White canvas, minimal text, mostly visual blocks that answer on hover.
- Slow, deliberate animation with zoom and fade, at explainer-video quality.
- Canonical, recognizable names ("Grouped-query attention (GQA)", not "grouped"), with links to the original paper(s).
- No italic, no uppercase, no "·" separators, anywhere on the canvas or in hover cards.
- Hover cards:
  - Titles like `Value vector of "the"`.
  - No raw number dumps for vectors.
  - Equations with real subscripts, and every symbol explained (k = W<sub>k</sub> x, where x is the token vector of "the" and W<sub>k</sub> is a learned matrix).
  - Plain verbs ("weighted sum of the values", never "read from percentages").
- Labels sit where the thing appears (weights labeled when they appear, like keys and values).
- Use short labels on the canvas. Keep the operation being explained visible and put charts and supporting detail in hover cards.
- Orange is reserved for attention weights. Values use a blue ramp.

## Reporting back

- Say what changed, what was verified in the browser (which methods, overview or walkthrough, compare), and what was not verified (for example, real-time smoothness when the browser pane is hidden).
- Say whether anything is committed.

## Recurrent explanations

- Show how each method writes to memory. Linear attention adds a contribution, Mamba-2 retains part of the state and adds a contribution, and Gated DeltaNet retains part of the state and corrects a prediction.
- Explain retention as keeping a fraction of every stored number. Show actual values before and after the operation.
- For Titans, show the test-time gradient descent equation and how the token’s value supplies the target. Distinguish the residual, loss, gradient and total parameter update. Explain why the size of the update varies.
- Give each operation enough time to be understood, even when methods have different playback lengths.
- Use rounded message bubbles with a pointer toward the memory.

## Animating operations

- Animate the operation and its effect on the stored values. Use text to explain what moves and why.
- Use small callouts to support multiplying cells, retention, changing prediction gaps, loss formation and actual weight updates. Keep full equations and nuance available in the overview or paused hover.
- Preserve objects through transitions. Use the same key and target for predictions before and after a write. Show the computed Titans loss even when it increases.

## Skipping repetition

- Offer a first-and-last-token playback option, with a fade out and fade in across the omitted middle tokens. Keep their numerical state updates intact; the final token must see the full preceding context.

## Memory layout and explanation order

- Center the recurrent memory block and place a tall, narrow explanation bubble to its right.
- Explain what the fixed-size memory stores, how a token updates it and how a query reads it, in that order.
- Label the linear attention block “memory”. Put size or growth in parentheses after each block name.
- In the Titans overview, explain that the network’s weights store memory and learn at test time using the same token’s value as the target. Show the detailed equations and mechanics during playback and on hover.

## Linear attention

- Keep the label k visible and upright as the key rotates.
- Explain the outer product by sweeping several component pairs across a row and into another row, changing the numerical multiplication as each cell fills.
- Label the matrix S as context memory and the extra row z as the sum of keys.
- Reveal the S update equation only when the completed product moves into memory. Reveal the z update equation as the key is added to z. Show the normalized read equation during reading, with numerator and total weight explained visually.
