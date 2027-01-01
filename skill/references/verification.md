# Verification

Check every visible change in a real browser before reporting it. Say exactly what was checked and what wasn't.

## Setup

```bash
python3 serve.py            # http://localhost:8765
```

- **Always use `serve.py`** (or another no-store server). A caching server can pair an old `index.html` with new modules, and the page breaks confusingly.
- Open `http://localhost:8765` in a browser. Reload the page after editing JavaScript.

## Drive it from the console

```js
attn.walk();                                   // leave the overview
attn.clock.seek(ms);                           // draw an exact frame
attn.clock.tl.segs                             // [{ id, t, start, end, dur }…]: find a beat's start
attn.clock.tl.segs.find(s => s.id === 'mix' && s.t === 2).start
attn.overview();                               // back to the overview
attn.compare('gqa', 'titans');                 // open compare
attn.scene, attn.sides                         // current scene(s)
```

Seek to a beat's start + a fraction of its `dur` to inspect sub-phases. A beat's end state is `start + dur - 1`.

## Checklist for any change

1. **Overview** of every affected method: everything visible, nothing clipped, arrows don't cross labels.
2. **Walkthrough:** seek through each beat of token 0 (full captions) and a later token (short captions, faster pace). Check the outro.
3. **Switching:**
   - Open the method fresh.
   - Switch to it from a method of the same family (StateScene reuse).
   - Switch from the other family.
   - Switch away and back.

   The geometry must be identical each time. Compare bounding boxes:

   ```js
   const bb = (sel) => [...document.querySelectorAll(sel)].map(e => { const r = e.getBBox(); return [r.x, r.y, r.width, r.height].map(Math.round); });
   bb('#stage .cache-box');
   document.querySelector('#stage > g').getBBox();   // whole world extent
   ```

4. **Sentence lengths:** the default 6 words and 10 words (the maximum). Type in the bottom-left field and press Enter.
5. **Compare:** the method next to an attention method and next to a fixed-size method. Beats align, missing beats hold, the overview shows the same token at the same zoom, and nothing overflows at 760 wide.
6. **Hover:** every new object has a card. Cards are within the viewport. The box card shows the chart with a dot at the right progress.
7. **Console:** no errors from this page load. The console tool also lists errors "from an earlier page load", which are not current. Reload and re-check if unsure.
8. **Text audit:** no italic, uppercase or "·". Canonical names. Typographic quotes.

## Guided comparison checks

Run `node tests/guides.mjs` for all ten pair scripts. Open `?compare=mla,dsa&guide=1&token=6` and step or scrub through the chapters, then reverse the two IDs. Check the labels and outlines at the start, middle and end of a chapter, especially while the camera moves.

Try the first and last token and change the input sentence. Verify that the switch restores the original walkthrough cursor and playback mode. From Compare, pick Gated DeltaNet and check that both Mamba-2 and Titans are suggested. Select an unrelated partner and verify that ordinary playback still works with the switch disabled.

## Practical notes

- **Coordinates:** screenshot pixels are not CSS pixels. To hover something with a mouse tool, get its `getBoundingClientRect()` and scale by (screenshot width / `innerWidth`).
- **Testing hover without the mouse:** `el.dispatchEvent(new MouseEvent('mouseenter', { clientX, clientY }))`, then read `#tip`'s `innerText` and check for `svg.tip-chart`.
- **Small views:** a narrow browser pane makes the stage tiny. For visual judgment, emulate a desktop viewport (for example 1500 × 1000), then reset it afterwards. Zoom into regions to read small labels.
- **Playback smoothness.** Browsers throttle animation in hidden panes. Use seeking to verify individual frames and watch playback in a visible pane to assess smoothness. Report which checks ran.
- **Seeking shortcuts:** `attn.clock.duration` doesn't exist; use `attn.clock.tl.total`.
