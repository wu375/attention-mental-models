# Troubleshooting

| Symptom | Likely cause | What to check |
|---|---|---|
| Missing page elements after an edit | Cached HTML and new JavaScript expect different elements | Serve with `serve.py` (no-store) and reload. |
| Overview overflows on a second load or after switching methods | A reused `StateScene` retains fields such as `net` or `zrow`, interrupting `renderState` | Reset every per-method field at the start of `load`. Test switching away and back. |
| `chart.progress` encounters undefined marks | Progress draws before chart setup | Initialize fields in constructors. Call `memory.set` before `clock.setTimeline`, which draws immediately. |
| Unusually large Mamba-2 outputs | Missing activations on B, C or x | Check SiLU and the other activations and normalizations against the reference implementation. |
| Grid cells too faint to read | A linear opacity curve and a range set by outliers | Use opacity 0.22 + 0.78·(\|v\|/range)^0.5, range = 0.6 · max. |
| SVG elements inherit page styles | Layer and card classes overlap | Use distinct names such as `mem-layer` for SVG layers. |
| Empty Net slots appear black | SVG rectangles default to black | Set `fill: 'transparent'` on empty shapes. |
| Input tokens are clipped in the MLA overview | The camera framing is too tight for the tallest layout | Include tokens in the layout bounds and verify with bounding boxes. |
| Navigator selection or compare mode stops responding | A JavaScript error can interrupt the update | Check the console and reload without caching. Trace `selectMethod` / `enterCompare` → `afterLoad` → `renderNav`. |
| Growth label overlaps q, k or v during zoom | The label lies in the path of a moving object | Put the label beside the box name. |
| Chart overlaps long sentences | A floating chart competes with the token row | Keep the chart in the box’s hover card. Test with ten words. |
| A memory label is ambiguous | The label omits units or model assumptions | Use a short label and explain the units and assumptions on hover. |
| Hover misses its target | Screenshot pixels and CSS pixels differ | Divide screenshot coordinates by the ratio of screenshot width to `innerWidth`, or dispatch `mouseenter`. |
| A running total reads awkwardly on the first beat | The token count starts at zero | Check the wording at n = 0 or omit the count. |
| A Grid method is unavailable | Instance fields `this.rows` and `this.cols` shadow same-named prototype methods | Give methods distinct names such as `rowWeights`. |
| A gradient-step memory can overshoot | unnormalized SiLU keys reach ‖k‖² ≈ 32, so one gradient step with γ > 2/‖k‖² overshoots | Check γ φ′ ‖k‖² < 2 for any gradient-step memory; unit keys make it hold |
| Compare mode reads an undefined step (`A0` or `word`) | CTM runs six ticks, so the two sides can have different step counts | Use the larger count for the timeline and ticks. Clamp each side with `drawBeatClamped` and use `Math.min(t, sc.T - 1)` in the overview. Test one and ten words. |
| CMM and Plastic CTM take the same branch | `!this.ctm` matches both methods | Branch on the specific flag, such as `this.cmm` or `this.plastic`. |
