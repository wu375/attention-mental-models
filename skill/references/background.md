# Background and context

## Purpose

Compare attention and recurrent architectures on a shared white canvas. Use the same bordered blocks for vectors, matrices, neurons and activations so that changes in how a model stores and retrieves information stand out.

Keep transitions clear enough to follow in a recording. The motion and scene design draw on [paper-motion-video](https://github.com/DjoFE2021/paper-motion-video/blob/main/skills/paper-motion-video/SKILL.md) and [explainroo](https://github.com/vincentsch/explainroo/blob/main/AGENTS.md).

## Vanilla self-attention

Each token contributes a key and a value to the cache. The query scores the cached **keys**, including the current token’s key. Softmax turns the scores into weights. Each weight scales the corresponding **value**, and the scaled values sum to the output.

```
scores_i = q · k_i / √d      (one score per cached key)
weights  = softmax(scores)    (normalized across cached keys)
output   = Σ weights_i · v_i  (weighted sum of values)
```

## Memory, write and read

For each architecture, identify what it stores, how a token changes that memory and how a query reads it.

| family | memory S | write (token t arrives) | read (query q) |
|---|---|---|---|
| softmax attention | list of (k, v), grows | append | softmax(q·K) V |
| sliding window / sinks | list, capped | append and evict | same |
| MQA / GQA / MLA | list with smaller entries | append a smaller entry | (MLA: expand) then same |
| loop | per-pass caches, shared projections | append at each pass | feed each intermediate read back |
| DSA | latent and index key per position | append both | index all, expand selected latents |
| CSA / HCA | summaries and recent window | pool complete groups | selected or all summaries plus window |
| Engram | fixed tables and recent IDs | shift the ID history | hash, retrieve, gate, add |
| linear attention | d × d matrix, fixed size | S += v kᵀ | S q |
| RetNet / GLA / Mamba-2 | matrix | S = γ S + v kᵀ (decay or gate) | S q |
| DeltaNet / Gated DeltaNet | matrix | S += β (v − S k) kᵀ (correct the error) | S q |
| TTT / Titans | weights of a small MLP | gradient step on ‖f(k) − v‖² | f(q) |
| sparse (NSA, MoBA) | list | append | read only selected blocks |
| Trellis | m key slots and m value slots | gradient step of each toward the slot code α | slot weights from keys, mix value slots |
| CTM / CMM | window of each neuron's pre-activations (+ CMM long-term tokens) | push the synapse output, evict the oldest (CMM: Transformer rewrite) | synchronization of neuron pairs |
| Plastic CTM | window + synchronization of all pairs | as CTM; the synchronization grid is also added to the synapse weights | row 1 of the synchronization |
| LSTM | cell vector c (+ output h) | c = f ⊙ c + i ⊙ g (gated per number) | h = o ⊙ tanh(c) |
| NTM | N rows of W numbers | soft write head: erase then add, weighted per row | soft read head: Σ w M |

Compare the write rules in order from simple storage to learning. **Append → add → forget and add → error-correct → learn.**

Linear attention is the pivot. Without softmax, Σ (q·kᵢ) vᵢ becomes (Σ vᵢ kᵢᵀ) q, so the whole list folds into one matrix. That is the link from attention to RNNs and state-space models.

## Status

The following methods appear in navigator order, as defined by `VARIANTS` in `js/model.js`.

| id | name | scene | memory per token / size here |
|---|---|---|---|
| `single` | Vanilla attention (Vaswani et al., 2017) | Scene | 12 per token |
| `mha` | Multi-head attention (MHA) | Scene | 16 per token |
| `mqa` | Multi-query attention (MQA) (Shazeer, 2019) | Scene | 4 per token |
| `gqa` | Grouped-query attention (GQA) (Ainslie et al., 2023) | Scene | 8 per token |
| `mla` | Multi-head latent attention (MLA) (DeepSeek-V2 and V3, 2024) | Scene | 4 per token (latent only) |
| `dsa` | DeepSeek sparse attention (DeepSeek-V3.2) | DsaScene | 7 per token |
| `csa` | Compressed sparse attention (DeepSeek-V4) | CompressedScene | 6 per window token + 8 per pair |
| `hca` | Heavily compressed attention (DeepSeek-V4) | CompressedScene | 6 per window token + 6 per triple |
| `loop` | Looped Transformer | LoopScene | 36 per token across three passes |
| `engram` | DeepSeek Engram | EngramScene | up to 2 token IDs for lookup |
| `linear` | Linear attention (Katharopoulos et al., 2020) | StateScene, grid | 36 + 6 |
| `mamba2` | Mamba-2 (Dao & Gu, 2024) | StateScene, grid | 36 |
| `gdn` | Gated DeltaNet (Yang, Kautz & Hatamizadeh, 2024; DeltaNet: Yang et al., 2024) | StateScene, grid | 36 |
| `titans` | Titans (Behrouz, Zhong & Mirrokni, 2024) | StateScene, network | 48 weights + 48 momentum |
| `trellis` | Trellis (Karami, Behrouz, Kacham & Mirrokni, 2025) | SlotScene | 24 + 24 |
| `ctm` | Continuous Thought Machine (CTM) (Darlow et al., 2025) | NeuronScene, ticks over a fixed input | 54 |
| `cmm` | Continuous Memory Machine (CMM) (Regan et al., 2026) | NeuronScene, one element per tick | 54 |
| `pctm` | Plastic CTM (Regan, Arulkumaran, Risi & Jones, TMLR) | NeuronScene, one element per tick, plastic synapse | 102 |
| `lstm` | LSTM (Hochreiter & Schmidhuber, 1997; Gers et al., 2000) | CellScene | 12 |
| `ntm` | Neural Turing Machine (Graves et al., 2014; Collier & Beel, 2018) | TapeScene | 54 |

Trellis, CTM, CMM, Plastic CTM, LSTM and NTM have computed examples, overviews, hover cards and walkthroughs. Their walkthroughs use simpler motion than the detailed sweeps and callouts for the other fixed-size memories.

## Memory size and growth

Use `grows N per token` for an expanding cache and `fixed size` for a fixed-size memory. Take the counts from `cachePerToken`, `stateSize` and `memoryAt` in `js/model.js`. Confirm any change to the label format before implementation.

For a sequence of n tokens and fixed model dimensions, an expanding cache uses O(n) space and a fixed-size state uses O(1). The growth class alone hides the difference between MHA, GQA and MQA. In this demo, they store 16, 8 and 4 numbers per token respectively. With `G` key/value heads and head width `dh`, each head stores one key and one value. The total is `2 × G × dh` numbers per token per layer.

**MLA simplification.** The demo caches only the latent vector. DeepSeek-V2 also caches a shared position key for decoupled RoPE, giving 512 + 64 numbers per token per layer. Keep this distinction clear in the README and hover text when updating MLA.

## Possible extensions

Prioritize widely used methods that illustrate a distinct way to store, update or read memory. Confirm the scope before implementing an extension.

- Sliding windows and attention sinks illustrate eviction from a capped cache.
- RetNet and GLA illustrate decay and gating.
- A Differentiable Neural Computer adds allocation by usage, temporal links and a write before the read. The NTM hover card outlines these features.
- For test-time training, vary the mini-batch size to show how long the weights stay fixed. In the simplified TTT-Linear model without layer normalization, one token per update yields the delta rule. A single batch covering the sequence with zero initial weights illustrates the connection to linear attention.
- Sparse attention (NSA, MoBA) selects blocks to read. Hybrid models combine attention and recurrence.
- A shared associative-recall task (A→3, B→7, then query B) can expose interference, forgetting and overwriting.
- A linear attention animation could fold the list of outer products into one matrix. A FLOPs-per-token indicator could complement the memory chart.
