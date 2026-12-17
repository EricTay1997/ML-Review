# Attention: Shrinking the KV Cache

This document covers how attention layers shrink each KV (key–value) entry and share entries across heads or layers. Which positions a query reads is in [Sparse and Compressed Attention](sparse_attention.md).

Related: [Attention & Transformers](attention_transformers/notes.md), [Performance basics §Attention](../performance/basics.md#attention), [Linear attention](linear_attention.md), [Positional Encoding](positional.md).

Primary sources: the Stanford CS336 lecture [Everything you didn't want to know about architectures and hyperparameters](https://www.youtube.com/watch?v=lVynu4bo1rY), Raschka's [A Visual Guide to Attention Variants in Modern LLMs](https://magazine.sebastianraschka.com/p/visual-attention-variants), the [DeepSeek-V2 report](https://arxiv.org/abs/2405.04434) (§2.1, MLA) and the [Step-3 report](https://arxiv.org/abs/2507.19427) (attention arithmetic intensity).

## The default (late 2026)

- **Few KV heads, or one shared KV entry.** GQA with 2–8 KV heads in small and mid-size models; [MLA](#compressed-kv-entries-mla) or [one shared key/value vector](#one-shared-kv-head-shared-kv-mqa) in frontier MoEs. See [Fewer KV heads](#fewer-kv-heads-mha--mqa--gqa).
- **Size the head layout to the hardware**, e.g. Kimi K2 and GLM-5 cut query heads under MLA. See [FLOPs per cached byte](#why-the-kv-cache-is-the-thing-to-cut).
- **Sliding windows cap KV storage on local layers.** See [Sliding windows](sparse_attention.md#sliding-windows-and-localglobal-stacks).
- **KV shared across layers** (e.g. Gemma 4 E2B, DeepSeek-V4.1). See [Cross-layer sharing](#fewer-layers-storing-kv-cross-layer-sharing).
- **Every head can attend to nothing** via a learned sink logit or an output gate. See [Sinks and output gates](#letting-a-head-attend-to-nothing-sinks-and-output-gates).

## Why the KV cache is the thing to cut

- Each decode step reads the whole KV cache to produce one token, so decode attention is bandwidth-bound and batching doesn't help, since each sequence brings its own cache ([Inference §Arithmetic intensity](../performance/inference.md#arithmetic-intensity)).
- **FLOPs per cached byte.**
  1. Each cached element is read once per decode step.
  2. Every query head that uses a cached key element does one multiply-add with it in $`QK^\top`$ (2 FLOPs); same for a value element in $`AV`$.
  3. So with $`g`$ query heads per KV head, the intensity is $`\approx 2g`$ FLOPs per element: $`2g`$ FLOPs/byte with an 8-bit cache, $`g`$ with BF16 (2 bytes).
  4. If one cached vector serves as both key and value, every byte is used twice, so the intensity doubles again.
  5. Step-3's numbers, 8-bit cache: Qwen3-235B's GQA ($`g = 16`$) gives **32**; DeepSeek-V3's MLA (128 heads on one latent used as both key and value) gives **512**; Step-3's own MFA gives **128**.
  6. Compare with the ridge, the hardware's FLOPs-to-bandwidth ratio: Step-3 quotes 74 for an H20 up to 175 for a Huawei Ascend 910B.
- GQA leaves decode attention far under the ridge, so a smaller cache is directly faster. **MLA overshoots the ridge on most hardware, so decode attention becomes compute-bound and query heads start to cost.**

## Fewer KV heads: MHA → MQA → GQA

- **MHA** (multi-head attention): every head has its own keys and values, so each token caches $`2 n_h d_h`$ elements per layer ($`n_h`$ heads of dimension $`d_h`$).
- **MQA** (multi-query attention, Shazeer 2019): one key head and one value head for all query heads. Cheapest, but CS336 says it loses a lot of expressive power.
- **GQA** (grouped-query attention) interpolates: $`n_{kv}`$ KV heads, each shared by a group of $`n_h / n_{kv}`$ query heads.
  - Close to MHA quality at close to MQA cost in the paper's T5-era comparison. CS336's reading is that a small reduction in KV heads already buys most of the inference gain.
- Llama 2 used GQA only on 34B and 70B.
- Llama 3: q to k ratio of 4 (32 query heads, 8 KV heads at 8B), now at every size.
- The trend since is fewer KV heads, down to 2 in Qwen3.5-397B and Meta's Muse Glimmer.
- GQA is still everywhere in 2026 because it's a config change to standard attention, whereas MLA rewrites the attention stack.
  - Raschka relays an informal view that GQA may be easier to tune below ~100B parameters; Sarvam used GQA at 30B and MLA at 105B (with other changes). DeepSeek-V2 measured MLA's benefits at about 16B, so the crossover is still open.

Source: [GQA (arXiv 2305.13245)](https://arxiv.org/abs/2305.13245) · [Raschka](https://magazine.sebastianraschka.com/p/visual-attention-variants) · [Sarvam release](https://www.sarvam.ai/blogs/sarvam-30b-105b) · [DeepSeek-V2, Appendix D.2](https://arxiv.org/html/2405.04434#A4.SS2)

## Compressed KV entries: MLA

### Joint KV compression (DeepSeek-V2)

- MLA (multi-head latent attention), used from DeepSeek-V2 through V3.2, caches a low-rank latent per token and up-projects it into every head's keys and values.
- Notation (per layer):
  - $`\mathbf{h}_t \in \mathbb{R}^{d}`$ is token $`t`$'s input hidden state.
  - $`n_h = 128`$ heads of dimension $`d_h = 128`$.
  - $`d_c = 512`$ is the KV compression dimension.
- The latent and the keys/values it expands into: <div align="center">
  $`\displaystyle \mathbf{c}^{KV}_t = W^{DKV}\mathbf{h}_t \in \mathbb{R}^{d_c}, \qquad \mathbf{k}^C_t = W^{UK}\mathbf{c}^{KV}_t, \qquad \mathbf{v}^C_t = W^{UV}\mathbf{c}^{KV}_t`$ </div>
  - $`W^{DKV} \in \mathbb{R}^{d_c \times d}`$ is the down-projection.
  - $`W^{UK}, W^{UV} \in \mathbb{R}^{d_h n_h \times d_c}`$ are the up-projections to all heads' keys and values. The superscript $`C`$ marks the "content" (position-free) parts.
- Only $`\mathbf{c}^{KV}_t`$ has to be cached; every head's key and value is a linear function of it.
- Queries get the same treatment ($`\mathbf{c}^Q_t = W^{DQ}\mathbf{h}_t`$ with $`d'_c = 1536`$, then $`\mathbf{q}^C_t = W^{UQ}\mathbf{c}^Q_t`$). This doesn't shrink the cache; it cuts activation memory in training.
- DeepSeek-V2 adds an RMSNorm on the compressed latents (plus scaling factors at those bottlenecks) for stable training. That's allowed because the latent is cached *after* the norm.

### Weight absorption: never materialize the keys

1. Score for head $`i`$ between query token $`t`$ and past token $`j`$ (content part), writing $`W^{UK}_i`$ for head $`i`$'s slice of $`W^{UK}`$: <div align="center">
   $`\displaystyle \mathbf{q}^{C\top}_{t,i}\,\mathbf{k}^C_{j,i} = \mathbf{q}^{C\top}_{t,i}\, W^{UK}_i \mathbf{c}^{KV}_j = \big(W^{UK\top}_i \mathbf{q}^C_{t,i}\big)^{\!\top} \mathbf{c}^{KV}_j`$ </div>
2. So transform the query once, $`\tilde{\mathbf{q}}_{t,i} = W^{UK\top}_i \mathbf{q}^C_{t,i} \in \mathbb{R}^{d_c}`$, and dot it straight against the cached latents. Since $`\mathbf{q}^C_{t,i}`$ is itself a linear map of $`\mathbf{c}^Q_t`$, the paper calls this absorbing $`W^{UK}`$ into the query projection.
3. Values work the same way, on the output side: $`\sum_j a_{ij} \mathbf{v}^C_{j,i} = W^{UV}_i \sum_j a_{ij}\,\mathbf{c}^{KV}_j`$, with $`a_{ij}`$ the attention weights. So attend over the latents, then up-project once; $`W^{UV}_i`$ folds into the output projection $`W^O`$.
4. At decode, all 128 heads attend over the same 512-dim latent, used as both key and value. **MLA's decode form is MQA with a big shared head**, hence the 512 FLOPs/byte in [the intensity derivation](#why-the-kv-cache-is-the-thing-to-cut).

### Why RoPE breaks absorption, and the decoupled key

1. RoPE (rotary position embedding) rotates the query at position $`t`$ by $`R_t`$ and the key at position $`j`$ by $`R_j`$, and $`R_t^\top R_j = R_{j-t}`$: <div align="center">
   $`\displaystyle (R_t\mathbf{q}^C_{t,i})^\top (R_j W^{UK}_i \mathbf{c}^{KV}_j) = \mathbf{q}^{C\top}_{t,i}\, R_{j-t}\, W^{UK}_i\, \mathbf{c}^{KV}_j`$ </div>
2. The matrix between query and latent now depends on $`j`$, a different one per past position, so there's no single $`\tilde{\mathbf{q}}`$ to precompute. Matrix products don't commute, so $`R_{j-t}`$ can't be moved out of the way.
3. Without absorption, the keys for the whole prefix would have to be recomputed at every step, which defeats the point.
4. The fix is decoupled RoPE: carry position in a separate, small set of dimensions.
   - Each head gets an extra rotated query $`\mathbf{q}^R_{t,i} = \mathrm{RoPE}(W^{QR}\mathbf{c}^Q_t)_i`$.
   - All heads share one rotated key $`\mathbf{k}^R_t = \mathrm{RoPE}(W^{KR}\mathbf{h}_t)`$, computed from $`\mathbf{h}_t`$ rather than the latent.
   - Both have $`d_h^R = 64`$ dims.
5. Each head's query and key are concatenations, $`[\mathbf{q}^C_{t,i}; \mathbf{q}^R_{t,i}]`$ and $`[\mathbf{k}^C_{j,i}; \mathbf{k}^R_j]`$. So the score is the absorbed content term plus a small RoPE term, scaled by $`1/\sqrt{d_h + d_h^R}`$.
6. We keep a latent and the (RoPE) key in the cache: $`d_c + d_h^R = 576`$ elements per token per layer. The 64 RoPE dims are partial RoPE forced by the architecture (see [Positional Encoding](positional.md#partial-rope)).

### Cache size per token per layer

With DeepSeek-V2's dimensions ($`n_h = d_h = 128`$), counting elements, independent of precision:

1. MHA: $`2 n_h d_h = 32{,}768`$.
2. GQA with 8 KV heads: $`2 \cdot 8 \cdot d_h = 2{,}048`$.
3. MQA: $`2 d_h = 256`$.
4. MLA: $`d_c + d_h^R = 4d_h + d_h/2 = \tfrac{9}{2} d_h = 576`$. That equals GQA with 2.25 groups, yet DeepSeek-V2 reports it outperforms MHA.
- Against DeepSeek 67B (a dense MHA-style model), DeepSeek-V2 reports a **93.3% smaller KV cache**.

### Training vs decoding: two modes of the same weights

- The absorbed form only pays off when the cache is reused. For training and prefill, MLA runs in "MHA mode": it materializes per-head keys and values (head dim 128 + 64), because big batched matmuls are what the hardware wants.
- Decoding uses "MQA mode" over the latent ([DeepSeek-V3.2 report](https://arxiv.org/abs/2512.02556), App. A). DeepSeek's sparse attention is built on the MQA mode ([Sparse attention](sparse_attention.md#deepseek-sparse-attention-dsa)).

### What MLA costs

- **No QK-norm.** QK-norm normalizes each head's full query and key before the dot product. Under absorption the key is never materialized, and a norm is nonlinear, so it can't be folded into $`\tilde{\mathbf{q}}`$. Kimi K2 uses QK-clip instead for this reason ([block.md](block.md#stability-toolkit)).
- **Decode compute.** Every head does a 576-dim dot product against every cached token, so query heads are what you pay for:
  - Kimi K2 halved DeepSeek-V3's 128 heads to 64. At 128k context, 128 heads cost +83% inference FLOPs for only 0.5–1.2% lower validation loss.
  - GLM-5 ("MLA-256") raised the content head dim from 192 to 256 and cut heads by a third: same training compute and parameters, less decoding compute. It notes DeepSeek-V3's head count was chosen for the H800's roofline and doesn't fit other hardware.
- **Quality under Muon.** GLM-5 found that MLA's 576-dim cache trailed GQA-8's 2,048-dim cache under Muon, until Muon orthogonalized each head's up-projection separately ("Muon Split"). See [Muon](../optimization/muon.md).
- Adopted mostly by labs that took DeepSeek-V3's whole layout, e.g. Kimi K2 and K3, GLM-5, and Mistral Large 3 and 4.

## One shared KV head: shared-KV MQA

- Cache **one** wide vector per token that every query head uses as both key and value. It's MQA with a head dimension of 256–512 instead of 128.
- **DeepSeek-V4** (core attention of its compressed attention layers):
  - Each cached entry is one 512-dim vector, read by 64 (Flash) or 128 (Pro) query heads.
  - $`n_h \times 512`$ outputs are too many to project directly, so it uses a **grouped output projection**: split the heads into $`g`$ = 8 or 16 groups, project each group to 1024 dims, then project to $`d`$.
  - QK-norm is back, since the entry is materialized: an RMSNorm on each query head and on the KV entry, to keep attention logits from exploding.
  - RoPE goes on the last 64 dims. Since the values are the rotated vectors, the outputs would carry absolute position, so V4 rotates them by position $`-i`$ ([Positional Encoding](positional.md#partial-rope)).
  - RoPE dims are stored in BF16 and the rest in FP8, nearly halving the cache.
  - With the sequence also compressed 4× or 128× ([Sparse attention](sparse_attention.md#compress-then-select-csa-and-hca-deepseek-v4)), V4's cache at 1M tokens is about 2% of a BF16 GQA-8 baseline with head dim 128.
- **MiniMax M4** (MSA2):
  - 128 query heads share one 256-dim vector per token, a 4× smaller cache than M3's GQA-based version.
  - Values use only the 192 non-rotary dims, because V4's inverse rotation cancels only in exact arithmetic and BF16/FP8 rounding between the two rotations causes errors.
- **Step-3's MFA** (multi-matrix factorization attention): 64 query heads share one key head and one value head of 256 dims each, with a low-rank query. Its intensity of 128 deliberately sits just under the ridge of mid-range accelerators.
- **Gemma 4 31B** uses one K/V projection on its global layers, but normalizes keys and values separately and applies RoPE to keys, so Transformers caches them separately.

Source: [DeepSeek-V4 (arXiv 2606.19348), §2.3](https://arxiv.org/abs/2606.19348) · [Gemma 4 31B config](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json) · [Transformers Gemma 4 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py)

## Fewer layers storing KV: cross-layer sharing

- **Cross-layer attention** (CLA): adjacent pairs of layers share one set of K/V. At 1B and 3B scale that halves an MQA cache again with little perplexity loss.
- **Gemma 3n → Gemma 4.** In Gemma 4 E2B, the last 20 of 35 layers reuse the K/V of the most recent earlier layer of the same type (sliding-window or global). Raschka estimates this saves roughly half the cache.
- **Mistral Large 4** reuses layer 35's KV latent in nine of its 72 MLA layers, each keeping its own query, KV up-projection and output weights.
- **DeepSeek-V4.1's causal encoder–decoder** (CED), inspired by YOCO ("you only cache once": the upper half of the layers reuse the lower half's cache):
  - The bottom $`L/2`$ layers are the causal encoder. Each upper ("decoder") layer projects its global KV directly from the encoder's last hidden state, $`C_l = H_{L/2} W^{KV}_l`$, with its own projection weights.
  - So prefill only runs the encoder half to build the decoder's global cache: $`O(NL) \to \approx O(NL/2)`$ for an $`N`$-token prompt. This helps agent loops, where every tool result is a fresh prefill.
  - Sliding-window KV is still computed per layer, which needs a bounded "replay" of the last window of tokens through the decoder.
  - Its sparse attention also reuses KV and indices across layers ([CSA2](sparse_attention.md#csa2-and-the-hierarchical-indexer-deepseek-v41)).

Source: [CLA (arXiv 2405.12981)](https://arxiv.org/abs/2405.12981) · [Mistral Large 4 Transformers docs](https://huggingface.co/docs/transformers/en/model_doc/mistral_large4) · [Mistral Large 4 config](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/config.json)

## Letting a head attend to nothing: sinks and output gates

- Softmax weights sum to 1, so a head with nothing relevant to retrieve still has to put its mass somewhere.
  - StreamingLLM found that models dump it on the first few tokens, the "attention sink", even when those tokens mean nothing.
  - That's also why plain window attention breaks once the initial tokens fall out of the window.
- **Fix 1, sink tokens.** Keep the initial tokens' KV around, or pretrain with a learnable sink token (StreamingLLM).
- **Fix 2, a learned sink logit.** Add a per-head learned logit $`z'_h`$ to the softmax denominator, with no token attached: <div align="center">
  $`\displaystyle s_{h,i,j} = \frac{\exp(z_{h,i,j})}{\sum_k \exp(z_{h,i,k}) + \exp(z'_h)}`$ </div>
  - Each head's weights can then sum to less than 1, so a head can attend to no token at all (gpt-oss).
- **Fix 3, an output gate.**
  - Gated Attention multiplies each head's SDPA (scaled dot-product attention) output by a sigmoid of the layer input, before $`W^O`$.
  - Why it works:
    1. Without a gate, $`W^V`$ followed by $`W^O`$ is one low-rank linear map; the gate adds a non-linearity.
    2. The gate scores are sparse and query-dependent, so a head can switch itself off.
  - Results: up to 0.2 lower perplexity, fewer loss spikes, larger learning rates. The attention sink and the massive activations disappear.
  - Adopted by Qwen3-Next, Qwen3.5 and Kimi K3's Gated MLA.
  - Beam's gate is elementwise per dim, with its bias initialized to −2.5 so attention starts mostly off. Beam reports that headwise gates and sinks did less for gradient spikes and long context.

Source: [StreamingLLM (arXiv 2309.17453)](https://arxiv.org/abs/2309.17453) · [Gated Attention (arXiv 2505.06708)](https://arxiv.org/abs/2505.06708)

## Who deviates

Cache in elements per token per layer ($`2 \times`$ KV heads $`\times`$ head dim unless noted), from each model's report or `config.json`.

| Model | KV scheme | Cache / token / layer | Local:global (window) | Sink or gate |
|---|---|---|---|---|
| **Llama 2 70B** | GQA, 64 Q / 8 KV | 2,048 | global only | — |
| **Mistral 7B** | GQA, 32 Q / 8 KV | 2,048 | all local (4096) | — |
| **Gemma 3 27B** | GQA, 32 Q / 16 KV | 4,096 | 5:1 (1024) | — |
| **gpt-oss-120b** | GQA, 64 Q / 8 KV, head dim 64 | 1,024 | 1:1 (128) | sink logit |
| **Qwen3-235B** | GQA, 64 Q / 4 KV | 1,024 | global only | — |
| **DeepSeek-V3** | MLA, 128 heads | 576 (512 latent + 64 RoPE) | global only | — |
| **Kimi K2** | MLA, 64 heads | 576 | global only | — |
| **GLM-5** | MLA, 64 heads, content dim 256 | 576 | global (sparse selection) | — |
| **MiniMax-M2** | GQA, 48 Q / 8 KV | 2,048 | global only | — |
| **MiMo-V2-Flash** | GQA, 4 KV global / 8 local; K 192 + V 128 | 1,280 global | 5:1 (128) | sink bias (local) |
| **Qwen3.5-397B** | GQA, 32 Q / 2 KV, head dim 256, 1 layer in 4 | 1,024 | linear hybrid | output gate |
| **Gemma 4 31B** | GQA; global layers share a K/V projection (4 × 512) | 8,192 local, 4,096 global in Transformers | 5:1 (1024) | — |
| **Step-3** | MFA: 64 Q on 1 K + 1 V of dim 256 | 512 | global only | — |
| **DeepSeek-V4-Pro** | shared-KV MQA, 128 Q, one 512-dim entry | 512 per compressed entry | compressed + 128 window | sink logit |
| **MiniMax M4** | shared-KV MQA, 128 Q, one 256-dim vector | 256 | block-sparse | — |
| **Beam** | GQA, 48 Q / 8 KV | 2,048 | 5:1 (512) | elementwise gate |
| **Muse Glimmer 30B** | GQA, 32 Q / 2 KV | 512 | 3:1 (2048) | gate |

## Open questions

- Is MLA still worth its complexity once attention is sparse and KV is a single shared vector? DeepSeek itself moved from MLA to shared-KV MQA in V4, while Kimi (K3) and GLM (GLM-5) kept MLA.
- Cross-layer sharing and local/global stacks both assume neighbouring layers are redundant. How far can that go before the few layers that do the real retrieval starve?
