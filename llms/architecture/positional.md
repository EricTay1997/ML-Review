# Positional Encoding: RoPE and What Replaced Parts of It

This document covers how models encode position on top of the RoPE (rotary position embedding) default. The RoPE mechanism itself (rotation pairs, the frequency ladder $`\theta_i = b^{-2(i-1)/d}`$, wavelength vs context length) is in [Attention & Transformers](attention_transformers/notes.md); the multimodal variants (2D RoPE, M-RoPE) are in [Multimodal LLMs](multimodal_llms.md).

Primary sources: Raschka's [Understanding Positional Embeddings in Modern LLMs](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings), [YaRN (arXiv 2309.00071)](https://arxiv.org/abs/2309.00071), [Round and Round We Go! (arXiv 2410.06205)](https://arxiv.org/abs/2410.06205) and [Rope to Nope and Back Again (arXiv 2501.18795)](https://arxiv.org/abs/2501.18795).

## The default (late 2026)

- **RoPE is still the base layer.** 
- **A base of 1M–10M on global layers, 10k on local ones.** See [RoPE base scaling](#rope-base-scaling).
- **Rotate only part of each head (often 25–50% of dimensions).** See [Partial RoPE](#partial-rope).
- **In hybrid stacks, the global layers use NoPE.** Local RoPE or linear-attention layers carry order. Qwen is the holdout. See [NoPE](#nope-and-ropenope-interleaving).
- **Extend context with YaRN, only on the global layers (OLMo 3) or the decoupled RoPE key under MLA (DeepSeek).** See [Context extension](#context-extension-pi-ntk-yarn).
- **Scale attention logits up with position on the layers that see the whole context.** See [Scaling attention logits with length](#scaling-attention-logits-with-length).

## RoPE base scaling

- **Why a bigger base helps.** The slowest pairs barely rotate over the training context, so the model uses them as near-constant "semantic" channels (Barbero et al., studying Gemma 7B). Any nonzero rotation eventually misaligns them, and a larger base pushes that distance out. That's their explanation for why Llama 3 found 500k helpful.
- The trajectory, global layers:
  - Llama 2: 10k. Llama 3: new RoPE base wavelength of 500k (prev 10k).
  - Qwen3: 1M, rising to 10M from Qwen3-Next on. GLM-5.2 went from 1M to 8M for 1M context.
  - The YaRN paper reads Code Llama's 1M base ("adjusted base frequency", ABF) as a manual version of NTK-aware scaling (below).
- **Raising the base during context extension.** SmolLM3: 1.5M at 32k to 5M at 64k. Cohere: 10k in pretraining to 2M at long-context fine-tuning.
- **Local layers keep 10k.** A sliding window never spans a slow pair's wavelength, so a small base keeps the fast pairs' resolution (e.g. Gemma 3/4, MiMo-V2-Flash).
- Llama 3.1: context 8k → 131k with a modified RoPE; Llama 3.2 ships a RoPE frequency rescaling factor of 32. Both are the ["llama3" rule](#llama-31s-llama3-scaling).

## Context extension: PI, NTK, YaRN

Train at a short context, then extend: change how RoPE maps positions to angles and continue training briefly at the longer length. 

For context extension, we mainly focus on what happens to the pairs whose angles, past the training length $`L`$, that the model has never seen. Skip to Llama 3.1 for the general intuition.

### Interpolation vs extrapolation

1. Extrapolation runs RoPE unchanged past $`L`$. Fast pairs are fine (they completed many rotations in training, so every angle is familiar), but slow pairs reach unseen angles and the model breaks.
2. Interpolation squeezes positions so the new length $`L' = sL`$ maps back into $`[0, L]`$. No angle is out of range, but neighbouring tokens now differ by $`1/s`$ of the angle the model learned to read, so local resolution suffers.
3. **The good methods interpolate the slow pairs and leave the fast pairs alone.**

### Position interpolation (PI)

- Divide every position by $`s = L'/L`$ (equivalently $`\theta_d \to \theta_d / s`$). Chen et al. 2023; concurrently kaiokendev.
- It stretches all pairs equally, so it also loses the high-frequency information. PI fine-tunes only reached about $`s = 8`$ before outputs degraded (per the YaRN paper).
- Still in use: Gemma 3's global layers (×8, to 128k).

### NTK-aware: change the base instead

- Raise the base so the slowest frequency is divided by exactly $`s`$ (like PI) while the fastest stays put: $`b' = b \cdot s^{d/(d-2)}`$. Named after neural tangent kernel (NTK) theory: networks struggle to learn high-frequency detail without high-frequency inputs.
- The catch: intermediate pairs are slightly extrapolated, and the best base has to be found empirically.

### NTK-by-parts: a ramp over frequencies

1. For each pair $`d`$, count its full rotations over the training context: $`r(d) = L / \lambda_d`$, with $`\lambda_d`$ its wavelength.
2. If $`r < \alpha`$, the pair never completed a rotation in training, so every token had a unique angle and the pair encodes *absolute* position. Extrapolating it is unsafe; interpolate fully, $`\theta_d / s`$.
3. If $`r > \beta`$, the pair rotated many times and only relative position is readable. Leave it alone.
4. In between, blend linearly with a ramp $`\gamma`$: <div align="center">
   $`\displaystyle h(\theta_d) = \big(1 - \gamma(r(d))\big)\frac{\theta_d}{s} + \gamma(r(d))\,\theta_d, \qquad \gamma(r) = \begin{cases} 0 & r < \alpha \\ 1 & r > \beta \\ \frac{r - \alpha}{\beta - \alpha} & \text{otherwise} \end{cases}`$ </div>
5. For Llama the YaRN authors found $`\alpha = 1`$, $`\beta = 32`$, and nearly everyone kept those values (`beta_slow` and `beta_fast` in configs).

### YaRN = NTK-by-parts + an attention temperature

- YaRN (Yet another RoPE extensioN) also sharpens the logits with a temperature $`t`$, because at longer context the softmax spreads over more keys and attention gets flatter: <div align="center">
  $`\displaystyle \mathrm{softmax}\!\left(\frac{\mathbf{q}_m^\top \mathbf{k}_n}{t\sqrt{d}}\right), \qquad \sqrt{1/t} = 0.1 \ln s + 1`$ </div>
- The constant was fit on LLaMA 7B–65B.
- **It costs nothing at runtime.** Scaling the cos/sin tables by $`\sqrt{1/t}`$ scales both $`\mathbf{q}`$ and $`\mathbf{k}`$, so the attention code doesn't change.
- **DeepSeek-V2/V3** apply YaRN only to the decoupled RoPE key ([Partial RoPE](#mla-forces-it-deepseeks-decoupled-key)), with $`s = 40`$.
  - V2 refit the temperature constant; V3 went back to $`0.1 \ln s + 1`$.
  - V3 extends in two 1000-step phases, 4K → 32K → 128K.
- **OLMo 3** compared ABF, PI and YaRN on all RoPE layers vs only the full-attention ones; YaRN on full-attention layers only was best.

### Llama 3.1's "llama3" scaling

- NTK-by-parts minus the temperature, written in wavelengths. With original context $`L = 8192`$, factor 8, `low_freq_factor` 1 and `high_freq_factor` 4:
  - Wavelengths shorter than $`L/4 = 2048`$ tokens are left alone.
  - Wavelengths longer than $`L = 8192`$ have their frequency divided by 8.
  - In between, frequencies are blended linearly in $`L/\lambda`$: the same ramp with $`\alpha = 1`$, $`\beta = 4`$.
- Llama 3.2 and Llama 4 Scout also use it.

## Partial RoPE

Rotate only some of each head's dimensions. The rest score unrotated.

### Why rotate fewer dimensions

- **Absolute positions can be helpful as the conversation grows.** A head can learn to recognize a system instruction from its role marker and wording, and its unrotated dimensions let that match count without an angle that changes with distance. Recognizing that the instruction appeared at the start is a separate positional cue.
- **Barbero et al.: free the semantic channels.**
  - In Gemma 7B, the highest frequencies build positional heads (previous-token, diagonal), while the lowest carry semantic matching.
  - p-RoPE keeps a fraction $`p`$ of the frequencies and leaves the lowest unrotated ($`p = 0`$ is NoPE, $`p = 1`$ is RoPE).
  - On 2B Gemma models at 8k context, 0.75-RoPE matched or slightly beat full RoPE, beat raising the base to 500k, and beat removing the *highest* frequencies instead. 0.25-RoPE was worse than RoPE but well ahead of NoPE.
- **Two different implementations hide behind "partial RoPE".**
  - GPT-NeoX-style partial rotary (Hugging Face's `partial_rotary_factor` or `rotary_dim`) rotates the first $`pd`$ dimensions with the frequency ladder recomputed over them, so the rotated part still spans fast to slow.
  - p-RoPE (Gemma 4's "proportional" RoPE) instead keeps the full-width ladder's fast end.
  - Barbero et al. found p-RoPE slightly better.
- **Raschka's rationale for MiniMax-M2** (not stated by MiniMax): on sequences longer than any training document, *no* rotation may beat a "too extreme" one the model hasn't seen.
  - Partial RoPE predates M2: MiniMax-01 and GLM-4.5 already rotated half of each head.
- In *Fractional Rotation, Full Potential?*, rotating about 10% of the features matched full RoPE's loss at 1B–8B. The savings are only on the sine and cosine tables, not the full-width KV cache, so Raschka thinks partial RoPE is hardly worth it.

Sources: Raschka's [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) · [Fractional Rotation paper](https://arxiv.org/html/2603.11611)

### MLA forces it: DeepSeek's decoupled key

- Under MLA (multi-head latent attention), keys are reconstructed from a cached latent, and a position-dependent rotation would block folding the key up-projection into the query ([Attention](attention.md#compressed-kv-entries-mla)).
- So position rides on a separate 64-dimensional RoPE query per head plus one shared 64-dimensional RoPE key, concatenated to the position-free part. **That is partial RoPE by construction**: 64 of 192 query-key dimensions rotate.
- Kimi K2, GLM-5 and Mistral Large 4 inherit the same 64 dimensions.

### DeepSeek-V4 and MiniMax M4: shared keys and values

- In DeepSeek-V4's shared-KV attention, one KV entry is both key and value ([Attention](attention.md#one-shared-kv-head-shared-kv-mqa)). RoPE goes on the last 64 dimensions of queries and KV entries.
- Because values are rotated too, the output $`\mathbf{o}_i = \sum_j a_{ij} R_j \mathbf{v}_j`$ carries *absolute* positions.
- The fix: rotate the output's last 64 dimensions back by position $`-i`$, which makes every contribution relative: <div align="center">
  $`\displaystyle R_{-i}\,\mathbf{o}_i = \sum_j a_{ij}\, R_{j-i}\,\mathbf{v}_j`$ </div>
- MiniMax M4 avoids the inverse rotation: values use only the non-rotary dimensions of the shared vector. The two rotations only cancel in exact arithmetic, and BF16/FP8 storage between them causes rounding errors.

### How much gets rotated

- **Local layers rotate everything.** Gemma 4, Step-3.5-Flash and MiMo use partial RoPE only where the base is large and the context is long.

## NoPE and RoPE/NoPE interleaving

### Why NoPE works at all

- NoPE (no positional encoding) still has the causal mask, and the mask leaks order (Kazemnejad et al., [arXiv 2305.19466](https://arxiv.org/abs/2305.19466)).
  - Toy example: give the first token a value feature of 1 and every other token 0, with uniform attention over the visible prefix. The output at position $`n`$ is $`1/n`$, which a later layer can read as position.
  - The paper proves NoPE can represent absolute and relative position. Trained with SGD, its attention ends up looking like T5's relative bias, and it length-generalized best on their small reasoning tasks.
- **NoPE alone is not enough.** Barbero et al. prove a NoPE head can't robustly form previous-token or diagonal patterns, and a pure-NoPE 8B model lags RoPE on standard benchmarks (Cohere's RNoPE paper).

### Interleave: RoPE for local order, NoPE for retrieval

- **Cohere's RNoPE** (Yang et al., [Rope to Nope and Back Again](https://arxiv.org/abs/2501.18795)) measured where attention mass goes in a needle-in-a-haystack test.
  - NoPE layers retrieve well with little recency bias. RoPE layers concentrate on recent tokens.
  - Raising the RoPE base in that hybrid *hurt*: it flattened the RoPE layers' recency bias.
  - So they cap the RoPE layers with a 4096-token sliding window and keep NoPE layers at full attention. Of the full-to-sliding ratios tested, **1:3 was best**. They also dropped QK-norm, whose attention patterns hurt long context. This became Command A.
- **Llama 4**'s iRoPE (interleaved RoPE): NoPE on every 4th layer, RoPE (with chunked attention) on the others. CS336 ([at 1:25:11](https://www.youtube.com/watch?v=lVynu4bo1rY&t=5111s)) lists Llama 4 among "RoPE everywhere" models, but its config disables RoPE on every 4th layer.
- **SmolLM3**: NoPE on every 4th layer, following RNoPE, which its blog says helps long context without hurting short context.
- **Local RoPE, global NoPE** is common in 2026, e.g. Beam (5:1, 512-token window). Mistral Large 4 has no local layers but also drops RoPE on every 4th layer.

### In linear hybrids, the linear layers carry position

- **Kimi Linear** uses NoPE on all MLA layers and hands position and recency to KDA, Kimi Delta Attention ([Linear attention](linear_attention.md#decay-and-the-delta-rule-mamba-2--deltanet--gated-deltanet--kda)).
  - Their framing: the data-dependent decay acts as a learned, multiplicative positional encoding, a relaxed RoPE.
  - Without a RoPE key, MLA converts to plain multi-query attention at inference, and long-context training needs no base tuning or YaRN.
  - Against a RoPE variant, the NoPE model matched on short context and won on long context, because explicit RoPE in the global layer over-weights short-range order.
- GLM-5.3-Flash sets `qk_rope_head_dim: 0` on its MLA-DSA layers, with Kimi-style KDA on the rest. Granite 4.0-H uses NoPE everywhere and relies on its Mamba layers for order.
- **The holdout: Qwen.** Qwen3.8-Flash-Next's report tested NoPE on its full-attention layers. It matched in pretraining, but the post-trained NoPE model fell into endless generation much more often, so Qwen kept partial RoPE.

## Learned relative position bias, again

- T5 added a learned scalar per (bucketed) distance to the attention logit. CS336's point ([at 30:56](https://www.youtube.com/watch?v=lVynu4bo1rY&t=1856s)): that is relative, but not an inner product of position-dependent embeddings, the property RoPE was derived to have.
- **Inkling** (Thinking Machines) uses a learned relative position bias in both sliding-window and global layers. It depends on the query token's hidden state and the query–key distance, and is zero at 1024 or more tokens back (`rel_extent`). Thinking Machines reports better long-context extrapolation than RoPE.

Sources: [Inkling launch post](https://thinkingmachines.ai/news/introducing-inkling/) · [Transformers docs](https://huggingface.co/docs/transformers/en/model_doc/inkling)

## Scaling attention logits with length

- **The problem.** As the number of keys $`n`$ grows, softmax's largest output tends to zero, so attention flattens with context length (Nakanishi, [Scalable-Softmax, arXiv 2501.19399](https://arxiv.org/abs/2501.19399)).
- **Scalable-Softmax (SSMax)** multiplies the logits by $`s \log n`$ with a learned $`s`$, which just scales the query: <div align="center">
  $`\displaystyle \mathrm{softmax}\!\left(\frac{(s \log n)\, \mathbf{q}_n K_{1:n}^\top}{\sqrt{d}}\right)`$ </div>
- YaRN's temperature is the static version: one factor for one extension ratio $`s`$, applied to every position.
- **Llama 4** scales queries on its NoPE layers by $`1 + 0.1 \log\!\big(1 + \lfloor (p+1)/8192 \rfloor\big)`$ at zero-based position $`p`$, citing SSMax.
- **Beam** scales each query's logits on its global (NoPE) layers by $`(1 + p/2048)^{0.1}`$, a "root-compression" variant chosen over SSMax's log for stability.
- **Inkling** and **Inkling 2 Mini** scale global attention logits by $`1 + \alpha \log\!\big(\max((p+1)/n_0, 1)\big)`$ with $`\alpha = 0.1`$.

Sources: [Llama 4 Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama4/modeling_llama4.py) · [Inkling code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling/modeling_inkling.py) · [Inkling 2 code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2/modeling_inkling2.py) · [Mini config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json)

## Multimodal positions

- M-RoPE / interleaved M-RoPE (Qwen-VL family) — written up in [Multimodal LLMs](multimodal_llms.md#2d-rope-m-rope-interleaved-m-rope) (2D RoPE in the ViT, (t, h, w) triplets in the decoder, chunked→interleaved frequency allocation)
- Qwen3.5 onward puts interleaved M-RoPE in the natively multimodal text backbone: `mrope_section` splits the rotated pairs across $`(t, h, w)`$. On pure text all three coordinates are equal, so it reduces to ordinary partial RoPE.

## Who deviates

| Model | Base (global / local) | Rotated part | NoPE layers | Context extension | Logit scaling |
|---|---|---|---|---|---|
| **Llama 3.1** | 500k | all | none | "llama3" rule, ×8 | — |
| **Llama 4** (Maverick) | 500k | all | every 4th | — | log, on NoPE layers |
| **Gemma 3** | 1M / 10k | all | none | PI ×8 on global | — |
| **Gemma 4** | 1M / 10k | p-RoPE 0.25 on global | none | — | — |
| **gpt-oss** | 150k | all | none | YaRN ×32 | YaRN temperature |
| **OLMo 3** | 500k | all | none | YaRN ×8, global only | YaRN temperature |
| **SmolLM3** | 5M | all | every 4th | base raised; YaRN at inference | — |
| **DeepSeek-V2/V3** | 10k | 64-dim decoupled key | none | YaRN ×40 on the decoupled key | YaRN temperature |
| **DeepSeek-V4** | 10k | last 64 dims + RoPE(−i) on outputs | none | YaRN ×16, 64K → 1M | — |
| **Qwen3** | 1M (5M in 2507) | all | none | YaRN ×4 at inference | — |
| **Qwen3.5 / Qwen4** | 10M | 0.25, as M-RoPE | none (tested, rejected) | — | — |
| **Kimi K2** | 50k | 64-dim decoupled key | none | YaRN ×32 | — |
| **Kimi Linear / K3** | — | — | all attention layers | not needed | — |
| **GLM-4.5** | 1M | 0.5 | none | — | — |
| **MiniMax-M2 / M3** | 5M | 0.5 | none | — | — |
| **MiMo-V2-Flash** | 5M / 10k | 0.334 on global | none | — | — |
| **Beam** | — / 10k | all, local only | all global layers | trained to 512K, extrapolates to 1M | $`(1+p/2048)^{0.1}`$ on global |
| **Inkling** | no RoPE | — | — | — | log scaling on global layers |

Bases and fractions are from each model's `config.json`; "—" means none, or not stated.
