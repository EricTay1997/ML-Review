# LLM Architectures: From Llama 2 to 2026

What an open-weight LLM looks like at the end of 2026, what pushed it there from Llama 2, and how each lab's models compare.

Primary sources: Raschka's [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) and [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/), and the Stanford CS336 lectures on [architectures and hyperparameters](https://www.youtube.com/watch?v=lVynu4bo1rY) and [attention alternatives and mixture of experts](https://www.youtube.com/watch?v=cKSwj_qZ8Jg). Pre-2023 models (BERT, T5, GPT-2) are in [NLP Pre-Training §Model Trends](../../fundamentals/dl/17_nlp/pre_training.md); training recipes and data are in [recipe/](../recipe/README.md).

## The 2026 recipe

1. **Tokens.** A 150–260k vocabulary, untied embeddings ([block.md](block.md#vocabulary-and-embedding-tying)). Qwen and DeepSeek add hashed n-gram lookup tables ([MoE §Conditional memory](moe.md#conditional-memory-engram-and-n-gram-tables)).
2. **The residual stream.** Widened to 4 streams with constrained mixing (DeepSeek's mHC, Qwen's Gated Residual). Still unconverged across labs ([Residual stream and depth](residual_and_depth.md#hyper-connections--mhc)).
3. **Norms.** Pre-norm RMSNorm, often with a second norm on the sublayer output ([block.md §Norms](block.md#norms)).
4. **Sparse attention**. Two families:
   - *Hybrids*: three linear-attention layers (Gated DeltaNet or Kimi Delta Attention) per global softmax layer ([Linear attention](linear_attention.md)): Qwen, Kimi, GLM, Ant Ling, NVIDIA.
   - *Softmax-only*: 3–5 sliding-window layers (128–1024 tokens) per global layer ([Sliding windows](sparse_attention.md#sliding-windows-and-localglobal-stacks)): Gemma, Beam, Inkling, Meta's Muse, MiMo.
   - Global layers: few KV heads or one compressed entry ([Attention](attention.md)), ~2,048 selected tokens per query ([Sparse attention](sparse_attention.md)), no or partial RoPE ([Positional](positional.md)).
5. **MOE Layers.** 128–900 fine-grained experts, 6–16 active, usually one shared expert, a sigmoid router balanced by a bias ([MoE](moe.md)). Experts are SwiGLU with a bounded output for FP8/FP4 ([block.md](block.md#feed-forward-layer)).
6. **Focus on Stability.** QK-norm (or QK-clip under MLA), z-loss and a final-logit soft-cap; FP32 router ([block.md §Stability toolkit](block.md#stability-toolkit)).
7. **Output.** A separately trained drafter for speculative decoding replaces multi-token prediction at inference ([drafters](residual_and_depth.md#multi-token-prediction-and-drafters)). Small models may loop their middle layers ([Looped transformers](residual_and_depth.md#looped-recurrent-depth-transformers)).

The 2023 block is still recognizable; the main changes are sparse attention (for the KV cache at 1M tokens), MoE layers, and stability fixes for low-precision training at scale.

## Reasons for Architectural Changes

| Pressure | What it pushed | Where |
|---|---|---|
| **KV cache and long-context compute** | GQA → MLA → shared KV; local/global; token selection; linear hybrids; cross-layer KV; NoPE | [attention](attention.md), [sparse](sparse_attention.md), [linear](linear_attention.md), [positional](positional.md) |
| **Stability at scale and in low precision** | QK-norm, QK-clip; zero-centered norms; bounded SwiGLU; constrained residual mixing; router fixes | [block](block.md#stability-toolkit), [residual](residual_and_depth.md), [MoE](moe.md#router-stability) |
| **Capacity per FLOP** | more, smaller experts; latent experts; n-gram tables; looping | [MoE](moe.md), [residual](residual_and_depth.md#looped-recurrent-depth-transformers) |
| **Hardware and serving** | node-limited routing; FP4 indexers and KV caches; block selection for SSD offload; drafters | [MoE](moe.md#routing-under-systems-constraints), [sparse](sparse_attention.md#block-sparse-indexers-msa-and-qsa), [residual](residual_and_depth.md#multi-token-prediction-and-drafters) |

- The pressures conflict: MiniMax-M2 dropped its linear hybrid partly because it complicated prefix caching and speculative decoding ([The case against](linear_attention.md#the-case-against-minimax-m2)).

## Timeline

- **2023: the Llama 2 consensus.** Pre-norm RMSNorm, SwiGLU, RoPE, no biases or dropout ([block.md](block.md#from-gpt-2-to-llama-2-to-qwen3)). Mistral adds a sliding window, Mixtral the first popular open MoE.
- **2024: MoE and KV compression.** DeepSeek-V2 introduces MLA and fine-grained plus shared experts; V3 adds auxiliary-loss-free balancing and MTP. Gemma 2 alternates local and global layers.
- **2025: stability, local/global, the first hybrids.**
  - Stability: QK-norm (OLMo 2, Gemma 3, Qwen3), QK-clip (Kimi K2), clamped SwiGLU and sinks (gpt-oss).
  - Local/global at 5:1 (Gemma 3) and NoPE layers (Llama 4, SmolLM3).
  - Linear hybrids arrive (MiniMax-01, Qwen3-Next, Kimi Linear); MiniMax-M2 reverts to full attention.
  - DeepSeek-V3.2 retrofits sparse token selection (DSA).
- **2026: convergence on linear + sparse, and other changes.**
  - Hybrids become the default at Qwen, Kimi and GLM, and their global layers go sparse (Qwen4, K3.1).
  - DeepSeek-V4 compresses the sequence before selecting (CSA/HCA); V4.1 shares KV across layers with a causal encoder–decoder.
  - Wider residual streams (mHC, Gated Residual, Beam 2.0), lookup-table memory (Engram, n-gram tables), separate drafters, and looping (Inkling 2 Mini, GLM-5.4). [Residual stream and depth](residual_and_depth.md)

## Comparison table

From each model's config or report. GQA q/kv = query/KV heads; ratios are linear:global or local:global, window length in parentheses.

| Model | Date | Total / active | Layers × width | Token mixing | Position | Experts (routed / active / shared) | Also notable |
|---|---|---|---|---|---|---|---|
| Llama 2 70B | 2023-07 | 70B dense | 80 × 8192 | GQA 64/8 | RoPE, base 10k | — | the baseline |
| Mistral 7B | 2023-09 | 7B dense | 32 × 4096 | GQA 32/8, all local (4096) | RoPE 10k | — | |
| Mixtral 8x7B | 2023-12 | 47B / 13B | 32 × 4096 | GQA 32/8 | RoPE 1M | 8 / 2 / 0 | |
| DeepSeek-V2 | 2024-05 | 236B / 21B | 60 × 5120 | MLA (512-dim latent) | decoupled 64-dim RoPE key | 160 / 6 / 2 | device-limited routing |
| Gemma 2 27B | 2024-06 | 27B dense | 46 × 4608 | GQA 32/16, 1:1 (4096) | RoPE 10k | — | soft-capping, sandwich norm |
| DeepSeek-V3 | 2024-12 | 671B / 37B | 61 × 7168 | MLA | decoupled RoPE, YaRN | 256 / 8 / 1 | aux-loss-free balancing, MTP |
| Gemma 3 27B | 2025-03 | 27B dense | 62 × 5376 | GQA 32/16, 5:1 (1024) | RoPE 1M global, 10k local | — | QK-norm replaces soft-capping |
| Llama 4 Maverick | 2025-04 | 400B / 17B | 48 × 5120 | GQA 40/8, chunked 8192 | NoPE every 4th layer | 128 / 1 / 1, every 2nd layer | |
| Qwen3-235B-A22B | 2025-04 | 235B / 22B | 94 × 4096 | GQA 64/4 | RoPE 1M | 128 / 8 / 0 | QK-norm, global-batch balancing |
| Kimi K2 | 2025-07 | 1.04T / 32.6B | 61 × 7168 | MLA, 64 heads | decoupled RoPE | 384 / 8 / 1 | QK-clip |
| GLM-4.5 | 2025-07 | 355B / 32B | 92 × 5120 | GQA 96/8 | partial RoPE 50% | 160 / 8 / 1 | deeper, more heads |
| gpt-oss-120b | 2025-08 | 117B / 5.1B | 36 × 2880 | GQA 64/8, 1:1 (128) | RoPE, YaRN | 128 / 4 / 0 | sinks, attention bias, clamped SwiGLU |
| Qwen3-Next-80B-A3B | 2025-09 | 80B / 3B | 48 × 2048 | 3 Gated DeltaNet : 1 gated attention | partial RoPE 25% | 512 / 10 / 1 | zero-centered norms, MTP |
| MiniMax-M2 | 2025-10 | 230B / 10B | 62 × 3072 | full GQA 48/8 | partial RoPE 50% | 256 / 8 / 0 | reverted from a hybrid |
| Olmo 3 32B | 2025-11 | 32B dense | 64 × 5120 | GQA 40/8, 3:1 (4096) | RoPE, YaRN on global only | — | |
| DeepSeek-V3.2 | 2025-12 | 671B / 37B | 61 × 7168 | MLA + DSA (top-2048) | decoupled RoPE | 256 / 8 / 1 | retrofitted sparsity |
| MiMo-V2-Flash | 2025-12 | 309B / 15B | 48 × 4096 | GQA 64/4, 5:1 (128) | partial RoPE 33% | 256 / 8 / 0 | sinks |
| GLM-5 | 2026-02 | 744B / 40B | 78 × 6144 | MLA + DSA | decoupled RoPE | 256 / 8 / 1 | Muon Split |
| Qwen3.5-397B-A17B | 2026-02 | 397B / 17B | 60 × 4096 | 3 Gated DeltaNet : 1 gated attention | interleaved M-RoPE 25% | 512 / 10 / 1 | natively multimodal |
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json) | 2026-04 | 31B dense | 60 × 5376 | GQA 32/16 local, 32/4 global, 5:1 (1024) | p-RoPE 25% on global | — | shared K/V on global |
| DeepSeek-V4-Pro | 2026-04 | 1.6T / 49B | 61 × 7168 | CSA/HCA, shared KV, window branch | partial RoPE (64 dims) | 384 / 6 / 1 | mHC, Muon |
| MiniMax-M3 | 2026-06 | ~428B / ~23B | 60 × 6144 | GQA 64/4 + block-sparse MSA | partial RoPE 50% | 128 / 4 / 1 | clamped SwiGLU |
| Inkling | 2026-07 | 975B / 41B | 66 × 6144 | GQA 64/8, 5:1 (512) | learned relative bias | 256 / 6 / 2 | short convolutions |
| Kimi K3 | 2026-07 | 2.78T / 104B | 93 × 7168 | 3 KDA : 1 gated MLA | NoPE on MLA | 896 / 16 / 2, latent | attention residuals, SiTU-GLU |
| GLM-5.3-Flash | 2026-08 | 320B / 18B | 45 × 4096 | 34 KDA + 11 MLA with DSA | NoPE | 288 / 8 / 1 | mHC, [attention schedule](linear_attention.md#hybrid-ratios-how-much-softmax-to-keep) |
| DeepSeek-V4.1-Flash | 2026-09 | 552B + 196B Engram / 8–16B | 40 × 5120 | encoder–decoder, CSA2 | partial RoPE (64 dims) | 384 / 6 / 1 | mHC, Engram, DSpark |
| Mistral Large 4 | 2026-10 | 1T / 52B | 72 × 6144 | MLA + indexer, shared indices | NoPE every 4th layer | 128 / 4 / 1 | cross-layer KV reuse |
| [Beam 1.0](https://huggingface.co/blog/reflection-beam) | 2026-10 | 501B / 23B | 52 × 5120 | GQA 48/8, ~5:1 (512), gated | RoPE local, NoPE global | 256 / 8 / 0 | SandwichNorm, depth-scaled residual |
| Inkling 2 Mini | 2026-11 | 26.4B / 3.4B | 24 × 2304 | GQA 24/8, 5:1 (1024) | learned relative bias | 128 / 8 / 0 | middle layers looped ×3 |
| MiniMax-M4 | 2026-12 | 2.74T / 66B | 68 × 7168 | MSA2, shared KV | partial RoPE | 384 / 4 / 1 | weights not out |
| Qwen4-35B-A3B | 2026-12 | 35B / 3B | 40 × 2048 | 3 Gated DeltaNet : 1 QSA | partial RoPE 25% | 256 / 8 / 1 | 1M native context |

Abbreviations: GQA grouped-query attention, MLA multi-head latent attention, DSA DeepSeek Sparse Attention, CSA/HCA compressed / heavily compressed attention, MSA MiniMax Sparse Attention, QSA Qwen Sparse Attention, KDA Kimi Delta Attention, MTP multi-token prediction, mHC manifold-constrained hyper-connections, NoPE no positional encoding.

## Labs

### DeepSeek

- **The originator** of most components other labs copy.
  - V2: MLA ([attention](attention.md#compressed-kv-entries-mla)), fine-grained plus shared experts, device-limited routing ([MoE](moe.md#granularity-and-shared-experts)).
  - → V3: sigmoid routing with auxiliary-loss-free balancing, MTP. → V3.2: DSA, retrofitted ([sparse](sparse_attention.md#deepseek-sparse-attention-dsa)).
  - → V4: mHC, CSA/HCA with one shared KV entry, Muon ([sparse](sparse_attention.md#compress-then-select-csa-and-hca-deepseek-v4), [residual](residual_and_depth.md#hyper-connections--mhc)).
  - → V4.1: causal encoder–decoder sharing KV across layers, CSA2, Engram, DSpark ([sparse](sparse_attention.md#csa2-and-the-hierarchical-indexer-deepseek-v41)).
- Adopted rather than invented: attention sinks and the SwiGLU clamp (from gpt-oss), Muon.

### Qwen (Alibaba)

- Qwen3 is conservative: QK-norm replaces the QKV bias, no shared expert, global-batch load balancing ([MoE](moe.md#load-balancing)).
- → Qwen3-Next: 3:1 Gated DeltaNet hybrid, gated attention, partial RoPE, zero-centered norms ([linear](linear_attention.md#hybrid-ratios-how-much-softmax-to-keep)).
- → Qwen3.5: the same across the family, natively multimodal ([positional](positional.md#multimodal-positions)). Qwen3.6 and 3.8 change only post-training and scale.
- → Qwen3.8-Flash-Next, Qwen4: Qwen Sparse Attention as the global layer, Gated Residual, n-gram tables ([sparse](sparse_attention.md#block-sparse-indexers-msa-and-qsa)).

### Moonshot (Kimi)

- K2 takes DeepSeek-V3's layout with more experts (384), half the heads (64) and QK-clip ([block](block.md#stability-toolkit)).
- → Kimi Linear: 3:1 KDA hybrid with NoPE MLA layers ([positional](positional.md#in-linear-hybrids-the-linear-layers-carry-position)). → K3: that hybrid at 2.8T, with latent experts, SiTU-GLU, attention residuals. → K3.1: the MLA layers become gated DSA.

### Zhipu / Z.ai (GLM)

- GLM-4.5: deeper (92 layers), 2.5× the usual heads, partial RoPE ([block](block.md#heads-and-head-dim)).
- → GLM-5: MLA plus DSA with Muon Split, fewer layers to cut expert-parallel traffic. → GLM-5.2: shared indexer results. → GLM-5.3-Flash: KDA + MLA-DSA hybrid with mHC. → GLM-5.4: two passes through 28 reused layers in the hosted model ([Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4#the-loop-architecture)).
- Kimi K3.1 and GLM-5.3-Flash converge on ~3 KDA layers per sparse MLA layer, with NoPE.

### MiniMax

- Changed its mind twice: lightning-attention hybrid (MiniMax-01, M1) → full attention (M2) → block-sparse softmax (M3's MSA) → one shared KV entry with SSD offload for HBM-limited chips (M4's MSA2) ([linear](linear_attention.md#the-case-against-minimax-m2), [sparse](sparse_attention.md#block-sparse-indexers-msa-and-qsa)).

### Western labs

- **Google (Gemma).** 1:1 local/global (Gemma 2) → 5:1 with QK-norm (Gemma 3) → per-layer embeddings, cross-layer KV sharing, shared K/V and partial RoPE on global layers (Gemma 3n, 4).
- **Meta.** Llama 2/3 set the consensus; Llama 4 adds MoE every other layer, chunked attention, NoPE every 4th layer; the 2026 Muse models use RoPE only on local layers, gated attention, latent experts.
- **OpenAI (gpt-oss).** Few wide experts, a 128-token band on half the layers, sink logits, attention bias, clamped SwiGLU.
- **Ai2 (OLMo).** Output norms, QK-norm, z-loss (OLMo 2); 3:1 sliding window with YaRN on global layers (Olmo 3); a small Gated DeltaNet hybrid (Olmicro).
- **NVIDIA (Nemotron).** Mamba-2 hybrids with few attention layers (Nemotron-H), then Mamba-2 + MoE with latent experts and MTP (Nemotron 3).
- **Mistral.** Sliding windows and an early open MoE, then follows DeepSeek: MLA (Large 3), then sparse selection, cross-layer KV and NoPE layers (Large 4).
- **Reflection (Beam).** ~5:1 local/global with NoPE on global layers, attention gates, SandwichNorm, a depth-scaled FP32 residual; Beam 2.0 uses four unit-norm residual streams.
- **Thinking Machines (Inkling).** A learned relative bias instead of RoPE, short convolutions; Inkling 2 Mini loops its middle layers three times.

Sources: [Gemma 4 docs](https://gemma.ai/models/gemma-4/) · [Gemma 4 31B config](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json) · [Beam 1.0](https://huggingface.co/blog/reflection-beam) · [Beam 2.0](https://reflection.ai/blog/pretraining-beam2)

### Other Chinese labs

- **StepFun**: multi-matrix factorization attention (Step-3); 3:1 sliding window with per-head gates (Step-3.5).
- **Meituan (LongCat)**: zero-computation experts, so unimportant tokens skip the FFN ([MoE](moe.md#the-router-function)).
- **Xiaomi (MiMo)**: 5:1 local/global with a 128-token window plus sinks.
- **Ant (Ling)**: MLA with lightning attention, then a 5:1 KDA hybrid.
- **Baidu (ERNIE)**, **Tencent (Hunyuan)**: heavily compressed attention or gated DSA, with hyper-connections.

## Multimodal architectures

- Unified Embedding-Decoder vs Cross-modality Attention — see [Multimodal LLMs](multimodal_llms.md)
