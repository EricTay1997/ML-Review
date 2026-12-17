# Sparse and Compressed Attention

Sparse attention limits which token positions a query reads. **Sliding windows** select by distance, so window-only layers can evict older KV entries. **Content-based sparse attention** selects tokens or blocks from the whole prefix. How the KV entries themselves are stored and shared is in [Attention](attention.md).

Primary sources: the [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556), [DeepSeek-V4](https://arxiv.org/abs/2606.19348) and [DeepSeek-V4.1](https://arxiv.org/abs/2609.19969) reports, [NSA](https://arxiv.org/abs/2502.11089), MiniMax's [MSA paper](https://arxiv.org/abs/2606.13392) and [M4 report](https://github.com/MiniMax-AI/MiniMax-M4), the [Qwen3.8-Flash-Next report](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf), CS336's [lecture on attention alternatives and MoE](https://www.youtube.com/watch?v=cKSwj_qZ8Jg), and Raschka's [From DeepSeek V3 to V3.2](https://magazine.sebastianraschka.com/p/technical-deepseek). Cost per attention type is in [Performance basics §Attention](../performance/basics.md#attention).

## Sliding windows and local/global stacks

### Sliding windows

- **Sliding-window attention (SWA)** uses a fixed position-based mask: each query reads up to the last $`w`$ tokens, and the layer can evict older keys and values from its rolling cache as the window advances. Stacking local layers grows the receptive field, but reaching distant information indirectly can hurt recall. [Performance basics §SWA](../performance/basics.md#sliding-window-attention-swa)
- Mistral 7B combined a 4096-token window with grouped-query attention and a rolling cache. During chunked prefill, each chunk can use the recent keys and values from the preceding chunk. GPT-3 already alternated dense and banded attention. [Mistral 7B](https://arxiv.org/abs/2310.06825) · [CS336 at 85:11](https://www.youtube.com/watch?v=lVynu4bo1rY&t=5111s)

### Local/global stacks

- Interleave local layers that aggregate nearby context with a few global layers that can retrieve distant information.
- The trajectory:
  - **Gemma 2** alternates 1:1, with a 4096 window.
  - **Gemma 3**: 5 local per global with a 1024 window.
    - Its ablations show little perplexity change even at 7:1, or with a much smaller window.
    - KV memory overhead at 32k: 60% for global-only, under 15% for 1 global per 3 local with a 1024 window.
  - **gpt-oss** alternates 1:1, with a 128-token band.
  - **Xiaomi MiMo-V2-Flash**: 5:1 with a 128-token window plus a learned sink bias, for nearly 6× less KV cache.
  - Llama 4 uses chunked attention instead, attending within fixed 8192-token chunks on its local layers.
- **Windows shrank from 4096 to 128 while the ratio grew from 1:1 to 5:1, so most layers only see the last few hundred tokens and a few global layers do the retrieval.**
- The two layer types increasingly get different head budgets. MiMo uses 8 KV heads on window layers and 4 on global ones; Poolside's Laguna XS.2 gives window layers more query heads per KV head (8 vs 6).
- RoPE vs NoPE on local vs global layers (e.g. Cohere Command A) is in [Positional Encoding](positional.md#nope-and-ropenope-interleaving).
- **Don't retrofit it.** MiniMax converted a trained M2 checkpoint into SWA hybrids with continued pretraining, and long-context retrieval dropped (e.g. RULER-128K common-word extraction 90 → 72). Retrieval and induction heads form early in pretraining, and continued pretraining can't move them ([MiniMax's post](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model)), so the ratio is a from-scratch decision.

Open question: which long-range tasks need wider windows when only a few layers provide global access?

## Content-based sparse attention and sequence compression

- **Keep softmax attention, but let each query read only ~2,048 past tokens**, picked by a cheap indexer and a top-k selector. DeepSeek, GLM, Kimi, MiniMax and Qwen all landed on 2,048 whatever the context length. See [DSA](#deepseek-sparse-attention-dsa) and [why the quadratic indexer is fine](#why-still-quadratic-can-be-fine-constant-factors).
- **Select blocks rather than single tokens when kernels or KV offloading matter.** See [Block-sparse indexers](#block-sparse-indexers-msa-and-qsa).
- **Compress the sequence before selecting**: the KV entries themselves (DeepSeek-V4), or at least the indexer's keys (MiniMax M4, Qwen). See [CSA and HCA](#compress-then-select-csa-and-hca-deepseek-v4).
- **Always keep the query's own neighborhood**, since selection over completed blocks can't see the most recent tokens.
- **Share the work across layers**: top-k indices (GLM-5.2, Mistral Large 4), and in DeepSeek-V4.1 the KV cache too. See [Sharing indices](#sharing-indices-across-layers) and [CSA2](#csa2-and-the-hierarchical-indexer-deepseek-v41).
- **Retrofit at long-context extension, or train sparse from the start.** See [Retrofit or from scratch](#retrofit-or-train-sparse-from-scratch).

## Why still-quadratic can be fine: constant factors

- **DeepSeek-V3.2's DSA is still quadratic overall, because its indexer scans every eligible query–token pair.** The paper only claims that *core* attention goes from $`O(L^2)`$ to $`O(Lk)`$.
- Per-pair arithmetic in DeepSeek-V3.2 (illustrative: the real MLA (multi-head latent attention) kernels organize the work differently):
  1. Dense attention in MHA (multi-head attention) form has 128 heads. Each compares a 192-dim query and key (128 content + 64 RoPE dims), then aggregates a 128-dim value: <div align="center">
     $`\displaystyle \underbrace{128 \times 192}_{QK^\top} + \underbrace{128 \times 128}_{AV} = 40{,}960 \text{ multiply-adds per query–key pair}`$ </div>
  2. The indexer has 64 heads of 128 dims, one score per head and no value aggregation: $`64 \times 128 = 8{,}192`$ multiply-adds.
  3. So the indexer does about a fifth of dense attention's arithmetic per pair, and it runs in FP8 (8-bit floating point), which roughly doubles throughput again on Hopper GPUs.
  4. Total cost for sequence length $`L`$, indexer heads $`H^I`$ of dim $`d^I`$, and $`k`$ selected tokens: <div align="center">
     $`\displaystyle \text{Dense} \approx L^2 H (d_{qk} + d_v), \qquad \text{DSA} \approx \underbrace{L^2 H^I d^I}_{\text{cheap indexer}} + \underbrace{L\, k\, C_{\mathrm{attn}}}_{\text{attention on the top-}k}`$ </div>
  5. At $`L = 128\mathrm{K}`$ and $`k = 2048`$, the expensive term shrinks 64×, and the indexer becomes the dominant cost. That's why every later design attacks the indexer (FP4, pooled keys, shared indices, a candidate pool).
- The biggest saving is having no value side and no softmax, then half the heads, then low precision. The indexer's single shared key helps too, but isn't a new saving, since MLA's cache was already compact.

## Native Sparse Attention (NSA)

Source: [Yuan et al., arXiv 2502.11089](https://arxiv.org/abs/2502.11089), Feb 2025.

- Each query attends through three branches, mixed by learned sigmoid gates computed from the query token:
  - **Compressed**: blocks of $`l = 32`$ tokens at stride $`d = 16`$ (overlapping, to avoid fragmenting information), each mapped to one key and value by a small MLP with intra-block positions.
  - **Selected**: the top 16 blocks of 64 tokens, always including the first block and the 2 local blocks.
  - **Sliding window**: the last 512 tokens.
- There is no separate indexer. Block importance comes from the compressed branch's own attention scores, which are computed anyway.
- Two hardware choices carried forward:
  - Selection is by contiguous *blocks*, so FlashAttention-style kernels can load whole tiles.
  - All query heads in a GQA (grouped-query attention) group share one selection, so each KV block is loaded once per group.
- Trained in from the start on a 27B research model, it matched or beat full attention. No DeepSeek model shipped NSA itself.
- My read: NSA is the template (compressed view + selected blocks + local window). DSA replaced its compressed-branch scoring with a separate cheap indexer; DeepSeek-V4 later brought compression and the window back.

## DeepSeek Sparse Attention (DSA)

Introduced in DeepSeek-V3.2-Exp (Sep 2025) and kept in V3.2 (Dec 2025). Source: [DeepSeek-V3.2 report](https://arxiv.org/abs/2512.02556) §2. CS336's walkthrough is [at 22:50](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=1370s).

### The lightning indexer and top-k selection

- The lightning indexer scores query token $`\mathbf{h}_t`$ against a preceding token $`\mathbf{h}_s`$, summing over $`H^I`$ indexer heads: <div align="center">
  $`\displaystyle I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j}\, \mathrm{ReLU}\!\left(\mathbf{q}^I_{t,j} \cdot \mathbf{k}^I_s\right)`$ </div>
  - $`\mathbf{q}^I_{t,j}`$ and the per-head weight $`w^I_{t,j}`$ come from the query token; a single key $`\mathbf{k}^I_s`$ comes from the past token; part of each vector is rotated with RoPE.
  - The weights let a query decide which indexer heads to trust.
  - ReLU instead of softmax, for throughput.
- The selector keeps the KV entries $`\mathbf{c}_s`$ with the top-$`k`$ scores ($`k = 2048`$), and core attention runs only on those: <div align="center">
  $`\displaystyle \mathbf{u}_t = \mathrm{Attn}\big(\mathbf{h}_t,\ \{\mathbf{c}_s \mid I_{t,s} \in \mathrm{Top}\text{-}k(I_{t,:})\}\big)`$ </div>
- **Built on MLA's MQA (multi-query attention) mode.** Kernels need each KV entry shared by many queries to be efficient, so DSA runs MLA in the form where all 128 query heads read one latent ([Attention §two modes](attention.md#training-vs-decoding-two-modes-of-the-same-weights)). The top-k set is then shared across all heads of a token.

### Retrofitting: dense warm-up, then sparse training

DSA was added to a finished dense model, DeepSeek-V3.1-Terminus (already extended to 128K), by continued pretraining in two stages:

1. **Dense warm-up (2.1B tokens).**
   - Freeze everything except the indexer and keep dense attention.
   - The target $`p_{t,:}`$ is the main attention distribution, summed over heads and L1-normalized.
   - Train the indexer to match it: <div align="center">
     $`\displaystyle \mathcal{L}^I = \sum_t D_{\mathrm{KL}}\big(p_{t,:} \,\|\, \mathrm{Softmax}(I_{t,:})\big)`$ </div>
2. **Sparse training (943.7B tokens).**
   - Turn on top-2048 selection and train all parameters.
   - The KL term is now computed only over the selected set.
   - The indexer's input is detached, so the indexer learns only from $`\mathcal{L}^I`$ and the main model only from the language-modeling loss.

### Who adopted DSA

- **GLM-5** (Feb 2026).
  - Retrofitted from its mid-training checkpoint with a short indexer warm-up and 20B tokens of sparse adaptation, matching its MLA model on long-context benchmarks with roughly 1.5–2× less attention compute.
  - Its ablation continual-trained each alternative from a GLM-9B full-attention model, keeping half the layers full attention. Every alternative lost on RULER at 128K (a long-context retrieval benchmark), from −5.69 for a searched sliding-window layer pattern to −30.35 for plain interleaved windows; Gated DeltaNet lost 11.28.
  - GLM concludes DSA is lossless by construction, so it can go in every layer. **Windows and recurrent states discard information, while a selector keeps every token reachable.**
  - In RL (reinforcement learning), a non-deterministic top-k kernel made the inference engine and the trainer select different tokens, which wrecked training within a few steps. The deterministic `torch.topk` fixed it. Same failure mode as MoE routing mismatch ([MoE §Router stability](moe.md#router-stability)).
- **Kimi K3.1 Pro** (Oct 2026) replaced K3's 24 Gated MLA layers with Gated DSA for cheaper long context; the other 69 layers stay Kimi Delta Attention ([Linear attention](linear_attention.md)).
- **Baidu ERNIE 5.5**: only 6 of 43 layers use DSA, with the indexer in FP4. The other 37 are heavily compressed attention ([HCA](#hca-compress-by-128-attend-densely)).

Source: [GLM-5 (arXiv 2602.15763)](https://arxiv.org/abs/2602.15763)

## Sharing indices across layers

- [IndexCache (arXiv 2603.12201)](https://arxiv.org/abs/2603.12201) reuses top-k indices across layers, since nearby layers pick similar tokens.
  - **GLM-5.2** (Jun 2026) ships it as "IndexShare": one indexer serves every four sparse layers, for 2.9× fewer FLOPs per token at 1M context.
  - **Mistral Large 4** (Oct 2026) uses indexed MLA on all 72 layers and reuses top-k selections in 28 of them ([Transformers docs](https://huggingface.co/docs/transformers/en/model_doc/mistral_large4)).
- Drafters reuse indices too: GLM-5 and Qwen3.8-Flash-Next across multi-token-prediction (MTP) speculative steps, and Tencent Hy4's drafter shares both KV and the top-2048 positions with its target layers ([Residual stream and depth §MTP](residual_and_depth.md#multi-token-prediction-and-drafters)).
- **Qwen declined**: compressing within a layer relies less on cross-layer similarity, which suits hybrids. In Qwen's 3:1 hybrid, the nearest other softmax layer is four layers away.
- **Sharing indices saves indexer compute but not cache.** [CSA2](#csa2-and-the-hierarchical-indexer-deepseek-v41) shares the KV too.

## Compress, then select: CSA and HCA (DeepSeek-V4)

DeepSeek-V4 (Apr 2026; [arXiv 2606.19348](https://arxiv.org/abs/2606.19348) §2.3) replaces MLA with one shared KV vector per entry ([Attention §shared-KV MQA](attention.md#one-shared-kv-head-shared-kv-mqa)) and compresses the sequence before attention, in two interleaved layer types.

### CSA: compress by $`m = 4`$, then DSA

Compressed Sparse Attention. $`H \in \mathbb{R}^{n \times d}`$ is the layer input, $`c = 512`$ the head dim:

1. Compute two series of KV entries, $`C^a = H W^{aKV}`$ and $`C^b = H W^{bKV}`$, and matching per-channel compression logits $`Z^a = H W^{aZ}`$, $`Z^b = H W^{bZ}`$ (all $`n \times c`$).
2. Compressed entry $`i`$ pools block $`i`$'s $`m`$ tokens from series $`a`$ *and* the previous block's $`m`$ tokens from series $`b`$. A softmax over those $`2m`$ logits, plus learnable positional biases $`B^a, B^b \in \mathbb{R}^{m \times c}`$, gives per-channel weights: <div align="center">
   $`\displaystyle [S^a_{mi:m(i+1)-1};\, S^b_{m(i-1):mi-1}] = \mathrm{Softmax}_{\mathrm{row}}\big([Z^a_{mi:m(i+1)-1} + B^a;\, Z^b_{m(i-1):mi-1} + B^b]\big)`$ </div>
3. The entry is the weighted sum, elementwise per channel ($`\odot`$): <div align="center">
   $`\displaystyle C^{\mathrm{Comp}}_i = \sum_{j=mi}^{m(i+1)-1} S^a_j \odot C^a_j + \sum_{j=m(i-1)}^{mi-1} S^b_j \odot C^b_j`$ </div>
4. Each entry sees $`2m`$ tokens, but consecutive entries overlap by $`m`$, so the sequence still shrinks to $`n/m`$.
   - V4 doesn't say why it overlaps. NSA's stated reason for the same trick was to avoid fragmenting information at block boundaries.
5. The indexer compresses its own keys the same way. Its queries come from the low-rank query latent $`\mathbf{c}^Q_t`$ shared with the main attention queries. It scores only completed compressed blocks ($`s < \lfloor t/m \rfloor`$) with the DSA formula.
6. Top-k keeps 512 compressed entries (Flash) or 1,024 (Pro), i.e. 2,048 or 4,096 tokens' worth. V4 says a smaller top-k than V3.2's improves efficiency on short and medium-length texts.

### HCA: compress by 128, attend densely

- Heavily Compressed Attention uses the same pooling with one series, no overlap, and $`m' = 128`$.
- No selection: every query attends to all $`n/128`$ entries, about 8K at 1M tokens, cheap enough to read densely.
- **CSA is a fine-grained but partial view of the past; HCA is a coarse but complete one.**

### The sliding-window branch: what causality costs

- A query may only attend to completed compressed blocks, so it can't see the rest of its own block (up to 3 tokens for CSA, 127 for HCA), and those recent tokens matter most.
- Both layer types therefore add the most recent $`n_{\mathrm{win}} = 128`$ *uncompressed* KV entries, which core attention reads together with the compressed ones.

### Layout, precision and cost

- **Layout.** V4-Flash: the first two layers are pure sliding-window attention, then CSA and HCA alternate. V4-Pro: the first two layers are HCA, then they alternate.
- **Precision.** The indexer's query–key path runs in FP4 via quantization-aware training, doubling the top-k selector's speed at 99.7% recall of the selected entries.
- **Cost at 1M tokens.** V4-Pro needs 27% of V3.2's per-token FLOPs and 10% of its KV cache.
- **Training.** V4-Flash trained dense for the first 1T tokens, then sparse from 64K sequence length on, after a short indexer warm-up. Pro had a longer dense stage.

## Block-sparse indexers: MSA and QSA

MiniMax and Qwen select *blocks* instead of tokens and keep DSA's 2,048-token budget (MiniMax: 16 blocks of 128, later 128 of 16; Qwen: 512 of 4).

### MiniMax Sparse Attention (M3, Jun 2026)

Source: [MSA (arXiv 2606.13392)](https://arxiv.org/abs/2606.13392).

- MiniMax-M2 had gone back to full attention after its linear hybrid ([Linear attention §the case against](linear_attention.md#the-case-against-minimax-m2)). M3 makes softmax sparse instead, to reuse existing software and hardware infrastructure.
- **Index branch.** One index query head per GQA group and one shared 128-dim index key score every past token. Scores are max-pooled to 128-token blocks, and each GQA group keeps its top 16 blocks (2,048 tokens), always including its own block.
- **Main branch.** Exact GQA softmax attention over the selected blocks.
- **Training.** A KL loss matches the index scores to the main branch's attention (detached, group-averaged) on the selected blocks; a stop-gradient on the index branch's input keeps it off the backbone. Training starts with a full-attention warm-up, and MSA can also convert GQA checkpoints with little loss.
- **In M3**, the first 3 layers are dense and the remaining 57 MSA.
- **Results.** On a 109B test model trained from scratch, MSA matched GQA and needed 28.4× less attention compute per token at 1M context.

### MSA2 (M4, Dec 2026)

- **The main branch becomes shared-KV MQA**: 128 query heads read one 256-dim vector per token ([Attention §shared-KV MQA](attention.md#one-shared-kv-head-shared-kv-mqa)).
- **Finer blocks.** MSA needed 128-token blocks to keep kernel arithmetic intensity up. With 128 heads on one KV vector, compute density comes from the heads instead.
  - So MSA2 keeps 128 blocks of 16 tokens: the same 2,048-token budget at 8× finer granularity.
  - Sixteen tokens is still contiguous enough for efficient HBM (GPU high-bandwidth memory) and SSD transfers.
- **Compressed multi-head indexer.** 16 index query heads and one 128-dim index key, with keys pooled 4× by a learned per-layer query. A block's score is the max over heads and windows, so scoring needs no exponentials.
- **Lookahead.** Layer $`n`$'s blocks are chosen from layer $`n-2`$'s residual stream, leaving two MoE blocks of time to prefetch the KV blocks from host memory or SSD. M4 targets HBM-limited accelerators like Huawei's Ascend 950DT, with half a GB300's HBM.

### Qwen Sparse Attention (Qwen3.8-Flash-Next, Qwen4)

Source: [Qwen3.8-Flash-Next report](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf) §2.1.2.

- Replaces the one-in-four full-attention layers of Qwen's Gated DeltaNet hybrid ([Linear attention](linear_attention.md)), introduced during continued pretraining.
- **Indexer.** MQA with 4 query heads and one key head. Keys are average-pooled into blocks of $`r = 4`$ tokens and normalized before partial RoPE at the block's start position, so the pooling never averages token representations with different rotary phases.
- **Scoring.** Sum over heads of $`\mathrm{ReLU}(\mathbf{q}_{ih} \cdot \bar{\mathbf{k}}_b)`$, only for fully observed blocks. The budget $`K = 2048`$ becomes 512 blocks plus the current incomplete block, and indexer cost drops from $`O(n^2)`$ to $`O(n^2/r)`$.
- **Training.** Indexer-only KL warm-up (1,000 steps, ~2B tokens; teacher scores max-pooled to blocks), then ~200B tokens of joint training.
- **Results.** It beat its own full-attention baseline, e.g. MRCR at 1M (OpenAI's multi-round co-reference resolution benchmark, 8 needles) went 20.7 → 26.4, with kernels 7.6× faster in prefill at 1M.

## CSA2 and the hierarchical indexer (DeepSeek-V4.1)

DeepSeek-V4.1-Flash (Sep 2026; [arXiv 2609.19969](https://arxiv.org/abs/2609.19969) §2.3) frames KV cost as three multiplicative axes: entry size (GQA, MLA), the sequence (V4's compression), and layers. Compressed Sparse Attention 2 (CSA2) attacks all three and drops HCA: every global layer is CSA2.

- **Simpler compressor.** No overlapping blocks or learned positional bias, and the indexer key is projected from the main KV entry.
- **Three statically assigned modes**, each with its own query and sliding-window KV:
  - **Full**: compute main KV, indexer key and fresh top-k.
  - **Reindex**: reuse an earlier layer's main KV and indexer key, but score them with this layer's own indexer query.
  - **Reuse**: reuse both the KV and the top-k indices, with no indexer work.
- **Layout.** The 40 layers form a causal encoder (20) and a decoder (20); see [Attention §cross-layer sharing](attention.md#fewer-layers-storing-kv-cross-layer-sharing).
  - Encoder: 2 sliding-window layers, then three groups of one Full and five Reuse layers, at compression 2.
  - Decoder: uncompressed. One Full layer computes the global KV from the encoder's last hidden state; after it, every fourth layer is Reindex and the rest are Reuse.
  - So the whole model stores only four global KV caches.
- **Hierarchical sparse indexer (decoder only, added in post-training).** The decoder's Full layer keeps its own top-512 and also picks the 2,048 best 8-position blocks, a 16,384-position candidate pool. Later Reindex layers score only that pool, so **their cost per query no longer grows with context length**.
- **FP4 main KV cache** (quantization-aware training in post-training), with one scale per 16 channels. It's safe because after RMSNorm the 512-dim entry's norm is at most about $`\sqrt{512} \approx 22.6`$.
- **Result.** 890 bytes of global KV per token, about ¼ of V4-Flash, and decode FLOPs nearly flat in context length.
- **Training.** Sparse from scratch at 64K sequence length, with no dense warm-up.

## Retrofit or train sparse from scratch?

- **Retrofitted onto a dense checkpoint:** DeepSeek-V3.2, GLM-5 and Qwen's QSA. It's cheap because it rides on the long-context stage that happens anyway (CS336's order: short-context pretraining, long-context extension, then post-training).
- **Trained sparse early or from the start:** NSA's research model, DeepSeek-V4 and V4.1, and MiniMax's 109B MSA test model.
- **The tension.** MiniMax's [failed retrofit](#localglobal-stacks) converted to sliding-window hybrids, which drop information.
- My read: selection doesn't remove anything a head could reach, which is GLM's "lossless by construction" argument. That would explain why retrofitting works for indexers but not for windows or linear layers.
- Open question: is the dense phase needed at all? V4.1 says no, at least for the main KV. Its hierarchical indexer is still added in post-training.

## Who deviates

| Model | Selection unit | Budget per query | Sequence compression | Indexer | Shared across layers | How introduced |
|---|---|---|---|---|---|---|
| **NSA** (paper) | 64-token blocks | 16 blocks + 512-token window | 32-token blocks, stride 16 | none: compressed-branch scores | no | from scratch |
| **DeepSeek-V3.2** | token | 2,048 | none | 64 heads × 128, FP8 | no | retrofit, 2.1B + 943.7B tokens |
| **GLM-5** / **GLM-5.2** | token | 2,048 | none | DSA's | GLM-5.2: one indexer per 4 layers | retrofit, 20B tokens |
| **Kimi K3.1 Pro** | token | 2,048 | none | 32 heads × 128, no RoPE | no | replaces K3's Gated MLA |
| **Mistral Large 4** | token | 2,048 | none | 32 heads × 128 | 28 of 72 indexers shared | not stated |
| **DeepSeek-V4** | compressed entry | 512 (Flash) / 1,024 (Pro) entries + 128 window | 4× (CSA, overlapping), 128× (HCA, dense) | 64 heads × 128, FP4 | no | sparse after 1T dense tokens |
| **MiniMax M3** (MSA) | 128-token blocks | 16 blocks per GQA group | none | 1 query per GQA group, 1 key, max-pooled | no | from scratch or converted |
| **MiniMax M4** (MSA2) | 16-token blocks | 128 blocks | index keys 4× | 16 queries, 1 key, max scoring | selection computed 2 layers early | not stated |
| **Qwen3.8-Flash-Next** / **Qwen4** (QSA) | 4-token blocks | 512 blocks + current block | index keys 4× (before RoPE) | 4 queries, 1 key, ReLU | no (deliberately) | continued pretraining, ~2B + ~200B tokens |
| **DeepSeek-V4.1** (CSA2) | entry (2 tokens encoder, 1 decoder) | 512 entries + 128 window | 2× encoder, none decoder | 32 heads × 128; decoder pool of 16,384 | KV and indices (4 global caches, 40 layers) | from scratch |
