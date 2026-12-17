# Linear Attention and Hybrid Stacks

Linear attention swaps softmax attention's growing KV (key–value) cache for a fixed-size recurrent state. 

Primary sources:
- the Stanford CS336 lecture on [attention alternatives and mixture of experts](https://www.youtube.com/watch?v=cKSwj_qZ8Jg)
- [Gated Delta Networks (arXiv 2412.06464)](https://arxiv.org/abs/2412.06464)
- [Kimi Linear (arXiv 2510.26692)](https://arxiv.org/abs/2510.26692)
- [MiniMax-01 (arXiv 2501.08313)](https://arxiv.org/abs/2501.08313)
- Raschka's [Beyond Standard LLMs](https://magazine.sebastianraschka.com/p/beyond-standard-llms)

Costs per attention type are in [Performance basics §Attention](../performance/basics.md#attention).

## The default (late 2026)

- **The linear layer is a gated delta rule**: Gated DeltaNet (GDN) at Qwen, Kimi Delta Attention (KDA) at Kimi, GLM and Ant Ling. See [Decay and the delta rule](#decay-and-the-delta-rule-mamba-2--deltanet--gated-deltanet--kda).
- **Three linear layers per global layer.** See [Hybrid ratios](#hybrid-ratios-how-much-softmax-to-keep).
- **Train chunkwise, decode recurrently.** See [From softmax to a recurrent state](#from-softmax-to-a-recurrent-state).
- **The global layer is increasingly sparse.** See [Sparse attention](sparse_attention.md#block-sparse-indexers-msa-and-qsa).
- **Position comes from the linear layers** at Kimi and GLM, whose global layers use NoPE (no positional encoding). Qwen keeps partial RoPE. See [Positional Encoding](positional.md#in-linear-hybrids-the-linear-layers-carry-position).
- **Nobody ships a purely linear model, and converting a trained dense model is the hard case.** See [The case against](#the-case-against-minimax-m2).

## From softmax to a recurrent state

Notation: $`\mathbf{q}_t, \mathbf{k}_t \in \mathbb{R}^{d_k}`$ and $`\mathbf{v}_t \in \mathbb{R}^{d_v}`$ are the query, key and value of token $`t`$ (column vectors, one head), and $`N`$ is the sequence length.

1. Causal softmax attention computes $`\mathbf{o}_t = \sum_{j \le t} \mathrm{softmax}_j(\mathbf{q}_t^\top \mathbf{k}_j / \sqrt{d_k})\, \mathbf{v}_j`$. In matrix form, $`\mathrm{softmax}(QK^\top)V`$ costs $`O(N^2 d_k)`$ because every query meets every key.
2. Drop the softmax (or replace it with a feature map applied to $`\mathbf{q}`$ and $`\mathbf{k}`$ separately). Then associativity lets us regroup the product. **That swaps the $`N^2`$ for $`d_k d_v`$, which is in the thousands rather than the millions**: <div align="center">
   $`\displaystyle (QK^\top)V \;\to\; Q(K^\top V): \qquad O(N^2 d_k) \;\to\; O(N d_k d_v)`$ </div>
3. Causally, $`K^\top V`$ becomes a running sum. Define the state $`S_t = \sum_{j \le t} \mathbf{k}_j \mathbf{v}_j^\top`$, which gives an RNN (recurrent neural network) whose hidden state is a matrix: <div align="center">
   $`\displaystyle S_t = S_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top, \qquad \mathbf{o}_t = S_t^\top \mathbf{q}_t`$ </div>
4. $`S`$ is a $`d_k \times d_v`$ key-value association matrix. Its memory is constant in $`N`$, and the total compute is $`O(Nd^2)`$. Decoding carries $`S`$ forward at $`O(1)`$ per token instead of reading the whole KV cache.
5. Steps 3 and 4 are an exact rewrite of step 2. **The only lossy step is dropping the softmax.**

- **Chunkwise training.** Neither the fully parallel form nor a token-by-token recurrence suits a GPU, so kernels split it into chunks of $`C`$ tokens.
  - Within a chunk they compute the masked quadratic form $`(QK^\top \odot M)V`$, with $`M`$ the causal mask; across chunks they carry the state.
  - This is how GDN and KDA are trained, and the tiling of MiniMax's [lightning attention](#lightning-attention).
- **The rule that keeps the duality**: **any gate is fine as long as it depends on the current input $`x_t`$ and not on the state.** An LSTM's (long short-term memory network's) state-dependent gates would force a sequential scan.
- **Why plain linear attention isn't enough.** The state only ever adds outer products, so nothing is forgotten and keys interfere with each other in a finite matrix. It fails needle-in-a-haystack retrieval ([below](#lightning-attention)).

Source: CS336 at [06:00](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=360s), [14:31](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=871s), [21:26](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=1286s).

## Decay and the delta rule: Mamba-2 → DeltaNet → Gated DeltaNet → KDA

### Decay: Mamba-2

- Mamba-2 is linear attention plus a forget gate $`\gamma_t \in (0, 1)`$, one scalar per head computed from $`x_t`$: <div align="center">
  $`\displaystyle S_t = \gamma_t S_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top`$ </div>
- It came out of state-space-model theory (Mamba), and its paper calls the parallel/recurrent equivalence SSD (state space duality).

Source: [Mamba-2, arXiv 2405.21060](https://arxiv.org/abs/2405.21060) · [Mamba, arXiv 2312.00752](https://arxiv.org/abs/2312.00752) · [CS336 at 12:37](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=757s)

### The delta rule as a gradient step

DeltaNet (Schlag et al., made trainable at scale by Yang et al.) treats the state as a memory to be *corrected* rather than accumulated:

1. Under key $`\mathbf{k}_t`$ the state currently returns $`\hat{\mathbf{v}} = S_{t-1}^\top \mathbf{k}_t`$.
2. Score that against the value we want stored with $`\mathcal{L}(S) = \tfrac{1}{2}\|S^\top \mathbf{k}_t - \mathbf{v}_t\|^2`$, whose gradient is $`\nabla_S \mathcal{L} = \mathbf{k}_t (S^\top \mathbf{k}_t - \mathbf{v}_t)^\top`$.
3. Take one gradient step with learning rate $`\beta_t \in (0, 1)`$, the write strength computed from $`x_t`$: <div align="center">
   $`\displaystyle S_t = S_{t-1} - \beta_t \mathbf{k}_t (S_{t-1}^\top \mathbf{k}_t - \mathbf{v}_t)^\top = (I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) S_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top`$ </div>
4. Read it as "erase, then write". $`(I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)`$ projects out what was stored along $`\mathbf{k}_t`$, and $`\beta_t \mathbf{k}_t \mathbf{v}_t^\top`$ writes the new value. With a unit-norm key and $`\beta_t = 1`$ it is an exact overwrite, hence the L2-normalized keys.

- **The update is one step of online least squares on (key, value) pairs.** It was reinvented in fast-weight programmers and test-time training.
- The catch for training: a product of $`(I - \beta \mathbf{k}\mathbf{k}^\top)`$ matrices is no longer a sum of outer products. The chunkwise kernel needs a WY (compact Householder-product) representation per chunk, which is what Yang et al. contributed.

Source: [Schlag et al., arXiv 2102.11174](https://arxiv.org/abs/2102.11174) · [Yang et al., arXiv 2406.06484](https://arxiv.org/abs/2406.06484) · [CS336 at 17:58](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=1078s)

### Gated DeltaNet: decay and delta together

- Gated DeltaNet ("Improving Mamba2 with Delta Rule") first decays the state by $`\alpha_t \in (0, 1)`$, Mamba-2's scalar per-head gate, then does the delta update: <div align="center">
  $`\displaystyle S_t = \alpha_t (I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) S_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top, \qquad \mathbf{o}_t = S_t^\top \mathbf{q}_t`$ </div>
- The two gates do different jobs: $`\alpha_t`$ near 0 wipes the whole memory, which is useful at a context switch. $`\beta_t`$ edits one key's slot without touching the rest.
- As shipped, $`\mathbf{q}, \mathbf{k}, \mathbf{v}`$ each get a short causal convolution (kernel 4 in Qwen3-Next) and an activation, $`\mathbf{q}, \mathbf{k}`$ are L2-normalized, and the output is normalized and gated.
- Qwen3-Next picked GDN over sliding-window attention (SWA) and Mamba-2 for its stronger in-context learning.

### KDA: a decay per channel

- Kimi Linear's Kimi Delta Attention (KDA) makes the memory decay channel-wise. GDN's scalar $`\alpha_t`$ becomes a diagonal matrix $`\mathrm{Diag}(\boldsymbol{\alpha}_t)`$, $`\boldsymbol{\alpha}_t \in (0,1)^{d_k}`$, so each key channel forgets at its own rate: <div align="center">
  $`\displaystyle S_t = (I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\, \mathrm{Diag}(\boldsymbol{\alpha}_t)\, S_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top`$ </div>
- Kimi reads per-channel decay rates as a learned positional encoding, so it drops RoPE from its MLA layers ([Positional Encoding](positional.md#in-linear-hybrids-the-linear-layers-carry-position)).
- **The cost is numerical.** The chunkwise form divides by each chunk's cumulative decay, a product of factors in $`(0, 1)`$ whose reciprocal can overflow.
  - Kimi Linear works in log space over 16-token tiles, which leaves the diagonal tiles as explicit position-pair computations, the main intra-chunk bottleneck.
  - Kimi K3 bounds the per-step log-decay to $`(-5, 0)`$ with a scaled sigmoid. A 16-token tile's cumulative log-decay then stays above $`-80`$, the reciprocal fits in BF16, and all tiles run as dense Tensor Core matmuls.
- The rest of the layer matches GDN, plus an output gate (low-rank in Kimi Linear, full-rank in K3). Kimi Linear says the gate also alleviates attention sinks, like [gated attention](attention.md#letting-a-head-attend-to-nothing-sinks-and-output-gates).

## Lightning attention

- Lightning attention is MiniMax's I/O-aware kernel for TransNormer-style linear attention. It tiles blocks to avoid the slow causal cumulative sum, and has no delta-rule write.
- **The scaling study that justified the hybrid.** MiniMax trained softmax, pure-lightning and hybrid models (70M–7B).
  - Pure lightning attention matched softmax on most downstream tasks but fell short on needle-in-a-haystack retrieval.
  - The hybrid, with softmax in place of every 8th layer, matched or beat softmax on retrieval and extrapolation.
- **MiniMax-01** (Jan 2025) shipped that 7:1 pattern.
- **Hybrids want depth.** MiniMax found deeper hybrids beat shallower ones, which needed many more softmax layers to keep up.
  - So they used DeepNorm post-norm, because pre-norm's identity path reduces a model's effective depth. In their ablation, post-norm beat pre-norm on every metric ([block.md](block.md#where-the-norm-goes-post-ln--pre-ln--sandwich-and-output-norms)).

## Hybrid ratios: how much softmax to keep

- **Why keep softmax at all.** Qwen3.8-Flash-Next's report says its one-in-four full-attention layers keep exact token-level retrieval, which no finite-state memory reproduces. The recurrent layers summarize the prefix and the global layers do the lookups.
- A ByteDance Seed / UC Santa Cruz study (models up to 1.3B, linear-to-full ratios 3:1 to 24:1) found loss barely moved with the ratio, but RULER retrieval improved with more full-attention layers. They recommend 3:1 to 6:1 for HGRN-2 or GatedDeltaNet.

The 2025–26 progression:

- Mamba-2 hybrids:
  - Nemotron-H 8B: 4 attention layers among 52.
- **Qwen3-Next / Qwen3.5**: 3 GDN : 1 gated attention.
  - Qwen3-Next's blog says the 3:1 mix consistently beat any single-mechanism architecture.
  - Qwen3.5 (Feb 2026) applied it to the whole family, from the 397B MoE down to the dense 27B.
  - In Qwen's later ablation (25B total, 3B active), the GDN hybrid averaged 53.8 vs 49.9 for full attention, with an SWA hybrid in between.
- **Kimi Linear**: 3 KDA : 1 MLA.
  - With the same training recipe it beat full MLA by a sizeable margin.
  - It cut KV cache use by up to 75% and decoded up to 6× faster at 1M tokens.
- **The global layer itself goes sparse.** Qwen3.8-Flash-Next and Qwen4 replace full attention with Qwen Sparse Attention (QSA), and Kimi K3.1 replaces gated MLA with gated DeepSeek Sparse Attention (DSA) ([Sparse attention](sparse_attention.md#deepseek-sparse-attention-dsa)).

Sources: [Hybrid linear attention study, §4 and Appendix C](https://arxiv.org/html/2507.06457) · [GLM-5.3-Flash config](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) · [GLM-5.3-Flash Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm5_next/modeling_glm5_next.py)

## The case against: MiniMax M2

- MiniMax-M2 (Oct 2025) went back to full attention, for three reasons.
  1. **Evaluation.** On MMLU, BBH, MATH and LongBench the hybrid looked as good as full attention, but at scale it showed clear deficits on complex multi-hop reasoning. Proxy metrics for that gap were hard to trust, and a significant signal on hard tasks costs a lot of compute.
  2. **Infrastructure.** Many linear architectures are memory-bound even in training. The theoretical crossover with full attention is a few thousand tokens, but reaching it needed low-precision state storage (linear attention is far more sensitive to numerical precision), prefix caching, and speculative decoding, none of them solved yet.
  3. **Converting an existing model fails.** Their continued-pretraining attempt at a sliding-window hybrid lost long-context retrieval, because retrieval and induction heads form early in pretraining ([Local/global stacks](sparse_attention.md#localglobal-stacks) has the numbers).
- MiniMax's next move (M3) was sparse *softmax* attention, which reuses existing infrastructure ([Sparse attention](sparse_attention.md#block-sparse-indexers-msa-and-qsa)).
- **GLM-5's conversion experiment** points the same way. Zhipu continually trained a dense checkpoint on 190B tokens at 64K context, keeping half the layers full attention.
  - Every conversion lost RULER (a synthetic long-context benchmark) points at 128K, from 5.69 for SWA with searched layer placement to 30.35 for naively interleaved SWA.
  - The linear conversions landed in between: GDN, and SimpleGDN, a parameter-free conversion that maps the pretrained Q, K, V projections into the recurrence.
  - They chose DSA instead ([Sparse attention](sparse_attention.md#deepseek-sparse-attention-dsa)).
- **IBM's Granite 4.1** (Apr 2026) is dense only; Granite 4.0 had Mamba-2 hybrids (4.0-H) and dense variants.
- **Reconciling the two camps.** The wins (Qwen, Kimi, Olmicro) come from hybrids trained from scratch; the losses from converting a dense model (MiniMax, GLM-5) or from 2025 serving infrastructure.

Sources: [Why did M2 end up as a full attention model?](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model) · [Granite 4.1 launch](https://research.ibm.com/blog/granite-4-1-ai-foundation-models) · [Granite 4.0 variants](https://www.ibm.com/granite/docs/models/granite4-0)

## Serving a hybrid

- **The state replaces the KV cache** in every linear layer: one $`d_k \times d_v`$ matrix per head, the same size at any context length (~2 MiB per layer, see [Performance basics](../performance/basics.md#linear-attention--gated-deltanet)). Only the global layers still grow a KV cache.
- **Why prefix caching and speculative decoding get harder.** A KV cache can be cut back to any earlier position; a recurrent state can't.
  - Reusing a shared prefix means storing snapshots of the state at chosen positions.
  - Rejecting draft tokens in speculative decoding means rolling the state back to before them.
- **My benchmark: Qwen3.5-27B (16 global layers) vs the dense Qwen3-VL-32B (64 layers), decoding at 8K context.**
  - The 27B reads 4× less KV cache per request (131 vs 524 MB).
  - But its 48 GDN layers also read 75 MB of state and write the updated 75 MB back every step. HBM reads and writes share the same bandwidth, so the per-request traffic is only 1.86× smaller (281 vs 524 MB).
  - Measured asymptotic decode slope: 1.94×. At batch 1, where weight reads dominate both models, the gap is just 1.05×.
  - **A recurrent state is cheap to store but gets rewritten every token, so it costs bandwidth twice.**

## Who deviates

| Model | Linear layer | Linear : global | Global layer | Positions on global layers | Trained as a hybrid from |
|---|---|---|---|---|---|
| **MiniMax-01 / M1** | lightning attention | 7:1 | softmax GQA | partial RoPE (half) | scratch |
| **Granite 4.0-H** | Mamba-2 | 9:1 | softmax GQA | NoPE | scratch |
| **Nemotron 3 Super** | Mamba-2 | 5:1 | softmax GQA | RoPE | scratch |
| **Qwen3-Next / Qwen3.5** | GDN | 3:1 | gated attention | partial RoPE (25%) | scratch |
| **Qwen3.8-Flash-Next / Qwen4** | GDN | 3:1 | QSA | partial RoPE (25%) | scratch (QSA in continued pretraining) |
| **Kimi Linear** | KDA | 3:1 | MLA | NoPE | scratch |
| **Kimi K3** | KDA | 3:1, plus a final MLA layer | gated MLA | NoPE | scratch |
| **Kimi K3.1 Pro** | KDA | 3:1 | gated DSA | NoPE | K3 |
| **Olmicro** | GDN | 4:1 | full attention | NoPE | scratch |
| **Ling 3.0** | KDA | 5:1 | MLA | — | scratch |
| **GLM-5.3-Flash** | KDA | ~3:1 (34 : 11) | MLA + DSA | NoPE | new base model |
| **MiniMax-M2** | none | full attention | GQA | partial RoPE (half) | — |

Layer counts are from each model's `config.json`; "—" means not stated.
