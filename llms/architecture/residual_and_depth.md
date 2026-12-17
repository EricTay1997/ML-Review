# Residual Stream and Depth

2026 models changed the residual stream itself (widening it, constraining how it mixes, re-reading earlier layers). 

This document also covers how they get more depth than they store parameters for: looping layers, and predicting more than one token. 

Primary sources: [mHC: Manifold-Constrained Hyper-Connections (arXiv 2512.24880)](https://arxiv.org/abs/2512.24880), the [DeepSeek-V4](https://arxiv.org/abs/2606.19348) and [DeepSeek-V4.1](https://arxiv.org/abs/2609.19969) reports, the [Beam technical report (arXiv 2611.26358)](https://arxiv.org/abs/2611.26358), the [Qwen3.8-Flash-Next tech report](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf), Thinking Machines' [Inkling 2 Mini post](https://thinkingmachines.ai/news/inkling-2-mini/), and Raschka's [GPT-6 Astra, Looped Transformers, and Hidden Reasoning](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and). See also GPT-2's $`1/\sqrt{2N}`$ residual init in [NLP Pre-Training](../../fundamentals/dl/17_nlp/pre_training.md), and [Attention §cross-layer sharing](attention.md#fewer-layers-storing-kv-cross-layer-sharing) for DeepSeek-V4.1's causal encoder–decoder.

## The default (late 2026)

This area hasn't converged.

- **Still one pre-norm residual stream in most models.** The changes below are 2026 additions, mostly in the largest Chinese models and in Beam.
- **The frontier widens the stream to 4 copies with controlled mixing.** See [Hyper-connections → mHC](#hyper-connections--mhc) and [Other wide-residual designs](#other-wide-residual-designs).
- **Bound the stream's magnitude explicitly**, because it is increasingly stored in low precision. See [Why the residual stream grows](#why-the-residual-stream-grows).
- **Let layers read earlier layers selectively** instead of from one running sum. See [Attention residuals](#attention-residuals-attend-over-depth).
- **Looping adds depth per stored parameter.** See [Looped transformers](#looped-recurrent-depth-transformers).
- **Drafting and backbone training can be decoupled.** See [MTP and drafters](#multi-token-prediction-and-drafters).

## Why the residual stream grows

- In a pre-norm network every sublayer *adds* to the stream and nothing removes from it: $`\mathbf{x}_n = \sum_{t=1}^{n} \mathbf{h}_t`$, where $`\mathbf{h}_t`$ is the output of sublayer $`t`$ (attention, MLP or MoE).
  - If the $`\mathbf{h}_t`$ were independent with equal RMS (root mean square) $`c`$, the stream's RMS would grow like $`c\sqrt{n}`$. Correlated writes make it grow faster.
  - In Beam 1.0, the residual stream's L2 norm grew from ~2 in early layers to ~200 in late ones ([Pretraining Beam 2.0](https://reflection.ai/blog/pretraining-beam2), Figure 6).
- **Why it matters, part 1: later writes get drowned out.** Every block reads the same stream, so a feature written early competes with everything written after it.
- **Why it matters, part 2: low precision.** Beam computes the whole residual stream in FP32. Qwen stores it in FP8, halving its memory traffic with almost no quality loss, which only works because its gates (in [Gated Residual](#qwens-gated-residual-gates-instead-of-mixing), gated attention and Gated DeltaNet) bound what gets written.
- Fixes, from cheapest: a norm on each sublayer's output ([block.md](block.md#where-the-norm-goes-post-ln--pre-ln--sandwich-and-output-norms); Beam's $`1/\sqrt{L}`$ output gains); rescaling the stream with depth ([DSRes](#beam-depth-scaled-residual-dsres)); widening the stream with mixing that provably can't amplify it ([mHC](#hyper-connections--mhc)).

## Hyper-connections → mHC

### Hyper-connections (HC)

- [Hyper-Connections (Zhu et al., ByteDance, arXiv 2409.19606)](https://arxiv.org/abs/2409.19606) generalize residual connections with a learned $`n \times n`$ mixing matrix across $`n`$ parallel residual streams.
- In DeepSeek-V4's notation, the residual state before layer $`l`$ is $`X_l \in \mathbb{R}^{n \times d}`$ ($`n`$ streams of width $`d`$), and layer $`l`$ is a function $`\mathcal{F}_l: \mathbb{R}^d \to \mathbb{R}^d`$ (an attention or MoE sublayer). The update is <div align="center">
  $`\displaystyle X_{l+1} = B_l X_l + C_l\, \mathcal{F}_l(A_l X_l)`$ </div>
  - $`A_l \in \mathbb{R}^{1 \times n}`$ is the **input mapping**: it mixes the $`n`$ streams into the single $`d`$-dimensional input the layer sees.
  - $`C_l \in \mathbb{R}^{n \times 1}`$ is the **output mapping**: it writes the layer's output back into each stream.
  - $`B_l \in \mathbb{R}^{n \times n}`$ is the **residual mapping**: it mixes the streams with each other.
  - With $`n = 1`$ and $`A = B = C = 1`$ this is the ordinary residual connection.
- **It's cheap.** The layers still run at width $`d`$, so residual width becomes a scaling axis decoupled from the hidden size.
- **But it doesn't scale.** Across $`L - l`$ layers the stream is multiplied by $`\prod_i B_i`$, an unconstrained product, so the signal can explode or vanish exponentially.
  - In the mHC paper's 27B models, the composite mapping's gain reached nearly 3000, with loss spikes and gradient-norm blowups.
  - The paper's framing: HC breaks the **identity mapping property** that made residual connections work (the shallow signal reaching deep layers unmodified).

### mHC: constrain the mixing to doubly stochastic matrices

- mHC (manifold-constrained hyper-connections, DeepSeek) keeps HC but constrains $`B_l`$ to the Birkhoff polytope, the set of **doubly stochastic** matrices: non-negative entries, with every row and every column summing to 1. <div align="center">
  $`\displaystyle B_l \in \mathcal{M} := \{M \in \mathbb{R}^{n \times n} \mid M\mathbf{1}_n = \mathbf{1}_n,\ \mathbf{1}_n^\top M = \mathbf{1}_n^\top,\ M \geq 0\}`$ </div>
- Why this fixes the explosion:
  1. By the Birkhoff–von Neumann theorem, every doubly stochastic matrix is a convex combination of permutation matrices: $`B = \sum_k \theta_k P_k`$ with $`\theta_k \geq 0`$ and $`\sum_k \theta_k = 1`$.
  2. Permutation matrices are orthogonal, so $`\|P_k\|_2 = 1`$. By the triangle inequality, $`\|B\|_2 \leq \sum_k \theta_k \|P_k\|_2 = 1`$. **The residual mixing can never amplify the stream**, in the forward pass or the backward pass.
  3. The set is closed under multiplication: if $`B_1\mathbf{1} = \mathbf{1}`$ and $`B_2\mathbf{1} = \mathbf{1}`$ then $`B_1 B_2 \mathbf{1} = \mathbf{1}`$, the same for columns, and products of non-negative matrices are non-negative. So the composite $`\prod_i B_i`$ over any number of layers is still doubly stochastic and can't explode with depth.
  4. With $`n = 1`$ the constraint forces $`B = 1`$, the plain residual connection.
- How it's enforced:
  - The input and output mappings are bounded with sigmoids, $`A_l = \sigma(\tilde{A}_l)`$ and $`C_l = 2\sigma(\tilde{C}_l)`$, to keep them non-negative and avoid signal cancellation between streams.
  - $`B_l`$ is projected with the Sinkhorn-Knopp algorithm: exponentiate the raw parameters, $`M^{(0)} = \exp(\tilde{B}_l)`$, then alternate column and row normalization, $`M^{(t)} = \mathcal{T}_r(\mathcal{T}_c(M^{(t-1)}))`$, for $`t_{\max} = 20`$ iterations.
  - In V4 and V4.1 the coefficients are token-wise: $`(A_l, B_l, C_l)`$ are predicted from $`X_l`$ by a small normalization-plus-projection.
- Result: in the 27B experiments, mHC's maximum composite gain is about three orders of magnitude below HC's, training is stable, and it keeps HC's benchmark gains. With $`n = 4`$, the training overhead is 6.7% after kernel work.
- DeepSeek-V4's block, with mixing around both the attention and the MoE sublayer:
  - ![residual_v4_mhc_block.png](images/residual_v4_mhc_block.png)[Source](https://arxiv.org/abs/2606.19348)

### Where mHC shipped

- **DeepSeek-V4**, with $`n_{hc} = 4`$.
- **DeepSeek-V4.1-Flash: Single-Pass mHC.** The plain version needs three sequential kernels per block, because the input mixing $`A_l X_l`$ waits for coefficients computed from all of $`X_l`$. That costs $`(4n + 4)d`$ activation reads and writes per token, twice the $`(2n + 2)d`$ lower bound.
  - The fix: each block uses the *previous* block's input-mixing coefficients, $`X_{l+1} = B_l X_l + C_l \mathcal{F}_l(A_{l-1} X_l)`$. With the dependency gone, one fused kernel ("Mega-mHC") reads the stream once and writes it once.
  - This costs negligible quality; the fused kernel is for deployment.
- **GLM-5.3-Flash** (four streams, alongside its [KDA and MLA-DSA hybrid](linear_attention.md)) and **Baidu ERNIE 5.5-Flash-Preview** also use mHC.

Sources: [GLM-5.3-Flash model card](https://huggingface.co/zai-org/GLM-5.3-Flash) · [Config](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)

## Other wide-residual designs

### Beam: depth-scaled residual (DSRes)

- Beam (Reflection, 2026) keeps a single stream and rescales it by $`1/\sqrt{n}`$, with $`n`$ the number of sublayers (not layers) so far: <div align="center">
  $`\displaystyle \mathbf{x}_n = \frac{1}{\sqrt{n}} \sum_{t=1}^{n} \mathbf{h}_t \quad\Longleftrightarrow\quad \mathbf{x}_n = \sqrt{\tfrac{n-1}{n}}\,\mathbf{x}_{n-1} + \tfrac{1}{\sqrt{n}}\,\mathbf{h}_n`$ </div>
  - Under the independence assumption above, this holds $`\mathrm{RMS}(\mathbf{x}_n) \approx c`$ at every depth.
  - It's a drop-in change: RMSNorm is scale-invariant, so the next sublayer sees the same normalized input either way.
- Even so, Beam 1.0's stream still grew ([above](#why-the-residual-stream-grows)), which Beam 2.0 then fixed.

### Qwen's Gated Residual: gates instead of mixing

- Qwen3.8-Flash-Next and Qwen4 widen the stream to $`n_r = 4`$ branches. The ablation first separates width from mixing:
  - **Width alone** (a simplified AltUp: each block reads a fixed weighted sum of the branches and writes to one branch, round-robin by depth) adds no matmuls and gave +1.58 points of average accuracy over the pre-norm baseline.
  - **Data-dependent read and write** added +1.98 more, for a loss gap of only 0.002. Loss alone would have understated the change, so they checked benchmarks throughout.
- The Gated Residual (GR) itself:
  1. Normalize each branch with its own RMSNorm gain.
  2. From all branches, predict an elementwise sigmoid gate per branch and channel through a low-rank bottleneck (rank $`d/8`$), and average the gated branches into the block input.
  3. Write the block output into every branch, scaled by one data-dependent scalar per branch, $`2\sigma(\cdot)`$.
- **No branch-mixing matrix.** Qwen drops $`B_l`$ entirely: decode is memory-bound, and the gates already decide how capacity is spent.
- **Stability.** At four times the optimal learning rate, the Qwen3.5 structure spikes frequently while the new recipe stays stable, and isolating the gate confirms it as a key contributor.

### Beam 2.0: unit-norm streams

- Beam 2.0 keeps four residual streams with each token's L2 norm pinned, an L2 adaptation of mHC inspired by nGPT (normalized transformers on the hypersphere).
  - Attention and MoE layers read learned combinations of the streams and write back as a rotation in FP32, so activation norms are bounded by construction. The streams stayed at unit norm across all 60 layers.
- Reflection reports a 20–25% compute-efficiency gain from the residual design, with under 0.1% extra parameters. Its separate 2.03× figure compares Beam 2.0 Base with Beam 1.0 Base on Reflection's held-out perplexity evaluations, not the residual design alone.

Source: [Reflection pretraining post](https://reflection.ai/blog/pretraining-beam2)

### Attention residuals: attend over depth

- Kimi's Attention Residuals (AttnRes) treat depth the way attention treats sequence position: each layer *attends* over the outputs of earlier layers.
  - Layer $`l`$ has a learned pseudo-query $`\mathbf{w}_l \in \mathbb{R}^d`$. Keys and values are the token embedding and the previous layers' outputs, with RMSNorm on the keys so large-magnitude layers can't dominate.
  - Full AttnRes keeps every layer's output ($`O(Ld)`$ memory per token). **Block AttnRes** sums the outputs within each block and attends over the block summaries ($`O(Nd)`$ for $`N`$ blocks). About $`N \approx 8`$ recovers most of the benefit.
- **Kimi K3** groups its 93 layers into 12-layer blocks. [Kimi K3 report, §2.2](https://arxiv.org/html/2607.24653)

### Identity hyper-connections

- **Tencent Hy4** uses identity Hyper-Connections (iHC) with four residual streams, each carried forward through an identity path. Learned gates combine the streams when a sublayer reads them and scale its contribution to each stream on writeback.

Sources: [Hy4 model card](https://huggingface.co/tencent/Hy4) · [Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/hy_v4_vl/modeling_hy_v4_vl.py)

## Looped (recurrent-depth) transformers

Run the same layers several times per token for more serial depth per stored parameter. A fixed-depth transformer caps the sequential steps per token, and chain-of-thought spends tokens to get around that ([inference-time scaling](../post_training/notes.md#inference-time-scaling)); looping adds the steps inside the forward pass.

### The lineage

- **Universal Transformers** (2018): one shared block applied repeatedly, with learned per-position adaptive halting.
- **Recurrent depth / Huginn** (Geiping et al.): a 3.5B model with 2 prelude blocks, a shared core of 4 blocks, and 2 coda blocks.
  - Every loop re-injects the prelude's output, so the core always sees the original input.
  - Loop counts are sampled at random during training, so the model works at any budget. It can exit once successive loops' next-token distributions stop changing (KL below a threshold).
  - HellaSwag levels off after ~8 loops; GSM8K and HumanEval keep improving.
- **Nanbeige4.2-3B**: its 22-block stack runs twice. They found 2 passes the most efficient; sharing the KV cache between passes halved it but hurt quality.

Sources: [Universal Transformers, arXiv 1807.03819](https://arxiv.org/abs/1807.03819) · [Huginn, arXiv 2502.05171](https://arxiv.org/abs/2502.05171) · [Ouro, arXiv 2510.25741](https://arxiv.org/abs/2510.25741)

### Inkling 2 Mini: loop the middle

- Inkling 2 Mini (Nov 2026, 3.4B active) has 24 layers in four 6-layer blocks. **The two middle blocks run three times**, the first and last once, so 24 stored layers give 48 layer applications per token.
  - Why the middle: the first and last layers translate between embeddings and internal representations, while the middle ones do the more abstract reasoning. Looping the middle 12 layers beat looping the last 12 on 27 of 28 evaluations.
  - Passes 2 and 3 also receive the previous pass's output (the "message"), merged in through attention residuals and a learned gate.
  - **The gate starts closed**, so at first each loop behaves exactly like the non-looped model, and the gain on the message grows during training.
- The looped model costs 7.5% more compute to train, but the non-looped scaling law predicts over 1.5× the training compute to match its held-out loss. Per token it activates 5.4B weights instead of 3.4B.
- With chain-of-thought, more passes help multi-hop reasoning and long-context tasks most.
- A research sibling (TML-d24-varloop-research) was trained on 1–5 passes. Its no-chain-of-thought time horizon rose from 16 to 37 seconds from one pass to three, and gains mostly flatten after that.

Source: [Inkling 2 Mini release](https://thinkingmachines.ai/news/inkling-2-mini/)

### Looping at the frontier

- **GLM-5.4** runs 28 reused GLM-5 layers for two iterations. The second pass reuses the first pass's sparse KV and attention indices and adds fresh local-window KV. Z.ai calls the flagship comparable to 2T–3T-parameter models, but its published controlled comparison used a 30B model with about 10% more training compute for the looped variant.
- **GPT-6 Astra** uses recurrent depth according to The Information. OpenAI's chief scientist only commented on computation-graph depth (reproduced by Raschka), and the public system card doesn't disclose weight reuse.
- **DeepSeek-V4.1 itself is not looped.** Its causal encoder–decoder is a single pass. The AsymLoop paper builds a looped variant on it: the encoder runs once to produce a fixed global KV, and a weight-tied decoder loops over that plus a local KV recomputed from its evolving state.

Sources: [Z.ai developer documentation](https://docs.z.ai/guides/llm/glm-5.4#the-loop-architecture) · [The Information](https://www.theinformation.com/articles/secret-technique-behind-openais-astra-model-sparks-security-concerns) · [Raschka](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and) · [OpenAI system card](https://deploymentsafety.openai.com/gpt-6-astra/gpt-6-astra.pdf) · [AsymLoop, arXiv 2610.28489](https://arxiv.org/abs/2610.28489)

### What looping does and doesn't buy

- **The benefits are memory and (potentially) flexible inference-time compute.**
  - Memory: the same applied depth from fewer stored parameters. FLOPs, latency and KV cache still match an untied network of that depth.
  - Flexible compute: a model trained on random loop counts can run more passes on harder inputs (Huginn, TML's varloop model).
- **No KV-cache saving.** Each pass sees different hidden states, so it needs its own keys and values, and the cache grows with applied depth just as in an untied network. GLM-5.4, AsymLoop and Nanbeige cut it by letting later passes reuse earlier passes' KV (in Nanbeige's case at a cost in quality). [Z.ai developer documentation](https://docs.z.ai/guides/llm/glm-5.4#the-loop-architecture) · [AsymLoop](https://arxiv.org/abs/2610.28489)
- **Looping adds reasoning, not knowledge.** In *Beyond Parameters: Exploring Virtual Logic Depth for Scaling Laws*, extra passes improved multi-step math, but memorization capacity stayed flat: it tracks parameter count, which looping doesn't change. [Virtual Logic Depth, §4](https://arxiv.org/html/2506.18233)
- Z.ai saw shorter outputs on most benchmarks in its 30B looping experiment, which it partly attributes to extra computation within each token. [Z.ai developer documentation](https://docs.z.ai/guides/llm/glm-5.4#scaling-correctness-controlled-iso-parameter-ablations)

## Multi-token prediction and drafters

### MTP as a training objective

- Gloeckle et al.: from a shared trunk, train extra heads to predict tokens $`t+2, t+3, \dots`$ as well as $`t+1`$. The extra targets give a denser training signal.
- **DeepSeek-V3's sequential MTP** chains $`D`$ modules instead of using parallel heads, so each prediction still conditions on the one before:
  1. Module $`k`$ takes the previous depth's hidden state at position $`i`$ ($`k = 1`$ uses the main model's) and the embedding of token $`t_{i+k}`$, RMS-normalizes both, concatenates them and projects back to width $`d`$.
  2. One transformer block processes the result, and the output head (shared with the main model, as is the embedding) predicts token $`t_{i+k+1}`$.
  3. Each depth has its own cross-entropy loss, $`\mathcal{L}^k_{\mathrm{MTP}} = -\frac{1}{T}\sum_{i=2+k}^{T+1} \log P^k_i[t_i]`$, where $`T`$ is the sequence length and $`P^k_i[t_i]`$ is module $`k`$'s probability for the true token at position $`i`$.
  4. Average over depths and weight by $`\lambda`$ to get the auxiliary loss: <div align="center">
     $`\displaystyle \mathcal{L}_{\mathrm{MTP}} = \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}^k_{\mathrm{MTP}}`$ </div>
  - V3 used $`D = 1`$, with $`\lambda = 0.3`$ for the first 10T tokens and 0.1 after.
- At inference the modules can be dropped, or they can draft: V3's second-token acceptance rate was 85–90%, for 1.8× tokens per second ([speculative decoding](../performance/inference.md#speculative-decoding)).
- Followers adjusted the training/inference mismatch:
  - **GLM-5**: V3 trains one MTP layer but drafts two tokens, a mismatch that lowers second-token acceptance. GLM-5 shares the parameters of 3 MTP layers in training, keeping one layer's memory while training for 3-step drafting.
  - **MiniMax-M2**: one module during pretraining, expanded to three during the decay phase by *copying weights from the main model*, which converges much faster than random init.

Source: [Gloeckle et al., arXiv 2404.19737](https://arxiv.org/abs/2404.19737)

### Drafters trained separately

- **Kimi K3** was pretrained with one MTP layer, later fine-tuned into an EAGLE-3-style drafter with the target frozen. The released checkpoint has no MTP weights.
- **DeepSeek-V4.1-Flash drops MTP from pretraining** and uses DSpark.
  - DSpark is three transformer blocks with a 128-token sliding window. One forward pass gives base logits for five draft positions in parallel, and a small Markov head models the dependencies between them.
  - A confidence head predicts per-position acceptance probabilities, which a scheduler combines with measured serving throughput to choose how many draft tokens to verify.
  - Trained after pretraining and again in post-training, always with no gradient into the backbone.
- **MiniMax M4** keeps one MTP module in pretraining to speed up the main model's convergence, then replaces it with a five-layer dense DSpark drafter trained from the 1M-token stage on, also with no gradient into the main model.
- **Beam** has no MTP. It ships DFlash 2, a block-diffusion drafter that proposes a block of tokens in one forward pass from Beam's hidden states. It speeds up decoding by 1.9× to 3.0×.
- **Beam 2.0** trains its four-stream GLAD-MTP drafter alongside the base model, for 30–50% faster RL rollout generation.

Sources: [Kimi K3 report, Draft Model Fine-Tuning](https://arxiv.org/html/2607.24653) · [Kimi K3 config](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) · [Kimi K3 weight index](https://huggingface.co/moonshotai/Kimi-K3/resolve/main/model.safetensors.index.json) · [DSpark, arXiv 2607.05147](https://arxiv.org/abs/2607.05147) · [Beam 2.0 pretraining post](https://reflection.ai/blog/pretraining-beam2)

## Who deviates

| Model | Residual stream | Mixing or scaling | Looping | MTP / drafter |
|---|---|---|---|---|
| **Llama 2 baseline** | 1 | none | no | none |
| **DeepSeek-V3** | 1 | none | no | sequential MTP, $`D = 1`$ |
| **DeepSeek-V4** | 4 | mHC | no | MTP |
| **DeepSeek-V4.1-Flash** | 4 | Single-Pass mHC | no | DSpark |
| **GLM-5** | 1 | none | no | 3 shared MTP layers |
| **GLM-5.3-Flash** | 4 | mHC | no | MTP |
| **GLM-5.4** | — | — | 28 layers × 2 | — |
| **Qwen3.5** | 1 | none | no | MTP |
| **Qwen3.8-Flash-Next / Qwen4** | 4 branches | Gated Residual, FP8 residual | no | MTP |
| **Kimi K3** | 1 | Block AttnRes (12-layer blocks) | no | MTP → EAGLE-3-style drafter (not in release) |
| **MiniMax-M2** | 1 | none | no | 1 MTP module, copied to 3 |
| **MiniMax M4** | 1 | none | no | MTP in pretraining, then DSpark |
| **Beam** | 1 | DSRes, SandwichNorm, FP32 residual | no | DFlash 2 drafter |
| **Beam 2.0** | 4 | unit-norm streams | no | GLAD-MTP |
| **Inkling 2 Mini** | 1 | attention residuals | middle 12 layers × 3 | MTP |
| **Tencent Hy4** | 4 | identity hyper-connections | no | — |
| **Ouro** | 1 | none | 48 blocks × 4, exit gate | — |

"—" means not stated.

## Open questions

- Three incompatible answers to "how should widened streams mix": doubly stochastic mixing (DeepSeek), no mixing with gated reads (Qwen), norm-pinned rotations (Beam 2.0). Nobody has compared them head to head.
- How much of the gain from looping in Z.ai's controlled 30B experiment carries over to independently evaluated frontier-scale models?
