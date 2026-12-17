# Mixture of Experts

MOEs replace the dense feed-forward layer (FFN) with many smaller FFNs ("experts"), of which each token uses only a few: more parameters for the same FLOPs per token. 

Primary sources: the Stanford CS336 lecture on [attention alternatives and mixture of experts](https://www.youtube.com/watch?v=cKSwj_qZ8Jg) (MoE from 34:25), [Switch Transformer](https://arxiv.org/abs/2101.03961), [DeepSeekMoE](https://arxiv.org/abs/2401.06066), and the [DeepSeek-V2](https://arxiv.org/abs/2405.04434) and [DeepSeek-V3](https://arxiv.org/abs/2412.19437) reports. Expert parallelism and its AllToAll cost: [Parallelism §Expert parallelism](../performance/parallelism.md#expert-parallelism-ep). The FFN itself: [The Decoder Block](block.md#feed-forward-layer). Toy implementation: [moe.py](attention_transformers/moe.py).

## The default (late 2026)

- **Many fine-grained routed experts**: 128–900 per layer, 6–16 active ([Granularity](#granularity-and-shared-experts)).
- **One always-on shared expert**, though not unanimous ([Shared experts](#shared-experts)).
- **Sigmoid router with renormalized top-k gates** ([Router function](#the-router-function)).
- **Balance with a bias, plus at most a tiny loss**, measured over the whole batch ([Load balancing](#load-balancing)).
- **Dropless routing, the first 1–3 layers dense, the router in FP32** ([Systems](#routing-under-systems-constraints), [Router stability](#router-stability)).
- Emerging: [latent experts](#latent-experts-latentmoe) and [n-gram lookup tables](#conditional-memory-engram-and-n-gram-tables).

## The basic MoE layer

### The layer

- Notation (DeepSeek's):
  - $`\mathbf{u}_t \in \mathbb{R}^d`$: the FFN input for token $`t`$; $`d`$ is the model width.
  - $`N_r`$ routed and $`N_s`$ shared experts, each a small SwiGLU FFN; $`K_r`$ routed experts are active per token.
  - $`\mathbf{e}_i \in \mathbb{R}^d`$: the router's vector ("centroid") for expert $`i`$. The router is just the matrix $`[\mathbf{e}_1, \dots, \mathbf{e}_{N_r}]`$, i.e. **one matmul**.
  - $`s_{i,t}`$: token $`t`$'s affinity for expert $`i`$; $`g_{i,t}`$: the gate weight applied to that expert's output.
- The layer (DeepSeekMoE form; $`N_s = 0`$ for a plain MoE): <div align="center">
  $`\displaystyle \mathbf{h}'_t = \mathbf{u}_t + \sum_{i=1}^{N_s} \mathrm{FFN}^{(s)}_i(\mathbf{u}_t) + \sum_{i=1}^{N_r} g_{i,t}\, \mathrm{FFN}^{(r)}_i(\mathbf{u}_t), \qquad g_{i,t} = \begin{cases} s_{i,t} & s_{i,t} \in \mathrm{TopK}(\{s_{j,t}\}_{j=1}^{N_r}, K_r) \\ 0 & \text{otherwise} \end{cases}, \qquad s_{i,t} = \mathrm{Softmax}_i(\mathbf{u}_t^\top \mathbf{e}_i)`$ </div>
  - Only the $`K_r`$ experts with nonzero $`g_{i,t}`$ are computed, so FLOPs scale with $`K_r`$ while parameters scale with $`N_r`$.
  - The leading $`\mathbf{u}_t`$ is the residual connection.
- **Routing is per token ("token choice").** "Expert choice" (each expert picks its top tokens) balances load by construction but can skip some tokens and over-serve others; [OLMoE](https://arxiv.org/abs/2409.02060) found token choice better ([CS336 at 48:26](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=2906s)).
- Lineage: Switch Transformer routed to the top-1 expert, GShard to the top-2.
  - Mistral 7B to Mixtral 8x7B: [Mixture of Experts](https://huggingface.co/blog/moe#what-is-a-mixture-of-experts-moe) layer, 8 experts, top-2 (46.7B total / 12.9B active) (moved from [NLP Pre-Training](../../fundamentals/dl/17_nlp/pre_training.md)). Each expert is a full-size FFN (14336 wide at $`d = 4096`$).
- The toy [moe.py](attention_transformers/moe.py) uses Shazeer et al.'s noisy top-k router (Gaussian noise on the logits), which later models dropped ([below](#what-got-dropped)).

### Why MoE, and why it took a while

- **More parameters at the same FLOPs per token.** Switch found that more experts gave lower loss at fixed active parameters. In Ai2's controlled comparison, OLMoE matched a dense model with the same active parameters in about half the wall-clock time and a third of the tokens, despite lower per-GPU throughput. [OLMoE, Figure 4](https://arxiv.org/html/2409.02060#S4.F4)
- Adoption was slow because of infrastructure (sparse, data-dependent compute), memory and training instability ([CS336 at 34:25](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=2065s)).
- **Experts don't specialize semantically.** A one-matmul router sends punctuation to one expert and non-Latin scripts to another; there is no "legal expert" ([CS336 at 70:40](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=4240s)).

## Granularity and shared experts

### Fine-grained experts

- DeepSeekMoE's first idea: split each expert into $`m`$ narrower ones (each $`1/m`$ of the FFN width) and route to $`m`$ times as many. FLOPs and parameters are unchanged, but there are far more expert combinations per token, so each expert can specialize more narrowly.
- Since then, expert counts went up and widths down, from Mixtral's 8 full-width experts to Kimi K3's 896 ([Who deviates](#who-deviates)).
- The [Kimi K2 report](https://arxiv.org/abs/2507.20534) turns the trend into a **sparsity scaling law**, with sparsity = total experts / active experts.
  - At fixed active parameters, raising sparsity kept lowering training and validation loss. Sparsity 48 reached sparsity 8's loss with 1.69× fewer FLOPs.
  - K2 stopped at 48 (8 of 384) because of infrastructure cost; K3 went to 56 (16 of 896).
- It isn't monotone:
  - gpt-oss-120b uses 128 experts, 4 active, each as wide as the model (2880).
  - DeepSeek-V4-Pro went from 8 active to 6 with wider experts (3072); MiniMax M3 halved M2's 256 experts to 128 when it doubled $`d`$.

### Shared experts

- DeepSeekMoE's second idea: $`N_s`$ experts that every token uses, meant to hold common knowledge so the routed experts don't each relearn it.
- **The evidence is mixed.** DeepSeek's ablations favor shared experts; OLMoE found 1 shared + 1 routed slightly *worse* than 2 routed at equal active and total parameters, because sharing removes routing flexibility ([CS336 at 54:19](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=3259s)).
- The labs disagree too. Qwen2.5-MoE had shared experts, Qwen3 dropped them, and Qwen3-Next brought one back.
  - Kimi K3 keeps 2 full-width shared experts next to its *latent* routed experts (below). There the shared expert is the only full-width path.
- One shared expert is the modal choice at the frontier, but nobody has shown it is necessary.

### Latent experts (LatentMoE)

- A routed expert costs in two places (NVIDIA's argument in Nemotron 3), with $`m`$ the expert width:
  - At small batch (latency serving), reading each $`d \times m`$ expert matrix dominates.
  - At large batch (throughput serving), the token AllToAll dominates, and its volume scales with $`K_r \times d`$, independent of $`m`$.
  - Quality tracks the "nonlinear budget", roughly $`K_r \times m`$.
- So **project the token from $`d`$ down to a latent width $`\ell`$ before routing**, run the routed experts in $`\mathbb{R}^\ell`$, and project their weighted sum back up. Expert reads and AllToAll traffic shrink by $`d/\ell`$ (typically about 4×), which NVIDIA reinvests in more experts and a larger $`K_r`$. Nemotron 3 Super uses a 1024 latent.
- Kimi K3's Stable LatentMoE (3584 latent at $`d = 7168`$) hit two failure modes at 896 experts:
  - The routed path (down-projection → gated expert → up-projection) is nearly four matmuls in a row and produced exploding activations. Fix: an RMSNorm on the aggregated routed output before the up-projection, plus the bounded SiTU-GLU ([The Decoder Block](block.md#feed-forward-layer)).
  - Balancing ~$`10^3`$ experts breaks the usual bias update. Fix: [quantile balancing](#setting-the-bias-directly-quantile-balancing-and-controllers).

Source: [Nemotron 3 (arXiv 2512.20856)](https://arxiv.org/abs/2512.20856) · [Nemotron 3 Super report, Table 1](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf#page=3) · [Nemotron 3 Super config](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/main/config.json)

### Which layers get experts

- **The first layer(s) usually stay dense.** DeepSeekMoE kept layer 1 dense because load balance converges especially slowly there.
  - DeepSeek-V3 and GLM-5 keep 3 dense layers; Kimi K2 cut it to 1.
- DeepSeek-V4 makes every layer MoE but routes the first 3 by a hash of the token ID ([Hash routing](#hash-routing)), which sidesteps the slow-balancing problem.

## The router function

### Softmax → sigmoid → sqrt(softplus)

- Old: a softmax over all experts (Switch, DeepSeek-V2, Qwen3), so the scores compete and sum to 1. DeepSeek-V2 used the top-$`K_r`$ probabilities as gates directly, without renormalizing.
- DeepSeek-V3 scores each expert independently, $`s_{i,t} = \mathrm{Sigmoid}(\mathbf{u}_t^\top \mathbf{e}_i)`$, then normalizes among the chosen ones: <div align="center">
  $`\displaystyle g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}, \qquad g'_{i,t} = s_{i,t} \text{ if expert } i \text{ is in the top-}K_r \text{, else } 0`$ </div>
  - DeepSeek doesn't say why. My reading: with independent scores, the balancing bias below can shift one expert's chance of being picked without rescaling every other expert's score.
  - Most labs copied it (see the table).
- DeepSeek-V4 switched to $`s_{i,t} = \sqrt{\mathrm{Softplus}(\mathbf{u}_t^\top \mathbf{e}_i)}`$, also without a stated reason. Unlike the sigmoid it doesn't saturate at 1; it grows like $`\sqrt{x}`$ for large logits.

### Hash routing

- [Hash Layers](https://arxiv.org/abs/2106.04426): assign each token to an expert by a fixed hash of its token ID. No learned router, perfectly predictable, and per the lecture a common baseline that works surprisingly well. DeepSeek-V4 uses it ([above](#which-layers-get-experts)).

### Zero-computation experts

- Meituan's LongCat-Flash adds 256 identity ("zero-computation") experts to its 512 FFN experts, with top-12 routing. A token routed to an identity expert gets no FFN compute for that slot, so **compute per token becomes dynamic**: 18.6B–31.3B active parameters out of 560B.
- A PID (proportional–integral–derivative) controller on the expert biases holds the average at about 27B active.

### What got dropped

- Routers trained with RL (a policy gradient on the routing decision) work but add variance and overhead, and simpler methods beat them.
- Noisy top-k and Switch's router jitter were removed too, which improved both stability and quality ([CS336 at 58:51](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=3531s)).
- **Plain top-$`K_r`$, with gradients flowing only through the chosen gates, plus balancing, is enough.**

## Load balancing

### Why balance at all

- Without it, **the rich get richer**: the experts chosen early get the gradient signal, get stronger, get chosen more, and the rest starve ("expert collapse"). OLMoE without a balancing loss sends nearly all tokens to a couple of experts ([CS336 at 63:13](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=3793s)).
- Two costs: quality (dead experts are wasted parameters) and systems (under expert parallelism, the device holding a popular expert sets the pace of every AllToAll).

### The auxiliary loss (Switch)

1. Over a batch of $`T`$ tokens and $`N`$ experts, define
   - $`f_i`$: the fraction of tokens dispatched to expert $`i`$ (hard counts from the top-k),
   - $`P_i`$: the average router probability assigned to expert $`i`$ (soft).
2. Add to the loss <div align="center">
   $`\displaystyle \mathcal{L}_{\mathrm{bal}} = \alpha N \sum_{i=1}^{N} f_i P_i`$ </div>
   which equals $`\alpha`$ under uniform routing ($`f_i = P_i = 1/N`$). Switch used $`\alpha = 10^{-2}`$.
3. $`f_i`$ comes out of a top-k, so it has no gradient; only $`P_i`$ does: $`\partial \mathcal{L}_{\mathrm{bal}} / \partial P_i = \alpha N f_i`$.
4. So **each expert's probability mass is pushed down in proportion to how many tokens it already gets** ([CS336 at 64:51](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=3891s)).

### DeepSeek-V2: experts, devices and communication

- V2 rescales $`f_i`$ by the routing multiplicity so it equals 1 under uniform routing: <div align="center">
  $`\displaystyle \mathcal{L}_{\mathrm{ExpBal}} = \alpha_1 \sum_{i=1}^{N_r} f_i P_i, \qquad f_i = \frac{N_r}{K_r T} \sum_{t=1}^{T} \mathbb{1}(\text{token } t \text{ selects expert } i), \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} s_{i,t}`$ </div>
- Two more losses of the same shape: a device-level loss (balance compute across devices) and a communication loss (balance how many tokens each device *receives*).
- The per-expert coefficient is small ($`\alpha_1 = 0.003`$, vs $`\alpha_2 = 0.05`$ per device). **The systems need device balance; forcing every single expert to be uniform hurts the model**, so the per-expert pressure stays weak (the lecture's reading, [CS336 at 71:10](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=4270s)).

### DeepSeek-V3: the auxiliary-loss-free bias

1. Give each expert a bias $`b_i`$ that is used **only to choose** the top-$`K_r`$: <div align="center">
   $`\displaystyle g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} + b_i \in \mathrm{TopK}(\{s_{j,t} + b_j\}_{j=1}^{N_r}, K_r) \\ 0 & \text{otherwise} \end{cases}`$ </div>
2. The gate value still comes from the unbiased $`s_{i,t}`$, so the bias never enters the layer's output or its gradient.
3. After each step, decrease $`b_i`$ by $`\gamma`$ if expert $`i`$ was overloaded over the batch, increase it by $`\gamma`$ if underloaded. The "bias update speed" $`\gamma`$ is 0.001 for V3's first 14.3T tokens, 0 for the last 500B.
4. **Balance is enforced by a controller outside the loss**, so nothing fights the language-modeling gradient; a large balancing loss would hurt quality ([Wang et al.](https://arxiv.org/abs/2408.15664)).
- V3 keeps a complementary sequence-wise loss of the V2 form with $`\alpha = 10^{-4}`$, only to avoid extreme imbalance within a single sequence. DeepSeek-V4 keeps both.

### Batch scope is what matters

- V3's ablation (1B MoE models) separates dropping the loss from balancing over the batch instead of each sequence. A *batch-wise* auxiliary loss matched the auxiliary-loss-free model, and both beat a sequence-wise loss (validation loss 2.253 vs 2.258).
- **So the gain comes from the batch scope rather than from removing the loss.** A sequence-wise constraint forces every sequence (say, one pure code file) to spread across all experts; a batch-wise one lets experts specialize by domain, and the auxiliary-loss-free model does show more domain specialization.
- Qwen3 got there via the loss: its global-batch load-balancing loss ([Qiu et al.](https://arxiv.org/abs/2501.11873)) computes $`f_i`$ over the global batch (all data-parallel ranks and micro-batches) to encourage expert specialization, with coefficient 0.001.

### Setting the bias directly: quantile balancing and controllers

- A fixed step $`\gamma`$ trades slow adaptation against oscillation, which gets harder with more experts.
- Kimi K3's **quantile balancing** solves for the bias instead of nudging it:
  - With $`m`$ tokens, $`n`$ experts and top-$`k`$, each expert's target load is $`q = mk/n`$ tokens.
  - Set each expert's bias so that exactly $`q`$ of the last batch's tokens would have selected it, i.e. a quantile of that expert's score margins.
  - The global-batch quantile comes from per-rank histograms of the margins, summed in one all-reduce.
- Beam 1.0 cosine-decays its bias step to zero after warmup; the busiest expert per layer ended pretraining at 1.04× the uniform load on average.
- Beam 2.0 switched to exact quantile balancing, cutting early peak expert load by about 5× on its scaling ladder.
- DeepSeek-V4.1-Flash (multimodal): separate biases for text and image tokens, because balancing their combined load can hide imbalance within one modality.

Source: [Beam technical report, Figure 1](https://arxiv.org/html/2611.26358) · [Beam 2.0 pretraining post](https://reflection.ai/blog/pretraining-beam2)

## Routing under systems constraints

- **Device-limited routing** (DeepSeek-V2): first pick the $`M`$ devices holding the highest-affinity experts, then take the top-$`K_r`$ among their experts. This bounds how many devices each token is sent to; $`M = 3`$ performed about as well as unrestricted top-$`K_r`$.
- **Node-limited routing** (DeepSeek-V3): at most $`M = 4`$ nodes per token, chosen by the sum of the highest $`K_r/M`$ affinities on each node. Most traffic stays on intra-node NVLink instead of InfiniBand, and V3 overlapped almost all communication with compute.
- **Token dropping → dropless.**
  - Old (Switch): each expert gets a fixed capacity (a capacity factor × the average tokens per expert); overflow tokens skip the expert and pass through on the residual.
  - DeepSeek-V3 drops no tokens in training or inference; at deployment it balances load by duplicating high-load experts ("redundant experts").
  - Dropping is worse than it sounds at inference: a token's output depends on the *other requests* in the batch ([CS336 at 71:44](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=4304s)).
  - Dropless training needs variable-size batches per expert, e.g. [MegaBlocks](https://arxiv.org/abs/2211.15841)'s block-sparse matmuls.
- Latent experts ([above](#latent-experts-latentmoe)) also cut communication, and LongCat's shortcut-connected MoE widens the window for overlapping the AllToAll with compute.

## Router stability

- The router's softmax (or sigmoid) is one more exponential that can overflow in low precision, so Switch computes the router in FP32 even when the rest of the model runs in bfloat16 ("selective precision").
- **Router z-loss** ([ST-MoE](https://arxiv.org/abs/2202.08906)) penalizes the squared log-partition of the router logits, keeping them small: <div align="center">
  $`\displaystyle \mathcal{L}_z = \frac{1}{B} \sum_{j=1}^{B} \Big(\log \sum_{i=1}^{N} e^{x^{(j)}_i}\Big)^2`$ </div>
  with $`x^{(j)}`$ the router logits of token $`j`$ in a batch of $`B`$, and coefficient 0.001. OLMoE's loss spikes without it ([CS336 at 76:38](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=4598s)). Same idea as the output z-loss in [The Decoder Block](block.md#stability-toolkit).
- **Anticipatory routing** (DeepSeek-V4). Loss spikes traced to MoE-layer outliers, which routing seemed to amplify: outliers change routing, which feeds more outliers. To break the loop:
  - At step $`t`$, compute features with the current parameters $`\theta_t`$ but routing indices with older parameters $`\theta_{t-\Delta t}`$.
  - It costs about 20% wall-clock, so it switches on only after an automatically detected spike (with a short rollback), then off again.
  - It's paired with SwiGLU clamping, and DeepSeek says it doesn't fully understand why either works.
- **Routing replay in RL.** Inference and training can route the same tokens to different experts, changing which parameters a sample updates and worsening the off-policy problem. DeepSeek-V3.2's "Keep Routing" records the routing during sampling and enforces it in training. See [RL notes](../rl/notes.md#beyond-on-policy-where-the-importance-ratio-lives).

## Upcycling and pruning

- **Sparse upcycling** initializes an MoE from a dense checkpoint by copying each dense MLP into that layer's experts and adding a new router (e.g. Qwen1.5-MoE-A2.7B from Qwen-1.8B). In Ai2's experiment, an MoE trained from scratch caught up with the upcycled OLMo-1B after ~500B tokens. [Sparse Upcycling](https://arxiv.org/abs/2212.05055) · [Qwen](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B) · [OLMoE, §4.1.5](https://arxiv.org/html/2409.02060#S4.SS1.SSS5)
- **Pruning** goes the other way: Thinking Machines' Inkling 2 Mini cut each layer from 384 experts to 128 during mid-training, then "healed" the rest on 1T tokens distilled from a larger Inkling.

## Conditional memory: Engram and n-gram tables

- Experts are *conditional computation*; a lookup table is *conditional memory*. Models spend early layers reconstructing static patterns (named entities, fixed phrases) that a table could simply return.
- **Engram** ([DeepSeek](https://arxiv.org/abs/2601.07372)): hashed n-gram embeddings (several hash heads per n-gram order), read at $`O(1)`$ cost per token, with a context-aware gate on the lookup.
  - At a fixed parameter budget, the split between experts and Engram follows a U-shaped curve: some memory beats all-experts, and all-memory is worse again.
  - It frees early layers: Engram-27B's layer-5 representations look most like an MoE baseline's layer 12.
  - Its addresses depend only on token IDs, so tables can be prefetched from host memory; DeepSeek reports negligible overhead for a 100B-parameter offloaded table.
  - DeepSeek-V4.1-Flash ships 196B of Engram parameters next to a 552B backbone.
- **Qwen's n-gram tables** (Qwen3.8-Flash-Next, Qwen4): one 2/3-gram embedding layer at layer 2, prefetched from host memory (51B parameters of tables in Flash-Next).
  - One layer was enough, and placement mattered little.
  - At a fixed total budget, trading experts for tables lowered the loss (best at 25% tables) but didn't improve benchmarks; adding tables on top of a fixed MoE did. **Tables and experts are not interchangeable capacity.**
- Gemma 3n and Gemma 4 E2B/E4B use per-layer token embedding lookups, whose tables can sit outside accelerator memory. [Gemma 3n docs](https://gemma.ai/models/gemma-3n/) · [Gemma 4 docs](https://gemma.ai/models/gemma-4/)

## Who deviates

Counts and widths from each model's `config.json`; "—" means not disclosed or not checked.

| Model | Routed / active / shared | Expert width (model $`d`$) | Router | Balancing | Dense first layers |
|---|---|---|---|---|---|
| Mixtral 8x7B | 8 / 2 / 0 | 14336 (4096) | softmax over top-2 | auxiliary loss | 0 |
| DeepSeek-V2 | 160 / 6 / 2 | 1536 (5120) | softmax | 3 losses; device-limited | 1 |
| DeepSeek-V3 | 256 / 8 / 1 | 2048 (7168) | sigmoid, renormalized | bias + sequence loss; node-limited | 3 |
| Qwen3-235B-A22B | 128 / 8 / 0 | 1536 (4096) | softmax, renormalized | global-batch loss | 0 |
| gpt-oss-120b | 128 / 4 / 0 | 2880 (2880) | softmax over top-4 | — | 0 |
| Kimi K2 | 384 / 8 / 1 | 2048 (7168) | sigmoid, renormalized | bias; no expert grouping | 1 |
| GLM-4.5 | 160 / 8 / 1 | 1536 (5120) | sigmoid, renormalized | bias | 3 |
| Qwen3-Next-80B-A3B | 512 / 10 / 1 | 512 (2048) | softmax, renormalized | global-batch loss | 0 |
| MiniMax-M2 | 256 / 8 / 0 | 1536 (3072) | sigmoid | bias + auxiliary loss | 0 |
| LongCat-Flash | 512 + 256 identity / 12 / 0 | 2048 (6144) | — | PID-controlled bias | — |
| DeepSeek-V4-Pro | 384 / 6 / 1 | 3072 (7168) | sqrt(softplus); hash in first 3 layers | bias + sequence loss; no node limit | 0 |
| Kimi K3 | 896 / 16 / 2 | 3072 in a 3584 latent (7168) | sigmoid, renormalized | quantile balancing | 1 |
| MiniMax M3 | 128 / 4 / 1 | 3072 (6144) | sigmoid | — | 3 |
| DeepSeek-V4.1-Flash | 384 / 6 / 1 | 2304 (5120) | sqrt(softplus) | per-modality biases | 0 |
| Qwen4-35B-A3B | 256 / 8 / 1 | 512 (2048) | softmax, renormalized | global-batch loss | 0 |
| Inkling | 256 / 6 / 2 | — | sigmoid, shared + routed normalized jointly | bias | — |
| Beam | 256 / 8 / 0 | 2560 (5120) | sigmoid | bias + sequence loss + z-loss | 3 |
| Nemotron 3 Super | 512 / 22 / 1 | 2688 in a 1024 latent (4096) | — | — | — |
