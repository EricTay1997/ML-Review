# The Decoder Block: Norms, FFN, Shape and Stability

This document covers everything in a transformer block outside of the attention layer.

Primary sources: the Stanford CS336 lecture on [architectures and hyperparameters](https://www.youtube.com/watch?v=lVynu4bo1rY) (cited as "CS336 at mm:ss"), Raschka's [Understanding and Implementing Qwen3 From Scratch](https://magazine.sebastianraschka.com/p/qwen3-from-scratch) and [From GPT-2 to gpt-oss](https://magazine.sebastianraschka.com/p/from-gpt-2-to-gpt-oss-analyzing-the). See also [Attention & Transformers](attention_transformers/notes.md) for the basics.

## The default (late 2026)

- **Pre-norm RMSNorm**, often sandwiched with an output norm; the residual stream is never normalized ([Norms](#norms)).
- **Zero-centered, weight-decayed norm gains** ([zero-centered norms](#layernorm--rmsnorm--zero-centered-and-weight-decayed-norms)).
- **No biases** ([Biases](#biases)).
- **SwiGLU** at $`\approx \tfrac{8}{3}d`$, increasingly with a **bounded** output ([Feed-forward layer](#feed-forward-layer)).
- **QK-norm** and **z-loss** on the two softmaxes; under Multi-head Latent Attention (MLA), logit control through the optimizer instead ([Stability toolkit](#stability-toolkit)).
- **Head dim 128 (or 256), independent of width**; 150–260k vocabularies; tied embeddings only in small models ([Shape hyperparameters](#shape-hyperparameters)).

**The block has barely changed since Llama 2.** Most 2025–26 changes add stability at scale and in low precision.

## From GPT-2 to Llama 2 to Qwen3

Raschka's side-by-side (numbers from the configs):

| | GPT-2 small (2019) | Qwen3-0.6B (2025) |
|---|---|---|
| Width $`d`$ × layers | 768 × 12 | 1024 × 28 |
| Heads (query / KV) × head dim | 12 / 12 × 64 | 16 / 8 × 128 |
| Norm | LayerNorm, pre-norm | RMSNorm, pre-norm, plus QK-norm |
| FFN | GELU, hidden $`4d`$ | SwiGLU, hidden $`3d`$ |
| Positions | learned absolute | RoPE, base 1M |
| Biases, dropout | yes, yes | none, none |
| Vocab, tied embeddings | 50,257, tied | 151,936, tied |

- The Llama diffs (moved here from [NLP Pre-Training §Model Trends](../../fundamentals/dl/17_nlp/pre_training.md)):
- GPT-2 to Llama 2
  - Rounded figures, smaller vocab size, 5x parameters, 4x context length (4k), 3x embed dim (4k), 32 heads, 32 layers, 11k hidden dim.
  - LayerNorm to RMSNorm ($`y_i = \frac{x_i}{\sqrt{\frac{1}{n}\sum_i x_i^2 + \epsilon}}\gamma_i`$) — see [Norms](#layernorm--rmsnorm--zero-centered-and-weight-decayed-norms)
  - GELU to SwiGLU — see [Feed-forward layer](#feed-forward-layer)
  - [RoPE](attention_transformers/notes.md) — scaling and variants in [Positional Encoding](positional.md)
  - Remove dropout and QKV bias
    - Dropout went because pretraining is roughly a single pass over the data, so there is nothing to overfit ([CS336 at 60:14](https://www.youtube.com/watch?v=lVynu4bo1rY&t=3614s)).
    - Weight decay stayed as an *optimization* intervention: it doesn't change the train/validation gap; high-weight-decay runs start slower and end lower, but only with learning-rate decay ([CS336 at 61:49](https://www.youtube.com/watch?v=lVynu4bo1rY&t=3709s); tuning in [Scaling](../optimization/scaling.md)).
  - Uses Google's SentencePiece tokenizer (but Llama 3 goes back to OpenAI's tokenizer)
- Llama 2 to Llama 3
  - Larger vocab size (128k), 2x context length (8k), larger FFN hidden dim (11008 → 14336; embedding dim stays 4096), q to k ratio of 4 ([GQA](attention.md#fewer-kv-heads-mha--mqa--gqa))
  - Modified RoPE: new base wavelength of 500k (prev 10k) — see [RoPE base scaling](positional.md#rope-base-scaling)
- Llama 3 to Llama 3.1
  - Much larger context length of 131k, via modified RoPE — see [Context extension](positional.md#context-extension-pi-ntk-yarn)
- Llama 3.1 to Llama 3.2
  - 8B to 1B parameters
  - Half embed dim (2k), half layers (16), almost half hidden dim (8k), weight_tying, rope freq rescaling factor of 32.
- Qwen3 then removes Qwen2's QKV bias and adds QK-norm for stable training ([Qwen3 report](https://arxiv.org/abs/2505.09388)). The block is otherwise Llama's.

## Norms

### Where the norm goes: post-LN → pre-LN → sandwich and output norms

- **Post-LN** (the original transformer): $`x_{l+1} = \mathrm{LN}(x_l + F(x_l))`$, where $`F`$ is the attention or FFN sublayer. The norm sits *in* the residual path.
- **Pre-LN**: $`x_{l+1} = x_l + F(\mathrm{LN}(x_l))`$. Every modern LLM does this; CS336 could only find OPT-350M as a holdout ([CS336 at 08:56](https://www.youtube.com/watch?v=lVynu4bo1rY&t=536s)).
  - It stuck because it keeps the residual stream clean ([CS336 at 11:07](https://www.youtube.com/watch?v=lVynu4bo1rY&t=667s)): gradients pass straight down the identity path. With post-norm, every block's LayerNorm rescales the gradient on its way down, so gradient size drifts with depth.
  - Pre-norm also gives fewer and smaller gradient spikes.
- **Output norms**: a norm *after* the sublayer is fine as long as it stays outside the residual stream ([CS336 at 12:48](https://www.youtube.com/watch?v=lVynu4bo1rY&t=768s)).
  - **Gemma 2** normalizes both the input and the output of each sublayer, the *sandwich* norm $`x_{l+1} = x_l + \mathrm{Norm}(F(\mathrm{Norm}(x_l)))`$.
  - **OLMo 2** moves RMSNorm onto the sublayer *outputs*, $`h = x + \mathrm{RMSNorm}(\mathrm{Attn}(x))`$, still outside the residual stream, and pairs it with QK-Norm.
    - Their ablation: neither change helps alone, but together they reduce the growth and spikiness of the gradient norm.
  - **Beam** (Reflection, 2026) puts a sandwich norm on every sublayer and initializes the *output* gains to $`1/\sqrt{L}`$ for $`L`$ layers (stream changes in [Residual stream and depth](residual_and_depth.md#other-wide-residual-designs)).
- **Back to post-norm**: **MiniMax-01** uses DeepNorm, a post-norm that up-weights the residual before normalizing, $`x_{l+1} = \mathrm{LN}(\alpha x_l + F(x_l))`$ with $`\alpha > 1`$.
  - Their argument: gradients bypass the sublayers through the identity path, so pre-norm reduces the model's effective depth, which mattered for their linear-attention hybrid.
- Rule of thumb: **if training is unstable, add a norm somewhere** ([CS336 at 13:13](https://www.youtube.com/watch?v=lVynu4bo1rY&t=793s)). QK-norm ([below](#stability-toolkit)) is the same move inside attention.

Source: [Gemma 2 (arXiv 2408.00118)](https://arxiv.org/abs/2408.00118) · [OLMo 2 (arXiv 2501.00656)](https://arxiv.org/abs/2501.00656) · [Beam (arXiv 2611.26358)](https://arxiv.org/abs/2611.26358) · [MiniMax-01 (arXiv 2501.08313)](https://arxiv.org/abs/2501.08313) · [DeepNet (arXiv 2203.00555)](https://arxiv.org/abs/2203.00555)

### LayerNorm → RMSNorm → zero-centered and weight-decayed norms

- **RMSNorm** ([arXiv 1910.07467](https://arxiv.org/abs/1910.07467)) drops LayerNorm's mean subtraction and bias: divide by the root mean square, then scale by a learned gain $`\gamma`$ (formula above).
  - The motivation is systems: norms are ~0.17% of a transformer's FLOPs but up to ~25% of runtime because they are memory-bound ([CS336 at 15:32](https://www.youtube.com/watch?v=lVynu4bo1rY&t=932s)). RMSNorm needs one reduction instead of two.
  - In Narang et al.'s comparison ([arXiv 2102.11972](https://arxiv.org/abs/2102.11972)), RMSNorm gave more steps per second *and* slightly better loss.
- **Gemma's $`(1+w)`$ parameterization**: the gain is stored as an offset, $`y = \hat{x}\,(1 + w)`$ with $`w`$ initialized at 0. Same function, but a different "zero" for the parameter.
- **Zero-centered, weight-decayed norms**: Qwen3's QK-norm gains grew abnormally large, so **Qwen3-Next** adopts zero-centered RMSNorm with weight decay on the norm weights to stop that growth ([Qwen3-Next blog](https://www.alibabacloud.com/blog/602580)).
  - Why the two go together: weight decay pulls a parameter toward 0. For a plain gain $`\gamma`$ that shrinks the output toward zero, so nobody decays norm gains. For the offset $`w`$ it pulls the gain toward 1, the identity. **Zero-centering is what makes weight decay on norms safe.**

## Feed-forward layer

- **ReLU → GELU**: both work. GELU (GPT-3) differs from ReLU only by a smooth dip near zero ([CS336 at 21:28](https://www.youtube.com/watch?v=lVynu4bo1rY&t=1288s)). What the MLP does is in [Attention & Transformers §MLP](attention_transformers/notes.md#mlp).
- **Gated linear units (GLUs)**: multiply the activated branch elementwise by a second linear branch, then project down. With Swish as the activation ($`\mathrm{Swish}(z) = z\,\sigma(z)`$, also called SiLU) this is SwiGLU: <div align="center">
  $`\displaystyle \mathrm{FFN}_{\mathrm{SwiGLU}}(x) = \big(\mathrm{Swish}(xW_1) \odot xV\big)\,W_2`$ </div>
  - Why the hidden size is $`\tfrac{8}{3}d`$, not $`4d`$ (parameter matching):
    1. A plain FFN has two $`d \times d_{ff}`$ matrices. With $`d_{ff} = 4d`$ that is $`8d^2`$ parameters.
    2. A GLU has three ($`W_1`$, $`V`$, $`W_2`$), so $`3\,d\,d_{ff}'`$ parameters.
    3. Setting $`3\,d\,d_{ff}' = 8d^2`$ gives $`d_{ff}' = \tfrac{8}{3}d \approx 2.67d`$.
  - At matched parameters, Shazeer's GLU variants win by a small but consistent margin ([CS336 at 25:01](https://www.youtube.com/watch?v=lVynu4bo1rY&t=1501s)). **The gating is what helps; the activation inside the gate matters little.** Google models (T5, Gemma) use GeGLU, the Llama lineage SwiGLU.
  - SiLU over GELU is mostly cost: GELU needs the Gaussian CDF (or a tanh approximation), which is harder to fuse into fast kernels (Qwen3-from-scratch §5).
  - Exceptions work fine, e.g. Nemotron-4 340B's squared ReLU ([CS336 at 26:33](https://www.youtube.com/watch?v=lVynu4bo1rY&t=1593s)).
- **Bounding the GLU** (2025–26). Both factors of $`\mathrm{Swish}(xW_1) \odot xV`$ are unbounded, so when two large coordinates coincide the product becomes an activation outlier. Outliers overflow FP8/FP4 arithmetic and quantize badly. Two fixes:
  - **gpt-oss** hard-clamps both branches and adds $`+1`$ to the linear one: <div align="center">
    $`\displaystyle \mathrm{out} = \tilde g\,\sigma(1.702\,\tilde g)\cdot(\tilde u + 1), \qquad \tilde g = \min(g, 7),\ \ \tilde u = \mathrm{clip}(u, -7, 7)`$ </div>
    - $`z\,\sigma(1.702z)`$ is the sigmoid approximation of GELU.
    - **DeepSeek-V4** adopted it, with the linear part clamped to $`[-10, 10]`$ and the gate capped at 10.
  - **Kimi K3** replaces the hard clamp with a smooth one, SiTU-GLU (Sigmoid Tanh Unit GLU). It soft-caps both the gate's linear factor and the up branch with $`\mathrm{softcap}(z, \beta) = \beta\tanh(z/\beta)`$: <div align="center">
    $`\displaystyle \mathrm{SiTU\text{-}GLU}(x) = \beta_1\tanh\!\Big(\frac{W_g x}{\beta_1}\Big) \odot \sigma(W_g x) \odot \beta_2\tanh\!\Big(\frac{W_u x}{\beta_2}\Big), \qquad \beta_1 = 4,\ \beta_2 = 25`$ </div>
    - Near the origin it behaves like SwiGLU; for large inputs it approaches $`|f| \le \beta_1\beta_2 = 100`$.
    - Beam 2.0 and Inkling 2 Small use it too.

Source: [SwiGLU (arXiv 2002.05202)](https://arxiv.org/abs/2002.05202) · [gpt-oss reference code](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py) · [gpt-oss (arXiv 2508.10925)](https://arxiv.org/abs/2508.10925) · [DeepSeek-V4 (arXiv 2606.19348) §4.2.3](https://arxiv.org/abs/2606.19348) · [Kimi K3 report §2.3.2](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf) · [Reflection pretraining post](https://reflection.ai/blog/pretraining-beam2) · [Inkling 2 Small config](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json)

## Biases

- GPT-2 had a bias on every linear layer; Llama, PaLM and OLMo drop them all.
  - Same logic as RMSNorm: a bias is memory-bound, adds almost no expressiveness, and can cause stability problems ([CS336 at 17:50](https://www.youtube.com/watch?v=lVynu4bo1rY&t=1070s)).
- Attention biases came back in two 2025 models:
  - **gpt-oss**, alongside its learned per-head sink logit ([sinks](attention.md#letting-a-head-attend-to-nothing-sinks-and-output-gates)).
  - **GLM-4.5**. GLM-5 drops it again when it moves to MLA.
  - Neither report gives a reason. I read it as a cheap per-head offset that costs nothing at this scale (is this the actual motivation?).

## Shape hyperparameters

CS336's summary: **the consensus values sit in wide, flat basins**, so choose them for systems efficiency.

### FFN ratio $`d_{ff}/d`$

- 4 for non-gated FFNs, $`\approx 8/3`$ for GLUs ([above](#feed-forward-layer)).
- Llama 2 70B and Llama 3 use 3.5. CS336 reads this as Llama spending the parameters that grouped-query attention (GQA) saved on a bigger MLP ([CS336 at 45:39](https://www.youtube.com/watch?v=lVynu4bo1rY&t=2739s)).
- In Kaplan et al.'s sweep, loss is nearly flat for ratios from about 1 to 10 ([CS336 at 47:50](https://www.youtube.com/watch?v=lVynu4bo1rY&t=2870s)).
- In MoE models the per-expert ratio is far below 1 (DeepSeek-V3: expert width 2048 at $`d = 7168`$). The width moved into the number of experts ([MoE](moe.md#granularity-and-shared-experts)).

### Heads and head dim

- The textbook convention is $`n_{heads} \times d_{head} = d`$, and the basin around ratio 1 is wide ([CS336 at 49:43](https://www.youtube.com/watch?v=lVynu4bo1rY&t=2983s)).
- Modern models fix $`d_{head}`$ (usually 128, sometimes 64 or 256) and choose the head count separately, so the product drifts from $`d`$:
  - Qwen3-0.6B: 16 × 128 = 2048 = $`2d`$.
  - Qwen3-32B: 64 × 128 = 8192 = $`1.6d`$.
  - Qwen3-Next, Qwen3.5 and Gemma 4 use $`d_{head} = 256`$.
- **Head count goes in opposite directions, because query-head cost scales with context length**:
  - **GLM-4.5** uses 2.5× more attention heads (96 at $`d = 5120`$): no better training loss, but better reasoning benchmarks such as MMLU and BBH.
  - **Kimi K2** halved DeepSeek-V3's 128 heads to 64. Doubling the heads gave only 0.5–1.2% lower validation loss, but at 128k context it costs 83% more inference FLOPs, too much for long-context agentic use.

Source: [GLM-4.5 (arXiv 2508.06471)](https://arxiv.org/abs/2508.06471) · [Kimi K2 (arXiv 2507.20534)](https://arxiv.org/abs/2507.20534)

### Aspect ratio: depth vs width

- Most models sit near $`d / n_{layers} \approx 100`$ (GPT-3, Llama), and Kaplan et al. find roughly the same optimum at every model size ([CS336 at 52:28](https://www.youtube.com/watch?v=lVynu4bo1rY&t=3148s)).
  - The trade-off is mostly systems: depth has to be split by pipeline parallelism, which nobody wants; width splits easily with tensor parallelism ([Parallelism](../performance/parallelism.md)).
  - A Google sweep finds that total FLOPs matter far more than the shape ([CS336 at 54:21](https://www.youtube.com/watch?v=lVynu4bo1rY&t=3261s)).
- Width vs depth: GPT-OSS is the wider/shallower one, Qwen3 the deeper/narrower one (e.g. gpt-oss-20b: 24 layers at $`d=2880`$ vs Qwen3-30B-A3B: 48 layers at $`d=2048`$); depth buys flexibility but is harder to train due to instability issues, width buys inference speed at the cost of memory
- Labs that deliberately leave the band:
  - **GLM-4.5** goes deep, 92 layers at $`d = 5120`$, because deeper models reasoned better.
  - **GLM-5** cuts back to 78 layers (the report says 80) to reduce expert-parallel communication.
  - Mistral Small 3 (24B) uses only 40 layers to cut the time per forward pass, since layers run sequentially.

Source: [GLM-5 (arXiv 2602.15763)](https://arxiv.org/abs/2602.15763) · [Mistral Small 3](https://mistral.ai/news/mistral-small-3)

### Serial vs parallel sublayers

- GPT-J, PaLM and Cohere computed attention and the MLP *in parallel* from the same normalized input, $`x + \mathrm{Attn}(\mathrm{LN}(x)) + \mathrm{MLP}(\mathrm{LN}(x))`$, sharing the norm and fusing the input matmuls ([CS336 at 27:34](https://www.youtube.com/watch?v=lVynu4bo1rY&t=1654s); see also [Attention & Transformers](attention_transformers/notes.md#extensions)).
- It has faded: serial kernels got fast enough that the speedup isn't worth it, and you lose about half your effective depth ([CS336 at 29:03](https://www.youtube.com/watch?v=lVynu4bo1rY&t=1743s)).

### Vocabulary and embedding tying

- Vocabularies grew from ~32k (Llama 2) to 100–260k ([CS336 at 55:14](https://www.youtube.com/watch?v=lVynu4bo1rY&t=3314s)).
  - Two drivers: multilingual coverage (Gemma 2 inherits Gemini's 256k vocabulary), and bigger models can afford bigger vocabularies.
- Tying the input embedding to the output head saves a $`V \times d`$ matrix ($`V`$ = vocabulary size), which only matters when that matrix is a large share of the model.
  - Qwen3 ties at 0.6B, 1.7B and 4B and unties from 8B up. At 0.6B the embedding alone is $`151{,}936 \times 1024 \approx 0.16`$B parameters.

## Stability toolkit

- Loss spikes usually start in **the two softmaxes**, the output softmax over the vocabulary and the attention softmax. Each has an exponential and a division, both numerically dangerous ([CS336 at 66:21](https://www.youtube.com/watch?v=lVynu4bo1rY&t=3981s)).

### Output softmax: z-loss and final soft-capping

- **z-loss** penalizes the log of the softmax normalizer. Why it costs nothing ([CS336 at 68:09](https://www.youtube.com/watch?v=lVynu4bo1rY&t=4089s)):
  1. The log-probability of the target token $`y`$ is $`\log p_y = u_y - \log Z`$, with logits $`u`$ and $`Z = \sum_i e^{u_i}`$.
  2. Adding a constant $`c`$ to every logit leaves the softmax unchanged but shifts $`\log Z`$ by $`c`$, so the softmax is over-parameterized.
  3. So we can add $`\lambda \log^2 Z`$ to the loss. It picks the representative with $`\log Z \approx 0`$, where the computation is numerically safe, without restricting the distribution the model can express.
  - DCLM and OLMo 2 use PaLM-style output z-loss; OLMo 2 adds $`10^{-4} \cdot \log^2 Z`$. [DCLM](https://arxiv.org/html/2406.11794) · [OLMo 2, §3.3.3](https://arxiv.org/html/2501.00656)
- **Final-logit soft-capping**, $`u \leftarrow c\tanh(u/c)\ `$: Gemma 2 caps at 30.
- **FP32 LM head**: MiniMax-M1 traced a train/inference probability mismatch to high-magnitude activations in the LM head and ran the head in FP32 ([arXiv 2506.13585](https://arxiv.org/abs/2506.13585)). It matters most for RL, where the two must agree ([RL notes](../rl/notes.md)).

### Attention logits: QK-norm → soft-capping → QK-clip → Muon Split

- **QK-norm**: RMSNorm (per head) on queries and keys *before* the dot product, so the softmax inputs have bounded scale ([CS336 at 69:35](https://www.youtube.com/watch?v=lVynu4bo1rY&t=4175s)).
  - It came from vision and multimodal models (ViT-22B, [arXiv 2302.05442](https://arxiv.org/abs/2302.05442); Chameleon), and doesn't seem to hurt performance.
  - The learned gains can still grow ([zero-centered norms](#layernorm--rmsnorm--zero-centered-and-weight-decayed-norms)). Beam found that removing the gains strictly bounds the attention logits but hurts long-context extrapolation, so it kept them.
- **Logit soft-capping**: **Gemma 2** caps attention logits with $`c\tanh(z/c)`$ at 50.
  - It bounds the *outputs* of the dot product rather than its inputs, a harder intervention.
  - In NVIDIA's 830M-parameter ablation, QK-norm lowered perplexity (11.19 → 10.84), while soft-capping alone was statistically indistinguishable from the baseline. Adding soft-capping to QK-norm allowed a 1.5× higher stable learning rate than QK-norm alone. [NVIDIA ablation, Tables 3–4](https://openreview.net/pdf?id=RL6R5ryuL5#page=8)
  - Gemma 3 replaces Gemma 2's soft-capping with QK-norm ([arXiv 2503.19786](https://arxiv.org/abs/2503.19786)).
- **QK-clip (MuonClip)**: **Kimi K2** trains with Muon ([Muon](../optimization/muon.md)) and saw attention logits exceed 1000 in a mid-scale run ([arXiv 2507.20534](https://arxiv.org/abs/2507.20534) §2.1). Neither existing fix applies:
  - Soft-capping clips the logit but lets the underlying $`q \cdot k`$ keep growing.
  - QK-norm doesn't work with multi-head latent attention (MLA), whose keys are never fully materialized at inference ([MLA](attention.md#compressed-kv-entries-mla)).
  - Their fix acts on the *weights*, after each optimizer step:
    1. During the forward pass, record each head's max logit $`S^h_{\max}`$ over the batch.
    2. If it exceeds a threshold $`\tau`$ ($`\tau = 100`$ for K2), set $`\gamma_h = \tau / S^h_{\max}`$.
    3. Rescale that head's $`W_q`$ and $`W_k`$ by $`\gamma_h^{\alpha}`$ and $`\gamma_h^{1-\alpha}`$ ($`\alpha = 0.5`$), so its logits shrink by $`\gamma_h`$. The current step's forward and backward pass are untouched.
    4. Under MLA, only the head-specific components are rescaled; the rotary key shared across heads is left alone.
  - Clipping is per head because only a few heads have exploding logits. In K2 the max logit sat at the cap for the first ~30% of training, then decayed on its own.
- **Muon Split**: **GLM-5** also pairs MLA with Muon. It orthogonalizes each head's slice of the query/key/value up-projections separately, so different heads' projection weights update at different scales ([arXiv 2602.15763](https://arxiv.org/abs/2602.15763)).
  - It was introduced as a *quality* fix: plain MLA couldn't match GQA with 8 KV heads under Muon, and MLA with Muon Split could.
  - GLM-5's attention logits also stayed stable through pretraining without any clipping.
- **DeepSeek-V4** can use QK-norm because its shared-KV attention materializes the KV entry: RMSNorm on each query head and on the single KV head ([shared-KV attention](attention.md#one-shared-kv-head-shared-kv-mqa)).

### Summary

| What blows up | Fix | Who uses it |
|---|---|---|
| Output softmax normalizer | z-loss; final-logit soft-cap; FP32 LM head | OLMo 2, PaLM; Gemma 2/4, Beam, Inkling 2; MiniMax-M1 |
| Attention logits | QK-norm; soft-capping; QK-clip; Muon Split | OLMo 2, Gemma 3, Qwen3, GLM-4.5, Beam; Gemma 2; Kimi K2/K3; GLM-5 |
| Norm gains | zero-centered RMSNorm + weight decay | Qwen3-Next, MiniMax M4 |
| FFN activations | SwiGLU clamp; SiTU-GLU | gpt-oss, DeepSeek-V4, MiniMax M3; Kimi K3, Beam 2.0 |
| Attention outputs | output gate, attention sinks → [Attention](attention.md#letting-a-head-attend-to-nothing-sinks-and-output-gates) | Qwen3-Next, Beam; gpt-oss, DeepSeek-V4 |
| Router | z-loss, FP32 router, anticipatory routing → [MoE](moe.md#router-stability) | ST-MoE, OLMoE; DeepSeek-V4 |
| Residual stream | sandwich norm, depth scaling, mHC → [Residual stream and depth](residual_and_depth.md#why-the-residual-stream-grows) | Beam, DeepSeek-V4 |

## Implementation aside: combined QKV projection

- 1 large GEMM (vs 3), fewer kernel launches
- Memory: reading $`X`$ once instead of 3 times
- Large matrix multiplies generally achieve better GPU occupancy and tensor core utilization
- Downsides: reshape/permute overhead, cache behavior
- See the line-by-line walkthrough of a merged-QKV implementation in [Basics](../../fundamentals/dl/01_basics/notes.md)

## Who deviates

Against the Llama 2 baseline (pre-norm RMSNorm, SwiGLU, no biases, nothing on the logits); values from each model's report or `config.json`. Embeddings untied unless noted.

| Model | Norms | FFN | Biases | Logit control | Vocab |
|---|---|---|---|---|---|
| Llama 2 / 3 | pre-norm RMSNorm | SwiGLU, 2.7–3.5$`d`$ | none | none | 32k / 128k (3.2 1B/3B tied) |
| OLMo 2 | output norm | SwiGLU, ~8/3$`d`$ | none | QK-norm, z-loss | 100k |
| Gemma 2 | sandwich, $`(1+w)`$ gains | GeGLU | none | soft-cap 50 / 30 | 256k, tied |
| Gemma 3 / 4 | sandwich, $`(1+w)`$ gains | GeGLU | none | QK-norm; Gemma 4 also final cap 30 | 262k, tied |
| Qwen3 | pre-norm | SwiGLU | QKV bias removed | QK-norm | 152k, tied ≤ 4B |
| Qwen3-Next | zero-centered, weight-decayed | SwiGLU | none | QK-norm, output gate | 152k |
| gpt-oss | pre-norm | clamped SwiGLU (±7, +1) | attention bias | sink logit | 201k |
| DeepSeek-V4 | pre-norm, per-head Q/KV RMSNorm | clamped SwiGLU (±10) | none | QK-norm on shared KV | 129k |
| Kimi K2 | pre-norm | SwiGLU | none | QK-clip (MLA), 64 heads | 160k |
| Kimi K3 | pre-norm, RMSNorm before latent-MoE up-projection | SiTU-GLU | none | QK-clip | 160k |
| GLM-4.5 | pre-norm | SwiGLU | attention bias | QK-norm, 96 heads, 92 layers | 152k |
| GLM-5 | pre-norm | SwiGLU | none | Muon Split (MLA), 78 layers | 155k |
| MiniMax-01 | DeepNorm (post-norm) | SwiGLU experts | none | — | 200k |
| MiniMax M3 / M4 | per-head QK-norm; M4 zero-centered + weight-decayed | clamped SwiGLU (±7) | none | QK-norm | 200k |
| Beam | sandwich, output gains $`1/\sqrt{L}`$ | SwiGLU (SiTU-GLU in Beam 2.0) | none | QK-norm with gains, final cap 30 | 152k |
