# Model Architecture

| File | Contents |
|---|---|
| [llm_architectures.md](llm_architectures.md) | Overview: the 2026 recipe, the pressures behind each change, eras, a model comparison table, one paragraph per lab |
| [block.md](block.md) | Norms, feed-forward layer, biases, shape hyperparameters, stability toolkit; GPT-2 → Llama 2 → Qwen3 |
| [positional.md](positional.md) | RoPE base scaling, YaRN, partial RoPE, NoPE interleaving, learned relative bias, length-dependent logit scaling |
| [attention.md](attention.md) | Shrinking the KV cache: GQA, MLA, shared-KV, cross-layer sharing, local/global stacks, sinks and output gates |
| [sparse_attention.md](sparse_attention.md) | DeepSeek's line: NSA, DSA, index sharing, CSA/HCA, CSA2; MiniMax's MSA, Qwen's QSA |
| [linear_attention.md](linear_attention.md) | Linear attention, Mamba-2, (Gated) DeltaNet, KDA, lightning attention; hybrid ratios; MiniMax's reversal |
| [moe.md](moe.md) | Router, expert granularity, load balancing, systems constraints, router stability, Engram / n-gram memory |
| [residual_and_depth.md](residual_and_depth.md) | Hyper-connections → mHC and relatives, looped transformers, multi-token prediction → drafters |
| [multimodal_llms.md](multimodal_llms.md) | Unified embedding-decoder vs cross-modality attention; Qwen-VL's ViT, 2D RoPE and M-RoPE; native multimodality in 2026 |
| [attention_transformers/](attention_transformers/notes.md) | Mechanism deep-dive: attention math, RoPE wavelengths, GQA, flash attention, KV cache, Titans (+ `code.ipynb`, `moe.py`) |

Pre-2023 model deltas (BERT, T5, GPT-2): [fundamentals/dl/17_nlp/pre_training.md §Model Trends](../../fundamentals/dl/17_nlp/pre_training.md).
