# Training Recipes

| File | Contents |
|---|---|
| [notes.md](notes.md) | The end-to-end recipe by stage (pretraining, midtraining, long context, multimodal, SFT and cold start, RL, consolidation): what to do at each stage, how much of what data, and each lab's interesting deviations. From the DeepSeek, Qwen, Kimi, GLM, MiniMax, Reflection, Thinking Machines, OLMo 3 and Nemotron 3 reports, early 2025 to Dec 2026 |
| [pretraining_data.md](pretraining_data.md) | Building a pretraining corpus: extraction, heuristic filters, dedup, quality classifiers, synthetic rephrasing, mixtures, repetition, decontamination |

The mechanics live elsewhere: SFT, DPO and distillation in [post_training/](../post_training/), RL algorithms in [rl/](../rl/), verifiers and reward models in [evals/](../evals/), token budgets and repetition in [optimization/scaling.md](../optimization/scaling.md).
