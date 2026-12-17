# Post-Training

| File | Contents |
|---|---|
| [notes.md](notes.md) | Stages (Tülu 3; SFT → per-domain RL → OPD), SFT vs RL vs OPD intuition and why on-policy forgets less (RL's Razor), SFT (LIMA, hallucinations, data), PEFT (LoRA, LoRA Without Regret), distillation (off-policy, OPD, G-OPD, MOPD, OPSD), RLHF pipeline, DPO (+ length-normalized DPO, ΨPO), RLCAI, guidance, inference-time scaling, reasoning effort (reward modeling and hacking moved to [evals/](../evals/llm_evals.md)) |
| `post_training.ipynb` | — lives in [fundamentals/dl/17_nlp](../../fundamentals/dl/17_nlp/) next to its data/weights/helpers (LoRA + DPO from-scratch code) |

The RL side (PPO mechanics, GRPO and variants) lives in [rl/](../rl/).
