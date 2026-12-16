# RL

| File | Contents |
|---|---|
| [notes.md](notes.md) | **Main document.** Setup (MDP vs bandit view, rewards, on/off-policy), VPG derivation + EGLP, REINFORCE, RLOO, TRPO (trust region, natural gradient), PPO (full loss, KL early stopping), GAE, PPO for LLMs (per-token KL reward, whitening, value loss, rollout/minibatch/microbatch), GRPO; long-context PPO (SAO, CompactionRL); token- vs sequence-level importance sampling (GSPO), async RL & staleness, DAPO, TIS / CISPO / masking, score centering, Dr. GRPO; ScaleRL ablations |
| [kl_divergence.md](kl_divergence.md) | Schulman's k1/k2/k3 estimators; KL in reward vs KL as loss from the gradient's point of view (why k3-as-loss is a biased first-order surrogate); implementation hygiene; forward vs reverse KL in distillation / RLHF / SFT / TRPO |
| [rlhf_ppo.md](rlhf_ppo.md) | Case study of OpenAI's original 2019 RLHF code: what's dated, reward-model init and normalization, truncation rule, adaptive-KL controller, PyTorch vs TensorFlow Adam ε |
| `code.ipynb` | Value iteration / Q-learning / REINFORCE code |

Classic RL foundations (MDPs, value functions, MC vs TD, DQN) live in [fundamentals/dl/18_rl](../../fundamentals/dl/18_rl/notes.md).

Write-up backlog: see [TODO.md](../TODO.md).
