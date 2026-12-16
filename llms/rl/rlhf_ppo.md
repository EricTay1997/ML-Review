# RLHF with PPO: The Original OpenAI Implementation

A case study of OpenAI's first RLHF codebase, [`lm-human-preferences`](https://github.com/openai/lm-human-preferences) ([Ziegler et al. 2019](https://arxiv.org/abs/1909.08593)): GPT-2 trained with PPO to continue book passages in a given style (positive sentiment, vivid description). Primary source: Hugging Face's reproduction, [The N Implementation Details of RLHF with PPO](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo) (Huang et al. 2023), checked against the original code. 

The parts that carry over to any PPO-on-LLM setup (the per-token KL reward and its triangle, whitening, λ-return value targets, the clipped value loss, matching the sampler's log-probs, rollout / minibatch / microbatch) are in [PPO for LLMs](notes.md#ppo-for-llms-the-rlhf-recipe). 

This file keeps what's specific to this code and what's dated about it. For the conceptual RLHF pipeline see [Post-Training](../post_training/notes.md).

## What's dated

- **Fixed-length responses.** Queries are 64 tokens and responses are always 24: sampling ignores EOS and draws from the full softmax (no top-k or top-p). OpenAI's later [summarize-from-feedback](https://github.com/openai/summarize-from-feedback) code stops at EOS and reads the reward at the last real token.

## Reward model

- Reads the query + response and outputs one scalar per token. The reward is the one at the last token.
- **Head init.** Weights $`\sim \mathcal{N}(0, \sigma^2)`$ with $`\sigma = 1/\sqrt{d_{\mathrm{model}} + 1}`$, bias 0. [Stiennon et al. 2020](https://arxiv.org/abs/2009.01325) uses the same init; its appendix drops the square root, a typo.
- Trained for **one epoch**, with the learning rate annealed to 0. The descriptiveness task only has about 5k human labels, so more epochs would overfit.
- **Normalization.** The reward is $`g \cdot \mathrm{rm}(x, y) + b`$, with a gain $`g`$ and bias $`b`$ set as follows:
  1. Sample responses $`y \sim \pi_{\mathrm{ref}}(\cdot \mid x)`$ from the reference policy and score them.
  2. Measure the scores' mean $`\mu`$ and std $`\sigma`$.
  3. Set $`g = 1/\sigma`$ and $`b = -\mu/\sigma`$, so rewards have mean 0 and std 1 on the reference's own outputs.

  This is done before and after reward-model training, "to keep the scale of the reward model consistent across training".

## Policy training

- **Init.** The policy starts from the pretrained model, which is also $`\pi_{\mathrm{ref}}`$. The value head is a scalar head on the policy, initialized to **zero**, so $`V \equiv 0`$ at the start.
- Dropout off, logits divided by the sampling temperature (why: [PPO for LLMs](notes.md#ppo-for-llms-the-rlhf-recipe)).
- **Truncation rule.** To make responses end like a sentence, truncate at the first period at or after token 16. If there is no period between tokens 16 and 24, the reward-model score is replaced by a fixed **−1**: a penalty, not a bonus. Only responses that pass this rule are sent to human labelers.
- **Hyperparameters** (defaults in `train_policy.py`): 4 PPO epochs, policy and value clip 0.2, value-loss coefficient 0.1, $`\gamma = 1`$, $`\lambda = 0.95`$, no entropy bonus. The learning rate is annealed linearly to 0.
- **Whitening.** Rewards are whitened without shifting the mean, advantages fully. Both happen over the minibatch, and with one minibatch (the default) that's the whole batch. Gotcha: TF's `moments` uses the population variance, so match it with `torch.var(unbiased=False)`.
- **Seeds.** Each data-parallel rank uses seed `seed + rank * 100003`. With a shared seed, every rank would sample the same responses.
- **Adaptive KL controller.** $`\beta`$ is nudged so the KL to the reference tracks a target: <div align="center">
  $`\displaystyle e = \mathrm{clip}\!\left(\frac{\mathrm{KL}}{\mathrm{KL}_{\mathrm{target}}} - 1,\ -0.2,\ 0.2\right), \qquad \beta \leftarrow \beta\left(1 + e \cdot \frac{n}{H}\right)`$ </div>
  - $`\mathrm{KL}`$ is the batch mean of $`\sum_t \mathrm{kl}_t`$, the response-summed per-token KL from [PPO for LLMs](notes.md#ppo-for-llms-the-rlhf-recipe). So it is the KL to the **reference**, per response. The blog's prose says "between the current policy and the previous policy", but the code uses the reference log-probs.
  - $`n`$ is the number of episodes in the batch and $`H`$ the horizon (10,000 episodes). For the stylistic tasks, $`\beta_0 = 0.15`$ and $`\mathrm{KL}_{\mathrm{target}} = 6`$ nats.
  - It's a proportional controller with a capped error: each batch multiplies $`\beta`$ by at most $`1 \pm 0.2\,n/H`$, so over $`H`$ episodes $`\beta`$ moves by at most a factor $`e^{0.2} \approx 1.2`$.

## PyTorch vs TensorFlow Adam

The most surprising detail in the reproduction: the same `eps` gives different updates.

- Both bias-correct the moments, $`\hat m_t = m_t/(1-\beta_1^t)`$ and $`\hat v_t = v_t/(1-\beta_2^t)`$, but add $`\varepsilon`$ in different places: <div align="center">
  $`\displaystyle \text{PyTorch: } \Delta\theta = -\alpha\,\frac{\hat m_t}{\sqrt{\hat v_t} + \varepsilon}, \qquad \text{TF: } \Delta\theta = -\alpha\,\frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t} \cdot \frac{m_t}{\sqrt{v_t} + \hat\varepsilon}`$ </div>
- Multiply PyTorch's numerator and denominator by $`\sqrt{1-\beta_2^t}`$ and the two forms match, except PyTorch's constant becomes $`\varepsilon\sqrt{1-\beta_2^t}`$. With $`\beta_2 = 0.999`$ that is about $`0.03\varepsilon`$ at step 1, $`0.3\varepsilon`$ at step 100 and $`0.8\varepsilon`$ at step 1000.
- **So with the same `eps`, PyTorch takes larger steps early in training**, for every parameter whose $`\sqrt{v_t}`$ is comparable to $`\varepsilon`$.
- Measured on identical data after two epochs:

  | | TF1 Adam | PyTorch Adam |
  |---|---|---|
  | Approx KL | 0.00037 | 0.0024 (≈6×) |
  | Clipfrac | 0.0046 | 0.020 (≈4.4×) |
  | Max ratio | 1.23 | 1.81 |

  A TF-style Adam written in PyTorch matched TF1.
- Larger models suffer more. On gpt2-xl the PyTorch runs showed KL and score spikes (KL up to 17.5 in one seed on sentiment) that gpt2 didn't.
- For Adam itself, see [optimization notes](../../fundamentals/dl/04_optimization_and_regularization/notes.md#going-back-to-first-order-methods).
