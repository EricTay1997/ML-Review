# Post-Training

Post-Training comes after pretraining / midtraining. Here we cover data, loss, stages, etc. RL mechanics (policy gradients, PPO, GRPO and variants) live in [RL notes](../rl/notes.md), KL directions and estimators in [KL Divergence](../rl/kl_divergence.md), and reward models, verifiers and reward hacking in [Evals and Reward Models](../evals/llm_evals.md). Compressing a trained model (quantization etc.) is in [Computational Performance](../performance/basics.md).

## Stages

- One canonical recipe is **Pretrain → SFT → per-domain RL → on-policy distillation (OPD)** ([nrehiew](https://nrehiew.github.io/blog/sft_rl_opd/)). The full end-to-end recipe, stage by stage with each lab's deviations and data, is in [Training Recipes](../recipe/notes.md).
  - SFT gives the output format and basic instruction following, so RL has something to sharpen.
  - RL is run separately per domain (math, code, agents...) to get specialist teachers.
  - OPD merges the specialists into one student (GLM 5, DeepSeek V4, MiMo-V2-Flash; see [MOPD](#merging-domain-experts-mopd)).

## Intuition

Sources: [SFT, RL, and On-Policy Distillation Through a Distributional Lens (nrehiew)](https://nrehiew.github.io/blog/sft_rl_opd/) and [RL's Razor (arXiv 2509.04259)](https://arxiv.org/abs/2509.04259). 

- We can think of pretraining as compressing all text into the model's weights. Post-training sharpens these weights to a target distribution.

| Method | Samples from | Signal | Target |
|---|---|---|---|
| SFT | a fixed dataset (off-policy) | dense: every token | the dataset distribution, however far away |
| RL | the current policy (on-policy) | sparse: one reward per rollout | the current policy, filtered toward high reward |
| OPD | the current policy (on-policy) | dense: teacher log-prob per token | the teacher, but only on states the student visits |

- **SFT** minimizes cross-entropy to a fixed dataset, i.e. the forward KL $`D_{KL}(p_{\mathrm{data}} \,\|\, \pi_\theta)`$ up to a constant. The starting model doesn't appear in the loss, so nothing prefers a nearby solution: if the data is far from the model, the model is pulled all the way there.
  - This makes catastrophic forgetting SFT's natural failure mode. It is also what makes SFT good for a cold start, where the output format has to change a lot.
- **RL** samples from itself, scores the samples and shifts probability toward the high-reward ones. With a 0/1 reward, RL's target is **the current policy conditioned on success**, which is close to the current policy by construction.
- **OPD** sits in between. It has a teacher like SFT, but the states come from the student like RL. Roughly, it is RL with the advantage replaced by the per-token log-ratio between teacher and student (dense rewards).

### Why on-policy training forgets less (RL's Razor)

- **Setup.** Qwen 2.5 3B-Instruct is fine-tuned on math, science Q&A and tool use, once with SFT and once with GRPO (binary reward, no KL penalty). Forgetting is the drop on unrelated benchmarks (HellaSwag, MMLU, IFEval, HumanEval, ...).
  - At the same new-task accuracy, RL leaves the old benchmarks nearly untouched while SFT trades them away. 
- **The forgetting law.** Across methods and hyperparameters, forgetting is correlated with the KL from the base policy $`\pi_0`$ to the fine-tuned policy $`\pi`$, measured on prompts $`x`$ from the *new* task $`\tau`$: <div align="center">
  $`\displaystyle \mathbb{E}_{x \sim \tau}\big[D_{KL}(\pi_0 \,\|\, \pi)\big]`$ </div>
  - A quadratic fit gives $`R^2 = 0.96`$ on a toy task and 0.71 on the LLM runs. The toy task is ParityMNIST: MNIST relabeled as even/odd, so many output distributions are equally correct, like in generation.
  - Useful in practice because it needs no old-task data: you can watch it during fine-tuning.
- **What matters is whether the samples come from the current model.**
  - SFT on samples from an RL-trained model matches RL's learning-forgetting tradeoff.
  - SFT and GRPO differ in two ways (where the samples come from, and whether wrong answers get pushed down), so they test all four combinations:
    - On-policy: GRPO (uses negatives) and 1–0 REINFORCE (reward 1 if correct, 0 otherwise, i.e. SFT on the model's own correct samples).
    - Offline: SFT, and SimPO (an offline preference loss, with wrong answers from another model as the negatives).
    - 1–0 REINFORCE behaves like GRPO and SimPO behaves like SFT, so the negative gradients aren't what reduces forgetting.
- **Why on-policy lands near the start: alternating projections.** Take a binary reward $`R(y) \in \{0, 1\}`$ and let $`S`$ be the set of correct outputs.
  - *Correct policies* $`P^* = \{q : \mathbb{E}_q[R] = 1\}`$: every distribution that puts all its mass on $`S`$.
  - *Feasible policies* $`\Pi`$: the ones the network can represent. $`\pi_0`$ and every $`\pi_t`$ are in $`\Pi`$; most of $`P^*`$ is not.
  - One policy-gradient step on the current policy $`\pi_t`$ is two projections:
    1. *I-projection* ($`\Pi \to P^*`$, rejection sampling). Keeping only the correct samples from $`\pi_t`$ gives $`q_t = \pi_t(\cdot \mid S)`$. This is the closest correct policy to $`\pi_t`$, $`q_t = \arg\min_{q \in P^*} D_{KL}(q \,\|\, \pi_t)`$, because for any $`q`$ supported on $`S`$, $`D_{KL}(q \,\|\, \pi_t) = D_{KL}(q \,\|\, \pi_t(\cdot \mid S)) - \log \pi_t(S)`$.
    2. *M-projection* ($`P^* \to \Pi`$, fit). The policy-gradient objective with the sampling distribution detached is $`\mathbb{E}_{y \sim \pi_t}[R(y) \log \pi(y)] = \pi_t(S) \cdot \mathbb{E}_{y \sim q_t}[\log \pi(y)]`$. That is a gradient step on cross-entropy to $`q_t`$, i.e. toward the closest feasible policy $`\arg\min_{\pi \in \Pi} D_{KL}(q_t \,\|\, \pi)`$.
    3. Alternating the two (EM with information projections) converges to $`\arg\min_{\pi \in P^* \cap \Pi} D_{KL}(\pi \,\|\, \pi_0)`$.
  - **Among all policies that solve the task, RL picks the one closest to where it started.** SFT fits a fixed target that can be arbitrarily far away.
- **Ruled-out explanations.** Weight change (L1, Fisher-weighted L2, spectral norm), activation drift and update rank all correlate weakly with forgetting.
  - "RL updates only a small subnetwork" ([Mukherjee et al., arXiv 2505.11711](https://arxiv.org/abs/2505.11711)) turned out to be a bfloat16 artifact: RL's small updates don't cross bf16's mantissa threshold, so many weights don't change at all. In fp32 the sparsity disappears with identical performance, and every method gives full-rank updates. 
- **OPD inherits this.** nrehiew trained an SFT teacher and an RL teacher on a minimal-code-editing task (fix the bug without rewriting anything else).
  - The SFT teacher lost general coding ability (LiveCodeBench 0.286 vs the RL teacher's 0.320).
  - OPD students of the two teachers ended up nearly identical, slightly beat the RL teacher on held-out bug types, and forgot only a little (0.297 and 0.314). So the SFT teacher's student forgot less than its own teacher.
  - In practice, you can overtrain a specialist however you like (even with brute-force SFT), then OPD it into the main model.
- The optimizer also matters for the learning-forgetting tradeoff; see [Norms and Steepest Descent](../optimization/norms.md#open-questions).

## SFT

### Hallucinations

- [Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations? (arXiv 2405.05904)](https://arxiv.org/pdf/2405.05904): what happens when SFT examples introduce knowledge the model didn't acquire in pretraining:
  - (1) LLMs learn fine-tuning examples with new knowledge _slower_ than examples consistent with the model's pre-existing knowledge
  - (2) Once the examples with new knowledge are eventually learned, they _increase the model's tendency to hallucinate_
  - Implication: SFT is better at eliciting knowledge/behavior the model already has than at injecting new facts.
  - Since new-knowledge examples are learned late, early stopping mitigates the hallucination cost.

### SFT Data

- **Whether more data helps depends on what SFT is teaching.**
  - **Format and style saturate early.** [LIMA (arXiv 2305.11206)](https://arxiv.org/abs/2305.11206) fine-tunes LLaMa on 1,000 curated examples. In its 7B ablation, ChatGPT-graded helpfulness doesn't improve from 2K to 32K Stack Exchange examples, and adding just 30 multi-turn dialogues raises excellent multi-turn responses from 45.2% to 76.1%.
    - Even the curation barely matters: the 1,000 examples with the longest responses beat LIMA's hand-picked set ([Long Is More, arXiv 2402.04833](https://arxiv.org/abs/2402.04833)).
  - **Skills keep scaling.** On objective benchmarks (math, code, instruction following, multihop QA), performance rises as a power law in the number of fine-tuning examples. A handful of examples fixes the style but doesn't saturate the math score ([Revisiting the Superficial Alignment Hypothesis, arXiv 2410.03717](https://arxiv.org/abs/2410.03717)). [Tülu 3 (arXiv 2411.15124)](https://arxiv.org/abs/2411.15124) likewise keeps improving with more SFT data.
    - So LIMA's plateau likely reflects its metric: graded helpfulness mostly sees style.
  - **Small reasoning sets need a strong base.** s1 (1,000 examples) and LIMO (~800) get strong competition math by fine-tuning Qwen2.5-32B-Instruct, but LIMO's own hypothesis assumes the domain knowledge was "comprehensively encoded during pre-training". OpenThoughts (below) beats both s1.1 and LIMO at every data scale it tested, up to 1.2M examples.
- **Good questions and the right teacher matter more than polished answers.** Most of the evidence is from [OpenThoughts (arXiv 2506.04178)](https://arxiv.org/abs/2506.04178): 1,000+ controlled ablations of a reasoning-SFT pipeline, where questions are collected and a teacher model writes the answers ([off-policy distillation](#off-policy-distillation)).
  - **Question source and difficulty matter.** The best and worst code question sources differ by 17.2 points. Filtering questions by LLM-rated difficulty or response length beats the fastText/embedding filters used for pretraining data.
  - **Answer filtering doesn't help.** No verification or answer-filtering method gave a significant gain, so keep the samples.
  - **The best model isn't always the best teacher.** QwQ-32B beats DeepSeek-R1 as a teacher (+1.9 points on code, +2.6 on math) despite scoring lower itself. Models of 3B or less learn better from shorter, simpler chains ([Small Models Struggle to Learn from Strong Reasoners, arXiv 2502.12143](https://arxiv.org/abs/2502.12143)).
  - At million-example scale, self-scoring selection methods barely beat random. Diversity matters more than quality, and filtering by token length is the one reliable trick ([Xia et al., arXiv 2410.09335](https://arxiv.org/abs/2410.09335)).
- **More data doesn't have to mean more prompts.**
  - **Extra answers per question work as well as extra questions.** Sampling 16 teacher answers per question matches or beats covering more questions with fewer answers each (OpenThoughts).
    - Contrast with DPO, where extra pairs per prompt didn't help Tülu 3 (see [preference data lessons](#direct-preference-optimization-dpo)).
  - **Repeating beats new data at a fixed number of gradient updates** ([Data Repetition Beats Data Scaling, arXiv 2602.11149](https://arxiv.org/abs/2602.11149)). Olmo3-7B trained on 400 long chain-of-thought samples for 128 epochs beats 51,200 samples for 1 epoch by 12–26 points on AIME and GPQA, and forgets less on MMLU.
    - Gains plateau once training-set token accuracy nears 100% (~32–64 epochs for Olmo3-7B), which makes it a good stopping signal. Held-out validation loss rises the whole time, so it isn't one.
    - Traces with wrong final answers trained as well as correct ones, in line with answer filtering not helping.
    - The teacher decides whether more unique data helps: going from 6.4K to 25.6K updates raises pass rate from 55.0% to 66.6% with a Qwen3-8B teacher, but lowers it from 54.0% to 49.5% with a Qwen3-0.6B teacher.
- **Recipe.** For format, ~1,000 curated examples is enough. For skills, collect hard questions, pick a teacher the student can learn from, sample several answers per question, skip answer filtering, and repeat epochs until training token accuracy saturates before reaching for more unique data.

## Parameter Efficient Fine-Tuning (PEFT)

- LoRA
  - Suppose we only finetune our linear layers, excluding bias terms, converting weight $`W \in \mathbb{R}^{a \times b}`$ to $`W'`$
  - We can reparameterize $`W'`$ as $`W + \Delta W`$
  - LoRA is a low rank approximation of $`\Delta W = AB`$, $`A \in \mathbb{R}^{a \times r}, B \in \mathbb{R}^{r \times b}`$
  - We can then freeze our original model, and focus on training $`A`$ and $`B`$ matrices for each of our linear layers.
  - LoRA does not increase inference latency because weights can be merged with the base model. 
- See examples in [Diffusion](../../fundamentals/dl/10_diffusion/notes.md), [NLP](../../fundamentals/dl/17_nlp/post_training.md), and [CV](../../fundamentals/dl/16_computer_vision/notes.md).

### LoRA Without Regret

Source: [LoRA Without Regret (Schulman / Thinking Machines)](https://thinkingmachines.ai/blog/lora/). FullFT = full fine-tuning. The post writes LoRA as $`W' = W + \frac{\alpha}{r}BA`$, with rank $`r`$, scale $`\alpha`$ (32 by default) and $`B`$ initialized to zero.

- **Why use LoRA at all? Training: fewer GPUs and up to ~1.5× fewer FLOPs. Serving: many adapters on one base.**
  - **Less memory, so a smaller minimum cluster.** FullFT keeps gradients and Adam moments for every weight, ~16 bytes/param vs 2 for bf16 inference weights (see [Training vs Inference](../performance/basics.md#training-vs-inference)), so it usually needs ~10× more accelerators than sampling from the same model. LoRA keeps that state only for $`A`$ and $`B`$, so it could train on a layout only slightly bigger than sampling.
  - **Less compute: ~2/3 of FullFT's FLOPs per step.** For an $`N \times N`$ weight, FullFT does $`3N^2`$ multiply-adds (forward $`Wx`$, backward $`W^\top \bar y`$, weight gradient $`x \bar y^\top`$). LoRA skips the weight gradient and adds $`6NR`$ for $`A`$ and $`B`$ at rank $`R`$, so $`2N^2 + 6NR`$ in total.
    - At most a ~1.5× saving, and only if LoRA needs the same number of steps (the low-regret regime below). Less at long context, since attention FLOPs don't shrink.
    - In RL, most wall-clock goes to sampling, which LoRA doesn't speed up.
  - **Multi-tenant serving.** The base weights are shared, so one inference server can hold many adapters and batch requests across them (vLLM and SGLang support this).
  - **Small adapters are cheap to move and store.** Rank-1 LoRA on Llama-3.1-8B is 3M parameters, ~0.04% of the model. This matters when you swap between many adapters, sync an RL policy to the samplers after every step (an adapter instead of 16 GB of bf16 weights for an 8B model), or keep many checkpoints.
- **Takeaway: LoRA matches FullFT in sample efficiency and final loss when (1) it is applied to every layer, especially the MLP/MoE layers, and (2) it isn't capacity-constrained.** They call this the "low-regret regime" and find it covers most post-training.
- **Capacity.** FullFT and high-rank LoRA trace the same loss curve, linear in log(steps). Lower ranks fall off that curve at a step count that grows with rank. There's no hard floor, just slower learning once the adapter runs out of room.
- **RL needs almost no capacity: rank-1 LoRA matches FullFT.**
  - SFT gets $`O(\text{tokens})`$ bits per episode. Policy gradient gets $`O(1)`$, because the only reward-dependent quantity in the update is the scalar advantage. If the advantage takes $`B`$ distinct values, that's at most $`\log_2 B`$ bits.
  - On MATH: 10K problems × 32 samples ≈ 320K bits to absorb, while rank-1 LoRA on Llama-3.1-8B already has 3M parameters.
  - The same bit counting is why [OPD](#on-policy-distillation-opd) is cheap: a teacher gives $`O(\text{tokens})`$ bits per episode.
- **Put LoRA on the MLPs.** Attention-only LoRA underperforms MLP-only LoRA even at matched parameter count, and adding attention on top of MLP LoRA gains nothing.
  - Their explanation uses the empirical [NTK](../optimization/ntk.md): the kernel $`K(i, j) = g_i \cdot g_j`$ (dot products of per-token gradients) is dominated by the layers with the most parameters, so LoRA only reproduces FullFT's kernel if it covers those layers.
- **Batch size.** LoRA pays a bigger loss penalty than FullFT at large batch sizes, independent of rank, so it's a property of the $`BA`$ product parametrization. Both do best at small batches anyway.
- **Learning rate.**
  - **The optimal LoRA LR is ≈ 10× FullFT's**, for both SFT and RL (a fit over 14 Llama and Qwen models gives 9.8×). Short runs (under ~100 steps) want ~15×. They don't have a theory for the 10.
  - The $`\alpha/r`$ factor makes the optimal LR nearly independent of rank. Write $`BA = \sum_{i=1}^r b_i a_i^\top`$. At init every rank-1 term gets the same expected first update regardless of $`r`$, so $`\frac{1}{r}\sum_i b_i a_i^\top`$ is a sample mean whose expectation doesn't depend on $`r`$. Early learning curves are identical across ranks.
  - Since $`B = 0`$ at init, $`A`$'s updates have no effect at first, and the effective LR grows as $`B`$ grows. **LoRA has a built-in warmup**, which is why short runs want a higher LR.
  - Of the four knobs ($`\alpha`$, $`A`$'s init scale $`\mathrm{init}_A`$, $`\mathrm{LR}_A`$, $`\mathrm{LR}_B`$), only two combinations matter under Adam: $`\alpha \cdot \mathrm{init}_A \cdot \mathrm{LR}_B`$ sets the size of the first updates, and $`\mathrm{init}_A / \mathrm{LR}_A`$ sets how many steps $`A`$ takes to move away from its init. They couldn't beat the Hugging Face `peft` defaults.
- **Where LoRA falls short.**
  - Large SFT datasets: in the OPD post's reasoning runs, rank-32 LoRA trailed FullFT by 13% after 400K prompts of SFT, and by only 6% after OPD.
  - It doesn't stop forgetting: mid-training on new documents with LoRA learned less *and* still lost instruction following.

## Distillation

### Off-policy distillation

Source: [On-Policy Distillation (Thinking Machines)](https://thinkingmachines.ai/blog/on-policy-distillation/).

- Train the student on teacher trajectories, either on the teacher's full next-token distributions ("logit distillation") or on sampled sequences, which estimate the same objective without bias. Either way this is SFT on teacher data, i.e. forward KL to the teacher; see [KL Divergence](../rl/kl_divergence.md#distillation).
- **Compounding error.** The student only learns in states the teacher visits. After an early mistake the teacher would never make, the student is in states it never trained on, and it drifts further. DAgger ([Ross et al., arXiv 1011.0686](https://arxiv.org/abs/1011.0686)) fixes this by having the teacher label the states the student visits, which is what OPD does.
- The student can pick up the teacher's style and confidence without its accuracy ([The False Promise of Imitating Proprietary LLMs, arXiv 2305.15717](https://arxiv.org/abs/2305.15717)).
- Their chess analogy: RL is playing games and only learning whether you won. Off-policy distillation is watching a grandmaster play from positions you'll never reach. OPD is a chess engine grading every one of your own moves.

### On-policy distillation (OPD)

Source: [On-Policy Distillation (Thinking Machines)](https://thinkingmachines.ai/blog/on-policy-distillation/). Earlier versions: GKD ([Agarwal et al., arXiv 2306.13649](https://arxiv.org/abs/2306.13649)), MiniLLM ([Gu et al., arXiv 2306.08543](https://arxiv.org/abs/2306.08543)) and the Qwen3 report.

- **Recipe: run the RL loop, but take the reward from a teacher's log-probs.**
  1. Sample rollouts from the student and keep the student's log-probs, as RL already does.
  2. Run the teacher once over the student's tokens (a prefill, no generation) to get $`\log \pi_{\mathrm{teacher}}(y_t \mid x, y_{<t})`$ at every position.
  3. Set the per-token advantage to $`A_t = \log \pi_{\mathrm{teacher}}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})`$, the negative of a one-sample estimate of the per-token reverse KL.
  4. Train with the usual importance-sampling policy-gradient loss. The discount is 0, so each token only answers for itself, not for the tokens after it.
  - It's a one-line change to KL-regularized RL. The $`k_1`$ KL penalty is already $`\log \pi_\theta - \log \pi_{\mathrm{ref}}`$ per token ([PPO for LLMs](../rl/notes.md#ppo-for-llms-the-rlhf-recipe)): swap $`\pi_{\mathrm{ref}}`$ for the teacher and drop the task reward.
- **Why reverse KL**, $`D_{KL}(\pi_\theta \,\|\, \pi_{\mathrm{teacher}})`$ on the student's own samples:
  - Mode-seeking: the student commits to the teacher's behavior instead of spreading mass over several mediocre ones.
  - "Unhackable": low reverse KL always means behavior the teacher finds likely, unlike a learned reward model.
  - No need to finish a rollout to score it, so shorter or partial rollouts work.
- **The student needs the teacher's tokens in its support first.** OPD is applied after SFT or mid-training: forward KL (SFT) adds support for new tokens, then reverse KL mode-seeks within it.

### G-OPD: OPD is KL-regularized RL

Source: [Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation (arXiv 2602.12125)](https://arxiv.org/abs/2602.12125). Notation: teacher $`\pi^*`$, student $`\pi_\theta`$, and any reference model $`\pi_{\mathrm{ref}}`$.

- **Derivation.** Add and subtract $`\log \pi_{\mathrm{ref}}`$ inside the OPD objective: <div align="center">
  $`\displaystyle \min_\theta D_{KL}(\pi_\theta \,\|\, \pi^*) \;=\; \max_\theta\; \mathbb{E}_{y \sim \pi_\theta}\!\left[\log \frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}\right] - D_{KL}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})`$ </div>
  - **OPD is KL-regularized RL with reward $`\log(\pi^*/\pi_{\mathrm{ref}})`$ and KL coefficient $`\beta = 1`$, for any choice of $`\pi_{\mathrm{ref}}`$.**
  - The reward has the form of DPO's implicit reward $`\beta \log(\pi/\pi_{\mathrm{ref}})`$ ([DPO](#direct-preference-optimization-dpo)). If the teacher was trained with RL starting from $`\pi_{\mathrm{ref}}`$, it is (up to a per-prompt constant) the reward the teacher was optimizing.
- **Generalize with a reward weight $`\lambda`$**, which plays the role of $`1/\beta`$: maximize $`\mathbb{E}_{y \sim \pi_\theta}[\lambda \log(\pi^*/\pi_{\mathrm{ref}})] - D_{KL}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})`$. **The optimal student's log-probs interpolate or extrapolate the teacher's and the reference's** (up to normalization): <div align="center">
  $`\displaystyle \log \pi_\theta(y \mid x) = \lambda \log \pi^*(y \mid x) + (1 - \lambda) \log \pi_{\mathrm{ref}}(y \mid x) = \log \pi^*(y \mid x) + (\lambda - 1)\big(\log \pi^*(y \mid x) - \log \pi_{\mathrm{ref}}(y \mid x)\big)`$ </div>
  - $`\lambda < 1`$ interpolates between the reference and the teacher: accuracy and response length land in between.
  - $`\lambda > 1`$ extrapolates past the teacher, further in the direction RL moved it away from $`\pi_{\mathrm{ref}}`$. They call this **ExOPD**.
  - The per-token advantage becomes $`A_t = \lambda \log \frac{\pi^*(y_t)}{\pi_{\mathrm{ref}}(y_t)} - \log \frac{\pi_\theta(y_t)}{\pi_{\mathrm{ref}}(y_t)}`$, which is plain OPD at $`\lambda = 1`$.
- **Results.** The student is Qwen3-4B-Non-Thinking, and the teachers are GRPO-trained math and code versions of the same model.
  - $`\lambda = 1`$ recovers the teacher. $`\lambda = 1.25`$ beats it: math average 48.0 vs the teacher's 46.0, while 100 more RL steps on the teacher only reach 46.9.
  - $`\lambda = 1.5`$ becomes unstable, which they attribute to the student hacking the implicit reward on tokens with spuriously large log-ratios. Response length grows with $`\lambda`$.
  - Merging the math and code teachers into one student: ExOPD gets a math average of 47.7 (teacher: 46.0) and a code average of 62.0.
    - Training-free weight extrapolation (ExPO: average the teachers' weights, then extrapolate away from the student's) comes close on math (45.0) and has the best code average of any method (62.6).
- **Reward correction for a larger teacher.** With the student's base as $`\pi_{\mathrm{ref}}`$, the reward $`\log(\pi^*/\pi^{\mathrm{student}}_{\mathrm{base}})`$ mixes "what RL taught the teacher" with "big model vs small model".
  - If you have the teacher's pre-RL checkpoint, use it as $`\pi_{\mathrm{ref}}`$, so the reward is exactly the teacher's own implicit RL reward. It helped, at the cost of a forward pass through another large model.
  - $`\pi_{\mathrm{ref}}`$ only matters when $`\lambda \neq 1`$: the objective can be rewritten as $`\mathbb{E}_{y \sim \pi_\theta}[(\lambda - 1)\log(\pi^*/\pi_{\mathrm{ref}})] - D_{KL}(\pi_\theta \,\|\, \pi^*)`$.

### Merging domain experts (MOPD)

Source: [MOPD: Multi-Teacher On-Policy Distillation (arXiv 2606.30406)](https://arxiv.org/abs/2606.30406), first used in the [MiMo-V2-Flash report](https://arxiv.org/abs/2601.02780) (Xiaomi).

- **Pipeline.**
  1. General SFT on a broad corpus gives one shared checkpoint.
  2. From that checkpoint, run RL on each domain separately and in parallel, each with its own recipe (verifier RL for math, sandboxed agent RL for software engineering, ...).
  3. Initialize the student from the SFT checkpoint. For each prompt, the student samples a rollout, the rollout goes to that domain's teacher for a prefill, and the student minimizes per-token reverse KL to that teacher. This is the OPD advantage, clipped to $`\pm A_{\max}`$.
- **Why not the alternatives.** Setup: Qwen3-30B-A3B on math, instruction following (IF) and software engineering (SWE). Each domain's score is normalized so 0 = the SFT student and 1 = that domain's RL teacher.
  - Mix-RL (one joint RL run on every domain's prompts): domains interfere, 0.882.
  - Cascade RL (one domain after another): earlier domains decay, e.g. math dropped during the later SWE stage, 0.775.
  - SFT on the teachers' rollouts: uneven, closing only 65% of the gap on SWE, 0.824.
  - **Weight merging, with no training at all, is a strong baseline.** Task arithmetic (add each teacher's weight change from the SFT checkpoint, scaled) reaches 0.857, beating cascade RL and SFT on rollouts. It's uneven though: it matches the IF teacher but closes only 73% of the gap on math.
    - Plain weight averaging fails (0.328), about what you'd get if each domain kept only 1/3 of its RL update.
  - MOPD: 0.937, with every domain between 0.91 and 0.95. It also reached teacher-level IF in ~25K samples, where Mix-RL needed 150–180K.
- **Same-origin teachers matter.** Swapping the math teacher for Qwen3-235B-A22B, a much stronger model that didn't start from the student, made the student's math *worse*.
  - The initial per-token KL was ~5× higher (0.19 vs 0.04). With the sampled-token loss, entropy collapsed (0.30 → 0.21) as the student's rollouts landed in the teacher's low-probability region and got mostly punished. With top-k distillation, training diverged.
  - Same lesson as the support point in OPD: **OPD is best when the student's samples already land in the teacher's high-probability region.**
- **Implementation notes.**
  - Top-k distillation over the teacher's top 64 tokens performed about the same as the sampled-token loss (0.909 vs 0.937). It needs an extra $`\pi_{\mathrm{teacher}}(v) - \pi_\theta(v)`$ term per token $`v`$ so the truncated loss is still minimized at $`\pi_\theta = \pi_{\mathrm{teacher}}`$.
  - Each teacher runs as a separate prefill service, called like a reward model as soon as a rollout finishes. The prefill overlaps with sampling the other sequences, so the teachers add almost no wall-clock time.
  - A second round (re-run each domain's RL from the merged student, then merge again) improved 0.937 → 0.986.
- **Organizational upside.** Each domain team iterates on its own rewards, environments and hyperparameters, and a restart only affects that domain's teacher.

### On-policy self-distillation (OPSD)

Source: [Self-Distilled Reasoner (arXiv 2601.18734)](https://arxiv.org/abs/2601.18734). Critique: [The bias of on-policy self-distillation (Baseten Labs)](https://labs.baseten.co/articles/the-bias-of-on-policy-self-distillation).

- **Mechanics: the teacher is the same model with a different context.**
  - Student context: `Problem: {x} Answer:`. The student samples a rollout $`\hat y`$.
  - Teacher context: `Problem: {x} Here is a reference solution: {y*} After understanding the reference solution, please try to solve this problem using your own approach below: Answer:`, followed by the student's $`\hat y`$. One forward pass gives the teacher's next-token distribution at every position of $`\hat y`$; the teacher never generates.
  - The loss is a per-token divergence between the two distributions, with gradients only through the student. The original version used a full-vocabulary Jensen–Shannon divergence. A sampled-token reverse-KL advantage, as in OPD, did slightly worse.
  - The teacher is frozen at the initial weights, which they found more stable.
  - Claim: 4–8× more token-efficient than GRPO, with 1 rollout of 2K tokens per problem vs GRPO's 8 of 16K.
  - Later versions added per-token clipping, because style tokens ("wait", "alright") carried more KL than math tokens.
- **Why it doesn't work (Baseten).** The hinted teacher already knows the answer, so it never needs to check, backtrack or hedge.
  - Its disagreements with the student are about wording, not math. In a correct rollout it downweights "But", "Wait" and "Hmm", and the largest disagreement in their example was writing "24 − 2*3" instead of "24 − 6".
  - Using *another problem's* solution as the hint works as well or better (two Qwen3-8B studies), so the gain comes from the structure of a worked solution, not from the answer.
  - It hurts models that already reason well: on five thinking models, OPSD pushed accuracy below the base model.
  - **OPSD's per-token signal is dense but biased**, whereas RL's reward is sparse but aimed at the right thing. nrehiew makes the same point: the signal behaves like a biased RLHF reward model, which is why OPSD needed clipping.
  - Baseten's verdict: it's useful for distilling context you want always on (a system prompt, a constitution), not as a general RL replacement.

## Reinforcement Learning with Human Feedback (RLHF)

- In pretraining, it is hard to incorporate additional (human) preferences. RLHF adds them in 4 steps:
  1. Pretrain a language model (LM).
  2. Fine-tune the LM on human responses, so it follows instructions.
  3. Train a reward model $`r(x, y)`$ on human preferences. It can be any model.
     - Data: give LMs prompts $`x`$, gather responses $`y`$, and have humans rank them.
     - The loss is based on $`P(y_1 > y_2 \mid x) = \sigma(r(x, y_1) - r(x, y_2))`$, the probability that $`y_1`$ is preferred over $`y_2`$.
     - Why do we need this? Ideally, a human would score every $`y \mid x`$ in the next step, but that's prohibitively expensive.
  4. Fine-tune the LM with RL against the reward model. The details are in [PPO for LLMs](../rl/notes.md#ppo-for-llms-the-rlhf-recipe).
- ![rlhf.png](images/rlhf.png)[Source](https://huggingface.co/blog/rlhf)

## Direct Preference Optimization (DPO)

- Similar to RLHF, but we skip training a separate reward model
  - ![dpo.png](images/dpo.png)[Source](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/04_preference-tuning-with-dpo/dpo-from-scratch.ipynb)
- Loss is based on $`P(y_1 > y_2 \mid x) = \sigma\left(\beta\left(\log\frac{\pi_\theta(y_1\mid x)}{\pi_{\mathrm{ref}}(y_1\mid x)} - \log\frac{\pi_\theta(y_2\mid x)}{\pi_{\mathrm{ref}}(y_2\mid x)}\right)\right)`$, with $`\pi_\theta`$ the policy being trained and $`\pi_{\mathrm{ref}}`$ the frozen reference
  - $`\beta`$ is the KL-penalty coefficient inherited from the RLHF objective. Higher $`\beta`$ tethers the policy more strongly to the reference, so it moves *less* in response to rankings; lower $`\beta`$ lets preferences dominate (the overfitting direction).
  - Subbing this in, new loss function is then no longer dependent on $`r`$: <div align="center">
    $`\displaystyle \mathcal{L}_{\mathrm{DPO}}\left(\pi_\theta ; \pi_{\mathrm{ref}}\right)=-\mathbb{E}_{\left(x, y_1, y_2\right) \sim \mathcal{D}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta\left(y_1 \mid x\right)}{\pi_{\mathrm{ref}}\left(y_1 \mid x\right)}-\beta \log \frac{\pi_\theta\left(y_2 \mid x\right)}{\pi_{\mathrm{ref}}\left(y_2 \mid x\right)}\right)\right]`$ </div>
- The simplicity of not needing a reward model comes at the cost of DPO being more prone to overfitting to preferences and ending up generating nonsense.
  - While the loss above does have some flavor of minimizing the divergence between $`\pi_\theta`$ and $`\pi_{\mathrm{ref}}`$, we find that this KL-regularization is actually insignificant when preferences are very strong, which is exacerbated by our finite data regime (Section 4.2 of [$`\Psi`$PO paper](https://arxiv.org/pdf/2310.12036))
    - The paper argues that the reward model is useful as a regularizer because it underfits preferences, preventing this problem. 
- **Length-normalized DPO** (Tülu 3): divide each log-ratio by its response length, i.e. replace $`\beta`$ with $`\beta/|y_1|`$ and $`\beta/|y_2|`$. This counters the length bias in human and model preferences.
  - In their sweep, it was the only variant that beat the SFT starting point (57.3 vs 55.7). Vanilla DPO got 55.2, the best PPO run 55.5, and the best SimPO run 52.9.
  - Training for 3 epochs instead of 1 dropped it to 53.4, consistent with the overfitting point above.
  - They use $`\beta = 5`$ instead of the usual 0.1. My guess is that the per-token log-ratios are much smaller than whole-sequence ones, so $`\beta`$ has to grow to compensate.
- **Tülu 3 anecdotes**:
  - Unique prompts matter, extra pairs per prompt don't: 383K pairs built from the same 64K prompts perform about the same as 64K pairs.
  - Adding on-policy pairs (completions sampled from the model being trained) improves DPO, in line with [RL's Razor](#why-on-policy-training-forgets-less-rls-razor).
  - PPO was slightly worse than DPO without extra tuning, and took ~28 hours on 2 nodes vs ~4 hours on 1 node for DPO.

## Reward Modeling and Reward Hacking

- See [Evals and Reward Models](../evals/llm_evals.md): where reward signals come from, outcome vs process reward models, generative verifiers (DeepSeekMath-V2's verifier and meta-verifier), rubric verifiers for agents, reward design, and reward hacking.

## Inference-time scaling 

Motivation:

- A transformer's depth per forward pass is fixed, so a single pass caps how many sequential steps a computation can take (formally, fixed-depth transformers are constant-depth circuits, [Merrill & Sabharwal, arXiv 2207.00729](https://arxiv.org/abs/2207.00729)).
- Generating more tokens extends the serial computation graph: each thinking token is another forward pass whose intermediate result gets cached and can be attended to.
- Chain-of-thought (CoT) provably lifts this cap: [Li et al., "CoT Empowers Transformers to Solve Inherently Serial Problems" (arXiv 2402.12875)](https://arxiv.org/abs/2402.12875), [Merrill & Sabharwal (arXiv 2310.07923)](https://arxiv.org/abs/2310.07923).
- Looped/latent-reasoning architectures get the same serial depth by reusing weights instead of generating tokens, see [LLM Architectures](../architecture/llm_architectures.md).

3 methods. Source: [Raschka — The State of LLM Reasoning Model Inference-Time Scaling](https://magazine.sebastianraschka.com/p/state-of-llm-reasoning-and-inference-scaling)

- Explain step by step (chain-of-thought prompting)
- Majority voting (self-consistency)
- Verification and sequential revision
  - Best-of-N with a trained verifier beats majority voting, and the gap grows with $`N`$ (78% vs 70% on MATH at $`N`$ = 1860 with a [process reward model](../evals/llm_evals.md#outcome-vs-process-reward-models))
  - In the revision setup, a logprob scorer can be used just to determine whether the revised answer is better
- ![raschka_inference_scaling_3methods.png](images/raschka_inference_scaling_3methods.png)[Source](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch04/01_main-chapter-code/ch04_main.ipynb)
- The same survey (14 post-R1 papers) splits methods along a **sequential vs parallel** axis:
  - Sequential (one completion, made longer/better): CoT, "wait" tokens (s1), thought-switching penalty (discourage premature path changes), self-backtracking, latent reasoning (recurrent hidden iterations instead of visible tokens)
  - Parallel (many completions, aggregated): majority voting, beam-search variants, test-time preference optimization (reward model critiques/compares responses)
- Takeaways:
  - No single technique wins across tasks.
  - A small model + heavy inference scaling can match a bigger model (whether that's cheaper depends on query volume).
  - Provider "thinking on demand" toggles are likely dialed-back inference scaling rather than different models.

## Controlling reasoning effort

Source: [Raschka — Controlling Reasoning Effort in LLMs](https://magazine.sebastianraschka.com/p/controlling-reasoning-effort-in-llms)

- Three levels of control:
  - Prompt-level: effort labels in the system prompt ("Reasoning effort: low/medium/high"), e.g. gpt-oss, GPT-5.x
  - Train-time: SFT on effort-conditioned examples; RL with per-effort length penalties; multi-teacher distillation of effort specialists
  - Inference-time: hard/soft token budgets on the reasoning trace; empty `<think></think>` to toggle thinking off
- Named recipes:
  - DeepSeek V4: train separate effort specialists (non-think / think-high / think-max, each with its own context window and length penalty), then distill into one model
  - Nemotron 3 Ultra: learned modes + inference-time hard budgets. It trains on randomly truncated traces so truncation is in-distribution
  - Kimi K2.5: alternate budgeted and unconstrained RL phases (~25–30% token reduction)
  - Qwen3: "Thinking Mode Fusion", an SFT stage mixing thinking and non-thinking examples
  - Inkling: continuous effort conditioning (0.0–1.0) adjusting token penalties during RL
- Trade-off: more effort means more tokens and more cost, with diminishing returns at the top settings. A small model at high effort can match a big model at low effort.
- Automatic effort selection is still an open problem; manual control via the system prompt remains standard.
