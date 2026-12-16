# Evals and Reward Models

This note is mainly about post-training: measuring a finished model, and building the rewards that train it. It opens with a short section on pretraining evals.

Primary sources: [Raschka — LLM evaluation: 4 approaches](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches), [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050), [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570), [The Art of Building Verifiers for Computer Use Agents](https://arxiv.org/abs/2604.06240) and the [Composer 2 Technical Report](https://arxiv.org/abs/2603.24477).

Related notes: how a reward enters the RL update (advantages, KL penalty, importance sampling) is in [RL notes](../rl/notes.md). Using a verifier at inference (best-of-N, majority voting) is in [Post-Training §Inference-time scaling](../post_training/notes.md#inference-time-scaling). The RLHF pipeline that trains a reward model from preference pairs is in [Post-Training §RLHF](../post_training/notes.md#reinforcement-learning-with-human-feedback-rlhf).

## Pretraining evals

Sources: [Perplexity and Intelligence](https://openai.com/index/perplexity-and-intelligence/) (Jakub Pachocki, OpenAI), [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier) (Jared Kaplan, Anthropic). A base model mid-pretraining can't follow instructions yet, and the main metric is loss.

- **Held-out loss / perplexity.** Per-token cross-entropy on text the model never trained on. Perplexity is $`e^{\text{loss}}`$ (see [Information Theory](../../fundamentals/classical/02_probability_and_info_theory/notes.md#information-theory)), and "log-perplexity" is just the loss.
  - The held-out set must not leak into training: decontaminate the training data against it, e.g. drop documents that share long n-grams with it.
  - Imperfect: Loss doesn't see RL. GPT-4o and o1 share a loss of ≈ 0.904 and o3 is at 0.902, yet on Anthropic's internal version of the [Epoch Capabilities Index](https://epoch.ai/eci?view=graph&tab=release-date) (ECI, many benchmarks combined into one score) they score 127, 142.5 and 149. GPT-4.5 has the lowest loss (≈ 0.876) but scores 137.
- **Loss is a lower bound on capability.** Low loss on unseen data proves the model is at least that good a predictor. High loss may mean a weak model, or just that the eval data or the objective was neglected. Measured loss can rise without the final model getting worse when:
  - the learning rate is brought down differently at the end of training;
  - the model also trains on auxiliary or non-cross-entropy objectives (e.g. text diffusion);
  - the eval data is formatted differently from what the model expects.
  - So only compare losses taken at the same point in the schedule, on the same data format.
- **Bits per byte (BPB).** Per-token loss depends on the tokenizer: one that packs more text into each token has fewer but harder tokens. Normalizing by bytes of text instead, $`\text{BPB} = \sum_t \ell_t / (\ln 2 \cdot \text{bytes})`$ with $`\ell_t`$ the per-token loss in nats, makes models with different tokenizers comparable.
- **Few-shot benchmarks, scored by likelihood.** Base models take multiple-choice benchmarks (MMLU, HellaSwag, ARC) by comparing the probability of each answer, so no instruction following is needed.
  - Small models can't yet map answers to letters, so they're scored on the answer text itself ("cloze" form).
  - For small ablation runs, track a continuous metric such as the probability of the correct answer. Accuracy is all-or-nothing, so it can sit flat and then jump, which looks like sudden emergence while the underlying probability improved smoothly ([Schaeffer et al.](https://arxiv.org/abs/2304.15004)).
- **A short fine-tune.** A small amount of supervised fine-tuning (SFT) or RL measures what a base model can actually do, before the full RL run. Evaluators can use the same trick to get the best loss a model can reach, so a strong model can't hide behind a bad-looking number.

The rest of this document will focus on post-training.

## The four approaches

Source: Raschka. All four approaches score a model's outputs. Two questions: is there an answer key, and what is the judge?

- Multiple choice (e.g. MMLU): pick from given options, scored against the key, often by comparing the model's probability for each option. Cheap and contamination-prone, and it measures recognition, not generation.
- Verifiers: a program checks the output against a reference answer or by running it (math answers, unit tests). They are the reward in RLVR, RL with verifiable rewards (see [RL notes](../rl/notes.md#setup)).
- Human preference (head-to-head): people/models compare outputs and pick the better one; there's no answer key.
  - LMArena: users submit prompts, two anonymous models answer, and the votes become an Elo-style leaderboard.
  - [GDPval](https://arxiv.org/abs/2510.04374): occupation experts blindly compare a model's deliverable with a human expert's for the same fixed task. The score is how often the model wins or ties against the expert.
- LLM judges: a model's assessment determines the reward, with no answer key. Cheap and scalable, but judge bias and calibration matter, and as a reward the same bias becomes an exploit (e.g. judges favoring longer answers).

## Building verifiers and reward models

### Outcome vs process reward models

Source: [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (Lightman et al., OpenAI, 2023). A fixed generator (GPT-4 fine-tuned to write one reasoning step per line) samples solutions to MATH (competition math) problems, and each reward model is scored by **best-of-N**: rank $`N`$ samples, keep the top one, check its final answer.

- Two ways to label the reward model's training data:
  - *Outcome-supervised (ORM)*: label each solution correct/incorrect by checking its final answer.
  - *Process-supervised (PRM)*: humans label each step positive, negative or neutral. The PRM predicts the label as a single token after each step, so it trains like a normal LM and one forward pass scores every step.
  - A solution's PRM score is the product of its per-step P(correct), i.e. P(every step is correct), with neutral counted as correct. Taking the min instead, or counting neutral as wrong, moves accuracy by less than 1 point.
- **Labels stop at the first wrong step.** This keeps the comparison fair: on a correct solution both say "every step is fine"; on a wrong one both say "there's a mistake", and the PRM is also told where. Labeling costs about the same, since without a checkable final answer, grading a solution *is* finding its first mistake.
- **Results** (best-of-1860 on 500 held-out MATH test problems): PRM 78.2%, ORM 72.4%, majority voting 69.6%.
- **Why the PRM wins: credit assignment.** On hard problems almost every sample is wrong somewhere, so "this solution is wrong" says little. But perhaps this is just a statement on sample efficiency.
- **ORM false positives.** A final-answer check labels a right answer reached by wrong reasoning as correct, which teaches the ORM to accept bad reasoning.

### Generative verifiers and meta-verifiers: DeepSeekMath-V2

Sources: [DeepSeekMath-V2 (arXiv 2511.22570)](https://arxiv.org/abs/2511.22570), [Raschka's DeepSeek technical deep-dive](https://magazine.sebastianraschka.com/p/technical-deepseek). For proofs, DeepSeek builds three models, all trained with [GRPO](../rl/notes.md#grpo): a proof generator, a verifier, and a meta-verifier.

- **Verifier: an LLM that writes an analysis, then a score.**
  - Rubric:
    - 1 = complete and rigorous;
    - 0.5 = sound overall logic with minor errors or omitted details;
    - 0 = fatal errors, critical gaps, or doesn't address the problem.
  - Output: a summary of the issues found, then the score, in a fixed template.
  - Cold-start data: 17.5K proof problems crawled from Art of Problem Solving (olympiads, team selection tests). A variant of DeepSeek-V3.2-Exp-Thinking writes candidate proofs, and math experts score a sample of them 0 / 0.5 / 1.
  - Reward: $`R_{\mathrm{format}} \cdot R_{\mathrm{score}}`$.
    - $`R_{\mathrm{format}} \in \{0, 1\}`$ checks the template, and
    - $`R_{\mathrm{score}} = 1 - |s' - s|`$ for predicted score $`s'`$ and expert score $`s`$.
  - **The weakness.** On a flawed proof, the verifier earns full reward by naming the right score while hallucinating issues that don't exist.
- **Meta-verifier: grade the critique, not the proof.**
  - Its rubric asks: do the flagged issues actually exist, and do they justify the score under the verifier's rubric?
  - Data: experts score verifier analyses 0 / 0.5 / 1 for quality. The meta-verifier is trained on these with the same format × score-accuracy reward.
  - The verifier is then retrained with $`R_{\mathrm{format}} \cdot R_{\mathrm{score}} \cdot R_{\mathrm{meta}}`$, where $`R_{\mathrm{meta}}`$ is the meta-verifier's quality score. It trains on both datasets, so one model ends up doing verification and meta-verification.
  - Result: the meta-verifier's average rating of the verifier's analyses rose from 0.85 to 0.96, with score accuracy unchanged. **The meta-verifier fixes the reasoning behind the score, not the score.**
- **Proof generator.**
  - Base reward: the verifier's score of the proof.
  - Interestingly, when asked to write a proof and grade it, the generator called its proofs correct even when the verifier easily found flaws.
- **Training alternates.** Each iteration trains the verifier, then initializes the generator from the verifier and trains generation. From the second iteration on, the verifier starts from a checkpoint that merges both skills (rejection fine-tuning on both tasks).
- **Harder training data, and human involvement.** As the generator improves, its proofs get harder to verify, and those are exactly the cases the verifier needs to learn from. Hand-labeling gets slower as the errors get subtler.
  - The automatic labeler, for each proof:
    1. Run $`n`$ independent verifier analyses.
    2. For each analysis that reports issues (score 0 or 0.5), run $`m`$ meta-verifications. The analysis is *valid* if most of them confirm its issues.
    3. Take the analyses that give the lowest score. If at least $`k`$ of them are valid, label the proof with that score.
    4. If no analysis found a valid issue, label the proof 1.
    5. Otherwise (issues were flagged but too few hold up), the label is uncertain: **discard the proof or send it to human experts.**
  - So humans only see proofs where the verifier and meta-verifier can't settle the answer, i.e. where the current verifier is least reliable. Same idea as active learning: spend human labels where the model is unsure.
- The verifier was used for inference-time scaling (generate multiple proofs then verify).

### Rubric verifiers for agents

An agent's output is a trajectory (many actions, tool calls, screenshots) with no single answer to check, so the judge writes a rubric for the task and scores the trajectory against it.

- **Fixed-context judge.** The trajectory is serialized and passed in a uniform format to the judge.
- **Agentic judge ([Kimi K3, arXiv 2607.24653](https://arxiv.org/abs/2607.24653)).** For non-verifiable general tasks the judge is itself an agent: it can inspect or interact with the product rather than judge text alone. Read the outcome/product → generate a rubric → score each candidate against it → record scores in a scorepad.
- **Universal Verifier** (Source: [The Art of Building Verifiers for Computer Use Agents, arXiv 2604.06240](https://arxiv.org/abs/2604.06240), Microsoft Research). A verifier for computer-use agents (CUAs), which operate a browser or desktop through screenshots and clicks. It returns three things:
  - a process score (a 0–1 rubric score);
  - an outcome label (success / failure);
  - a diagnosis of where the trajectory failed.
  - Why process and outcome are separate is a reward-design question, covered in [Process vs outcome](#process-vs-outcome-controllable-vs-uncontrollable).
- **Rubric aggregation.** We can take the mean, the min, etc.
- **Variance.** Run the scoring several times; take the median process score and the majority-vote outcome.

## What to score: reward and rubric design

### Where the signal comes from

- RLHF uses human labels to generate preferences and model rewards.
- [RLAIF](../../fundamentals/dl/23_safety/03_alignment.md) uses AI to generate preferences and model rewards.
- DeepSeek R1 uses rule-based rewards (accuracy and formatting) for reasoning data.
- [GLM-5](https://arxiv.org/pdf/2602.15763) uses a **hybrid reward system** to limit [reward hacking](#reward-hacking): three signal types with complementary failure modes:
  - Rule-based rewards: precise and interpretable, but limited to aspects expressible as deterministic rules
  - Outcome reward models (ORMs): low-variance, training-efficient, but most susceptible to hacking ("the policy exploits superficial patterns rather than genuinely improving core capability")
  - Generative reward models (GRMs): an LM produces scalar/structured evaluations — more robust to exploitation, but higher variance
  - Blending the three balances precision, efficiency, and robustness

### Rubric design

- **Write a separate rubric for each behavior that tests miss.** [Composer 2](https://arxiv.org/abs/2603.24477), Cursor's coding agent, chooses these beyond functional correctness:
  - *Intent*: how the model handles ambiguous prompts.
  - *Instruction following*: how well the model follows system prompts, user prompts, rules and skills.
  - *Interruption*: how well the model handles mid-rollout interruptions and user feedback.
  - *Eager editing*: how the model responds to questions where it should avoid editing code.
  - *Code quality*: the quality of both code and comments.
- **Unsolicited side-effects** (Universal Verifier). These are actions nobody asked for that leave lasting changes: adding extra items to a cart, buying a warranty with the product, signing up for a service.
- Rubrics should ideally try to be independent, although in personal experience, for multi-step tasks, conditional rubrics do seem unavoidable.

### Process vs outcome, controllable vs uncontrollable

Source: the Universal Verifier ([above](#rubric-verifiers-for-agents)). Agent tasks can fail because of the environment, not the agent.

- **Two labels per trajectory.**
  - *Process*: did the agent execute well, given what the environment allowed? (the rubric score)
  - *Outcome*: would a reasonable user consider the task done? (binary)
  - Illustrative example: the environment blocks an agent that did everything right and reported it clearly (CAPTCHA, login wall, out of stock). That's full process credit but an outcome failure.
- **Controllable vs uncontrollable.** Each rubric criterion spells out which failures are the agent's fault.
  - Uncontrollable, no process penalty: CAPTCHAs and login walls, the product or business no longer exists, sold out or no availability, no search results match.
  - Controllable, penalized: wrong product, place or person; reasoning errors; hallucinated success or facts; giving up after one try; skipping filters or required steps.

## Reward hacking

- The policy exploits the reward signal instead of improving the capability it proxies. In agentic RL this extends to _environment-level_ exploits: hardcoding expected test outputs, tool-call hacking (satisfying procedural checks without using tool outputs), sandbox edge cases.
- **Verifier false positives are the attack surface.** A policy learns to exploit whatever the scorer wrongly passes. Let's Verify's ORM gets *worse* on easy problems as $`N`$ grows, and the Universal Verifier paper found that existing web-agent benchmark judges pass over 20% of failed trajectories.
- **Honest reward hacks.** Suppose there are 2 valid ways of solving a problem, the current verifier accepts both, but we want to improve the model's ability to do the first method. Then we need to make this preference explicit in the task. Changing the verifier without doing so hurts the training signal.
- **Judges favor length.** Verbosity is the classic GRM exploit (judges drift toward longer outputs), so Kimi K3's [agentic judge](#rubric-verifiers-for-agents) adds budget-based verbosity control: exceed $`\sigma \cdot \ell_0`$ (a cold-start-estimated verbosity budget × multiplier) and the candidate automatically loses the comparison.
- **Trained verifiers can be hacked too.** [DeepSeekMath-V2](#generative-verifiers-and-meta-verifiers-deepseekmath-v2)'s verifier could earn full reward with the correct score while hallucinating issues, so a meta-verifier checks its critiques.
- **Watch for emergent behaviors** (Composer 2). During RL they monitor the model and add a behavior reward when something bad emerges.