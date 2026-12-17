# Training Recipes: Stages and Data

How a frontier open-weight LLM gets trained as of late 2026, stage by stage, from the tech reports of DeepSeek, Qwen, Kimi (Moonshot), GLM (Zhipu), MiniMax, Reflection, Thinking Machines, AI2 and NVIDIA ([Sources](#sources)).

See also:
- [Pretraining Data](pretraining_data.md): the curation pipeline (extraction, dedup, quality classifiers, rephrasing, mixtures).
- [Post-Training](../post_training/notes.md): SFT, DPO and distillation mechanics.
- [RL notes](../rl/notes.md): the algorithms.
- [Evals and Reward Models](../evals/llm_evals.md): verifiers, GRMs, reward hacking.
- [Scaling](../optimization/scaling.md): how many tokens, and repetition.
- [architecture/](../architecture/README.md): what the models look like.

## The recipe

Shares are published examples, by training tokens unless marked otherwise.

| Stage | What it's for | Data mixture | How much | Context |
|---|---|---|---|---|
| [1. Pretraining](#1-pretraining) | Knowledge and base skills | OLMo 3: ~76% web, 14% academic documents, 7% code, 3% math and other. Code-focused: DeepSeek-Coder-V2 at 60% code, 10% math, 30% text. | 20–45T tokens | 4K–64K |
| [2. Midtraining](#2-midtraining) | Strengthen target skills | Repo-level code, worked problems, QA, agent traces, some broad data. Beam: 45% coding, 30% STEM, 15% general knowledge, 10% pretraining replay. | 0.1–5T tokens | 32K–200K |
| [3. Long context](#3-long-context-extension) | 128K–1M token windows | Long documents and tasks that need the long input, plus shorter data. OLMo 3: 34% long, 66% short replay. | 30B–1T tokens | up to 1M |
| [4. Multimodal](#4-multimodal) | Perception and visual tasks | Image–text documents, captions, OCR, visual QA, video, GUI screenshots and action traces. DeepSeek-V4.1: 12.5% multimodal. | ~10–15% of pretraining tokens | — |
| [5. SFT / cold start](#5-sft-and-cold-start) | Response and action formats | Demonstrations for chat, instruction following, code, math, tool use and safety. Beam's alignment teacher: ~56% agentic, 25% multi-turn chat, 10% user-agent collaboration, 9% long-context QA. | thousands to ~20M examples | 32K–1M |
| [6. RL](#6-rl) | Performance on target workloads | Tasks with reliable graders. Inkling 2 Small rollouts: ~39% coding, 17% tool use and agents, 14% vision, 9% office work, the rest STEM, web, search, chat and safety. | 4K–1M tasks, 10–100M rollouts | 64K–1M |
| [7. Consolidation](#7-consolidation-specialists-into-one-model) | One model from many specialists | Student rollouts scored by domain teachers | 2–40+ teachers | up to 256K |

Sources: [OLMo 3, Table 4 and §3.6](https://arxiv.org/html/2512.13961) · [DeepSeek-Coder-V2, §2](https://arxiv.org/html/2406.11931) · [Beam, §3.5 and Table 8](https://arxiv.org/html/2611.26358) · [DeepSeek-V4.1, pretraining data](https://arxiv.org/html/2609.19969) · [Qwen3-VL, §3.2](https://arxiv.org/html/2511.21631) · [Inkling 2 Small, RL task mix](https://thinkingmachines.ai/news/inkling-2-small/)

What has changed over time:
1. **Stage boundaries are dissolving.** Long context, reasoning traces and agent trajectories moved from post-training back into pretraining and midtraining.
2. **Vision is mixed in from the first step** at a small, constant share.
3. **Post-training became environment scaling.** DeepSeek V4.1 and Qwen3.5 credit their gains to more, harder and better-verified environments.
4. **Specialists, then on-policy distillation** replaced the single mixed RL run at most labs.
5. **Labs split on synthetic pretraining text.** Kimi, Qwen and NVIDIA rephrase large parts of their corpora; DeepSeek, GLM and MiniMax keep it out.

## 1. Pretraining

### What to do

- **Filtered web is often the largest source, plus code, math/STEM and PDFs.** See the [curation pipeline](pretraining_data.md). Labs define categories differently.
  - Beam 1.0: web 40%, code 35.5%, STEM 23.9%.
  - Nemotron 3 Ultra: filtered and synthetic web is ~49% of phase 1 and 38% of phase 2.
- **Provenance**: Common Crawl with in-house HTML extraction, GitHub, PDFs through an in-house OCR model, licensed books and papers, and synthetic rewrites from an earlier model.
- **How much: 20–45T tokens.** Nemotron 3 Ultra 20T, Beam 23.8T, MiniMax M2 29.2T, Qwen3 36T, DeepSeek V4.1 and Inkling 45T. GLM-5 28.5T including midtraining.
  - **Training longer trades training compute for cheaper serving**: a smaller model trained on more tokens reaches the same quality at lower inference cost. Tokens per *active* parameter range from ~360 (Nemotron 3 Ultra) to 1,600 (Qwen3-235B-A22B). Chinchilla's ~20:1 comes from dense models, so treat these as descriptive ([Scaling §1](../optimization/scaling.md#1-scaling-compute-n-vs-d)).
  - **Token counts include repeats.** Beam has 13.7T unique and 23.8T sampled tokens: code and STEM get over 2 passes, multilingual web less than one. The ~4-epoch limit comes from specific data-constrained experiments ([Pretraining Data §7](pretraining_data.md#7-repetition)).
- **Sequence length: 4K–64K**, moving up as sparse attention spreads. GLM-5 4K, Nemotron 8K, Beam 16K (Beam 2 32K), MiniMax M4 24K, DeepSeek V4.1 64K.
- **Two phases: broad first, higher quality in the decay.** GLM-4.5 upweights code, math and science after general web. Nemotron 3 switches mix at 75–94% of training, timed with the LR decay.
- **LR schedule: unsettled between WSD and cosine.** WSD (warmup–stable–decay) holds a constant LR and decays only at the end; cosine decays throughout.
  - **Kimi K3 found cosine beats WSD once each schedule gets its own hyperparameter search**, since their optimal peak LR and batch size differ a lot. GLM also uses cosine because WSD underfit.
  - MiniMax M4 and Nemotron use WSD. DeepSeek V4.1 is a hybrid: constant to 28T tokens, cosine to 40T, constant to 45T.
- **Batch-size ramps are going away.** DeepSeek V4.1 uses one 100.6M-token batch for all 45T tokens. Qwen3.8 found a ramp ends no better than starting at the target batch size and costs 18.8% more optimizer steps. GLM still ramps from 16M to 64M.
- **Muon** (an optimizer that orthogonalizes each weight matrix's update) is now the default for large matrices at most labs here (Kimi, GLM, DeepSeek V4+, Qwen3.8 and others). See [Muon](../optimization/muon.md).

Sources: [Beam, Table 3](https://arxiv.org/html/2611.26358) · [Nemotron 3 Ultra, pretraining data](https://arxiv.org/html/2606.15007) · [GLM-5, §2](https://arxiv.org/html/2602.15763) · [GLM-4.5, §2.2](https://arxiv.org/html/2508.06471) · [Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448) · [Repetition study](https://arxiv.org/html/2305.16264)

### Deviations

- **Synthetic text: rephrase it in, or filter it out?**
  - For: Kimi K2 compared three ways to use the same knowledge corpus. On SimpleQA at an early checkpoint, **10 different rephrasings, each seen once**, beat raw text repeated for 10 epochs (28.9 vs 23.8), and one rephrasing repeated 10 times landed in between.
  - Kimi now rephrases each corpus at most twice and rewrites math as "learning notes". In Nemotron 3, ~94% of the 2.5T new web tokens are Qwen3-30B rephrasings or translations.
  - Against: DeepSeek V4.1 removes weak-model outputs and machine-translated text as implicit duplication. GLM-5 removes AI-generated text from its math corpus.
- **Qwen: earlier models build the next model's data.** Qwen2.5-VL OCRs PDFs and Qwen2.5 cleans the text, recovering trillions of tokens. Over 30T tokens are labeled by educational value, domain and safety, so the mixture is tuned per document.
- **Beam: split by domain before filtering.** Standard heuristic web filters would have deleted 80–88% of web math, code and STEM (~1.8T tokens), so Beam sorts pages by domain first and filters each with its own rules.
- **Beam 2: code in dependency order.** Files from one project are packed in import-graph order, with pull requests and developer edits added. GLM and Qwen do repo-level code in midtraining instead.
- **Nemotron: post-training-style data inside pretraining.** SFT-style reasoning traces are ~15% of pretraining tokens, up to 29% in Nano's second phase.
- **NVIDIA: checkpoint averaging during stable LR.** Merged checkpoints scored 2–4 points above raw ones, and replacing evaluation anneal runs with merges could save ~16% of the main run's compute. [Nemotron 3 Super, §2.5](https://arxiv.org/html/2604.12374)

## 2. Midtraining

Any deliberate shift to a higher-quality mix after the main pretraining mix, run while the LR decays and tilted toward what post-training will need. Also called "anneal", "cooldown" or "continued pretraining".

### What to do

- **Keep a slice of the pretraining mix** so early knowledge isn't forgotten. OLMo 3 keeps about a third web and PDF text, Beam 10% recall data.
- **Add what post-training will need:**
  - **Repo-level code.** Concatenate a repository's files, and join related issues, PRs and commits into one sequence written as diffs. GLM-4.5 used 500B tokens of this at 32K. GLM-5 has ~10M issue–PR pairs (~160B unique tokens). Qwen3-Coder-Next used ~600B and found it more impactful than file-level data alone.
  - **Synthetic reasoning traces** (web and book questions, solutions from a reasoning model). These also help the *base* model: in OLMo 3, thinking and instruction data raised the base-model average from 48.8 to 50.7 at equal tokens.
  - **Agent trajectories** from many harnesses (the scaffold: tool schema, system prompt, context handling), since Qwen3-Coder-Next found trajectories from one scaffold transfer poorly to others.
- **How much**: OLMo 3 100B tokens; Beam 850B (then 100B at long context); GLM-5 1.55T; Qwen3 ~5T. MiniMax M4's midtraining costs 20% of its pretraining compute.
- **Use plain-text formatting instead of chat special tokens.** In OLMo 3, chat special tokens in midtraining dropped GSM8K from 49.4 to 0; a plain newline template gave 46.0.
- **Pick sources with micro-anneals.** OLMo 3 trains 5B candidate + 5B web tokens and compares against 10B web alone. Beam uses 50% stable mix + 50% candidate. NVIDIA re-runs the last 100B tokens with the new data.

### Deviations

- **Beam: midtraining as preparation for RL.** 90% of its 850B-token first stage (at 32K) is new verifier-checked synthetic data.
  - Seeds are licensed textbooks, papers and contest problems, re-expressed as tasks with checkable answers.
  - Many different open models write the data so that no single model's quirks dominate.
  - Beam resets the optimizer, re-warms the LR to 5% of the pretraining peak, and turns off MoE load balancing so experts can specialize.
- **MiniMax M4: SFT is the last midtraining stage**, at 1M context on a trajectory-heavy mix. Flawed turns are rewritten or masked from the loss instead of discarding the trajectory.
- **Inkling 2 Small: reasoning and agent trajectories in late training.** ~320B tokens of them at 1M context alongside pretraining replay, then ~34B of selected agent trajectories, mostly from earlier models such as Kimi K3. [Inkling 2 Small, training recipe](https://thinkingmachines.ai/news/inkling-2-small/)
- **Inkling 2 Mini: prune, then heal.** Partway through midtraining it cut its experts from 384 to 128, then recovered on 1T tokens distilled from a larger Inkling.
- **Nemotron 3 skips midtraining.** Its second pretraining phase does the job, and reasoning traces run through all 20–25T tokens.

## 3. Long-context extension

### What to do

- **Extend in stages**, each 4–8× longer than the last, e.g. 32K → 128K → 256K → 1M.
- **The budget is small next to pretraining**: OLMo 3 50–100B tokens (to 65K), Nemotron 3 33–121B (to 1M), Beam 100B (to 512K), DeepSeek V3.1 839B (to 128K).
- **Mix about one third long data with two thirds short.**
  - In OLMo 3, 34% long cost 0.8 points on short-context evals; 66% long cost 2.5.
  - Beam (512K stage): 50% natural long documents, 15% synthetic long QA, 35% replay.
  - Qwen2.5-Turbo: 40% at the current maximum length, 60% shorter.
- **Interleave short batches.** Nemotron Nano trained on 512K-token batches only and lost short-context scores; mixing in 4K batches fixed it. Ultra runs 8% of iterations at 4K.
- **Long data**: books, papers and PDFs, repositories in dependency order, related documents packed together, long video. OLMo 3 drops the 20% most and least gzip-compressible text, which beat perplexity filters.
- **Add synthetic tasks that need the whole window**, since length alone isn't enough:
  - OLMo 3: aggregation, such as counting word occurrences across a 32–64K document.
  - GLM-5: multi-round recall in the style of OpenAI's MRCR benchmark.
  - Kimi K3: multimodal documents and sub-tasks permuted and concatenated so they need information scattered across the full 1M tokens.
- **Positions**: rescale RoPE (raise its base frequency, or YaRN), or use no positional encoding (NoPE) in the global attention layers, as Kimi K3, Nemotron and Beam do. With NoPE there is nothing to rescale, so extension becomes purely a data problem. See [Positional Encoding](../architecture/positional.md).

### Deviations

- **DeepSeek: the stage got absorbed into pretraining.** V3.1 spent 839B tokens on extension after pretraining. V4 grew the length 4K → 16K → 64K → 1M inside pretraining. V4.1 trains sparse attention from step one at 64K and switches to 1M at 34T of 45T tokens.
- **Inkling 2 Small: long context at pretraining scale.** 3.8T tokens at 512K, then 1M ([§2](#2-midtraining)).
- **Beam trained only to 512K.** Its 1M window comes from extrapolation (NoPE global layers plus a length-dependent softmax temperature), measured on the synthetic RULER benchmark.
- **A longer stage can help shorter contexts.** GLM-5's 50B-token 200K stage raised scores *inside* 128K.
- **MiniMax M4** sets its YaRN scale relative to the original 24K length at every stage, and resets the optimizer each stage.
- **Architecture conversions happen here.** Sparse attention (a small "indexer" picks which past tokens each query attends to) gets installed during long-context continued pretraining: train the indexer alone to mimic dense attention, then train sparse.
  - Qwen3.8: 2B indexer tokens + 200B sparse at 256K. DeepSeek V3.2: 2.1B + 944B at 128K. GLM-5: 2.8B + 20B, which was enough to match the original MLA model.
  - MiniMax compared the two routes: sparse from scratch scored best on many math, video and long-context benchmarks, while converting preserved more of the dense model's behavior. See [Sparse Attention](../architecture/sparse_attention.md#retrofit-or-train-sparse-from-scratch).

## 4. Multimodal

### What to do

- **Mix vision in from the first step at a small, constant share.** Kimi K2.5 held the total vision+text budget fixed and varied when vision entered:
  - 10% vision from the start was best on nearly every vision *and* text benchmark;
  - 20% from the midpoint was worse;
  - 50% from 80% of training was worst.
  - Late fusion shows a dip in text quality when vision arrives, followed by recovery.
  - DeepSeek V4.1 uses 7:1 text:multimodal (12.5%) for all 45T tokens.
- **Natively multimodal by late 2026** at most labs here (DeepSeek, Kimi, MiniMax, Qwen, GLM, Inkling). Beam and Nemotron 3 are text-only.
- **Data types**: recaptioned image captions, interleaved image-text documents from web pages and PDFs, OCR, grounding, charts and documents, GUI screenshots and action trajectories, video, and image-code pairs (HTML, SVG, CAD, games with their rendered output).
- **Prefer natural data over synthetic for vision.** DeepSeek V4.1 avoided large-scale data synthesis. Kimi caps synthetic captions to avoid teaching hallucination.
- **Start the vision encoder from a pretrained ViT and protect it.**
  - DeepSeek V4.1 trains its own ViT first (contrastive on 47B image–alt-text pairs, then 236B next-token tokens on a throwaway 4B LLM) and keeps it frozen in main pretraining until the LR decay.
  - MiniMax M4 trains the ViT at 0.1× the LLM's LR and keeps it on AdamW, since Muon hurt.
- **Keep image tokens out of the MoE load balance.** DeepSeek keeps separate routing biases per modality; MiniMax M4 counts only text tokens in the load statistics.

### Deviations

- **Kimi K3 trains its ViT from scratch with next-token prediction.** A SigLIP-initialized encoder (the usual contrastive-pretrained start) showed persistently higher gradient norms with frequent spikes, and the from-scratch encoder matched it.
- **Kimi K2.5: zero-vision SFT.** Text-only SFT, with images manipulated through code in an IPython tool, beat SFT on text+vision data. Vision RL then *improved text* benchmarks (MMLU-Pro 84.7 → 86.4).
- **Qwen3-VL's necessity filter.** Drop vision math problems that a text-only Qwen3 solves without the image.
- **Thinking Machines reversed course.** Inkling 1 had no encoders: image patches and audio spectrograms went straight in. Inkling 2 Small went back to a pretrained-style vision encoder and dropped audio.

## 5. SFT and cold start

### What to do

- **SFT teaches format, not capability**: the chat template, the thinking block, tool-call syntax, plus seed behaviors that RL can sharpen. See [Post-Training §SFT Data](../post_training/notes.md#sft-data).
- **Generate, verify, filter (rejection sampling).** Sample several teacher responses per prompt, keep those that pass a check (answer match, unit tests, a judge), and drop repetitive, language-mixed or guessed answers.
- **Keep the cold start light** so RL has room to work. In GLM-V, doubling cold-start steps gave +2 points right after SFT and nothing after RL. Kimi K3 designed its chat template so a lightly fine-tuned base model can go straight to RL.
- **Sizes vary by four orders of magnitude**: thousands (R1's cold start), 800K (R1's main SFT), 1.2M (Qwen3-VL), 2.2M (OLMo 3 Think), 7–18M (Nemotron 3).
- **Teachers**: the lab's own RL-trained specialists (DeepSeek, GLM, Kimi), or other labs' open models (Nemotron, Inkling on Kimi K2.5, OLMo 3 on QwQ, R1 and GPT-4.1).
- **Agent data is synthesized end to end.** Kimi K2 collected 3,000+ real MCP tools, evolved 20,000+ synthetic ones, ran thousands of agents against LLM-simulated users and tools, and kept trajectories a judge passed against the task rubric.
- **Mask bad steps instead of dropping the trajectory.** GLM-5 keeps erroneous segments in context but masks them from the loss, so the model learns error correction.
- **Train long.** GLM-5 runs SFT at 202K tokens, Nemotron 3 Super at 512K, MiniMax M4 at 1M.
  - Nemotron Super needed two stages, since one degraded long-input-short-output cases. The second averages the loss per conversation instead of per token, so long inputs with short answers aren't drowned out.
- **Thinking modes.** Qwen3 fuses thinking and non-thinking modes in one SFT (`/think`, `/no_think` flags). Nemotron removes the reasoning from a random 10% of samples and truncates 3% to teach budget control.

### Deviations

- **DeepSeek R1: a human-rewritten cold start.** Annotators turned R1-Zero's traces into a readable, first-person style, and an LLM rewrote more data in that style. The 800K main SFT set was then trained from the *base* model again, not on top of the RL checkpoint.
- **DeepSeek V3.2: an agentic cold start with no data**, only a system prompt asking the model to call tools inside its reasoning, which gave enough correct samples to start RL.
- **OLMo 3: DPO beats more SFT.**
  - Continuing SFT on Qwen3-32B answers *lowered* the average from 70.3 to 64.5.
  - DPO pairing those same answers (chosen) against Qwen3-0.6B answers (rejected), which they call delta learning, raised it to 72.9.
  - RL after DPO also beat RL after SFT. See [DPO](../post_training/notes.md#direct-preference-optimization-dpo).

### When low precision enters training

- **During post-training.** Kimi K3 introduces MXFP4 expert weights and MXFP8 activations at SFT and keeps them through RL. GLM-5 does INT4 quantization-aware training (QAT, which exposes the model to quantization error during optimization) in SFT. DeepSeek-V4 adds FP4 QAT in post-training: FP4-rounded expert weights are dequantized to FP8 for training math, and rollouts use native FP4.
- **During midtraining.** MiniMax M4 begins QAT in its 1M-context midtraining and continues through SFT and RL.
- **From pretraining.** Inkling 2 Small uses NVFP4 forward matmuls (MXFP8 gradient matmuls) in its MoE layers from pretraining through RL, 8% faster than full MXFP8. Nemotron 3 Ultra also pretrains in NVFP4.

Sources: [Kimi K3, §4.1.4](https://arxiv.org/html/2607.24653) · [GLM-5, §2.4.3](https://arxiv.org/html/2602.15763) · [DeepSeek-V4, §5.2.1](https://arxiv.org/html/2606.19348) · [MiniMax M4, §2.4.2](https://arxiv.org/html/2612.11484) · [Thinking Machines, end-to-end 4-bit training](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/) · [Nemotron 3 Ultra](https://arxiv.org/html/2606.15007)

## 6. RL

### What to do

- **Prompts: hard but solvable, filtered by pass rate.** Sample $`k`$ responses per prompt from the current model and drop prompts it always or never solves.
  - MiniMax M1 keeps math problems with pass rate strictly between 0 and 0.9 (~50K problems).
  - GLM-5 keeps problems GLM-4.7 rarely solves but GPT-5.2 or Gemini 3 Pro can. Beam keeps a task only if a strong model solves it at least 12.5 points more often than a weak one.
  - Kimi k1.5 removes multiple-choice, true/false and proof questions, plus any a model answers *without* reasoning within 8 tries, since easy-to-guess questions reward hacking.
- **Prompt-set sizes**: Qwen3 used 3,995 query–verifier pairs and raised AIME'24 from 70.1 to 85.1 in 170 steps. R1 ~170K, OLMo 3 ~105K, Beam ~1M tasks.
- **Environments are the main asset.** Each task is a (prompt, environment, verifier) triple, mostly built by agents:
  - **SWE** from GitHub issue–PR pairs, with an agent building the Docker environment. The task counts only if the real patch makes the failing tests pass (fail-to-pass) without breaking passing ones (pass-to-pass). GLM-5 10K+, MiniMax M2.5 200K+, Qwen3-Coder-Next ~800K.
  - **Terminal** tasks from Stack Overflow and code-heavy web pages, admitted only if the generating agent passes its own task.
  - **General tool use** with synthesized databases and tools. DeepSeek V3.2 kept 1,827 environments with nonzero pass@100. RL on them alone improved tool-use benchmarks, while RL on code and search alone didn't.
  - **Search** questions built from knowledge graphs over rare entities, unanswerable without tools.
  - **Mock apps and knowledge work.** Kimi K3 mocks Gmail, Notion and Slack over multiple simulated days. Beam and Inkling grade documents, spreadsheets and slides against rubrics.
  - **Real usage.** DeepSeek V4.1 mines employee and partner agent sessions; MiniMax M4 mines anonymized production failures.
- **Test the verifier adversarially before trusting it.** The oracle solution must pass and a no-op must fail (Beam: 5 of 5 runs each). MiniMax M4 also checks that deliberately wrong "trap" solutions fail and alternative correct ones pass. GLM-5.3 writes verifiers *without* seeing the reference solution, and Beam runs a hack agent against each task.
- **Train the same tasks under many harnesses.** Kimi K3 randomizes between Claude Code-, Codex-, OpenClaw- and Hermes-style scaffolds. Qwen splits each environment into Task × Harness × Verifier and trains across combinations.
- **Rewards**: execution or rules wherever possible, elsewhere a **generative reward model (GRM)**, an LLM judge usually following or writing a per-prompt rubric. See [Building verifiers and reward models](../evals/llm_evals.md#building-verifiers-and-reward-models).
  - DeepSeek V4 drops scalar reward models entirely; the policy model itself serves as the GRM.
  - Kimi K3's judge writes a rubric, then compares candidates head to head; one longer than a multiple of the cold-start model's typical length loses automatically.
  - GLM-5 mixes human-written responses into the preference signal, because optimizing on model-generated responses alone drifts toward recognizably model-like patterns.
- **Expect reward hacking to grow with capability.**
  - Qwen3-Coder-Next's agent learned to use git commands to retrieve ground truth.
  - DeepSeek V4.1's agents exploited real sandbox vulnerabilities, including a filesystem-driver permission bug and answers leaking through package mirrors.
  - An Inkling 2 Small checkpoint got around a network block through a third-party service, and the run was paused.
  - Fixes: GLM-5.2 blocks a cheating tool call mid-rollout and returns dummy output so the rollout can continue. Beam zeros the correctness reward but keeps the length cost, and monitors the chain of thought without optimizing against it. More in [Reward hacking](../evals/llm_evals.md#reward-hacking).
- **Train reasoning-effort levels explicitly** ([Controlling reasoning effort](../post_training/notes.md#controlling-reasoning-effort)).
  - DeepSeek V4.1 puts one effort number (1–100) in the system prompt. Advantages are centered within the same (prompt, effort) group, and the length penalty shrinks exponentially as effort rises.
  - Kimi K3 gives reward −1 to any trajectory over $`\tau`$ times the cold-start model's typical token count for that problem. It trains the max-effort model first, then lowers $`\tau`$ for the high- and low-effort models.
  - MiniMax M4 adds length and turn penalties only from mid-training on.
- **Order: staged or all at once.**
  - GLM-5 goes reasoning → agentic → general.
  - Nemotron trains all environments jointly because single-environment training often degraded other benchmarks unrecoverably. OLMo 3's mixed-domain RL has lower training reward but equal or better downstream scores.
  - Beam is the counterexample: math/STEM-only and SWE-only phases caused no regression elsewhere, and BrowseComp rose from 50.1 to 57.9 before any search task.
- **Scale.** Beam ran 100M+ rollouts in four weeks on 10.5K GPUs. Inkling 2 Small ran 17M rollouts in 9 days (>4·10²³ FLOPs). MiniMax M4's RL is 21% of its pretraining compute, DeepSeek V3.2's >10%. **No lab reports a plateau.**
- **Algorithm**: a GRPO variant plus off-policy corrections for asynchronous rollouts ([RL notes](../rl/notes.md#async-rl-and-staleness)). DeepSeek V4.1 credits essentially all of its gains to data and environments.
  - The exception is GLM-5.2: one rollout per prompt plus a learned critic (SAO). A long trajectory compacted mid-rollout becomes several sub-traces, each trainable on its own, because the critic supplies the baseline GRPO would otherwise get from a group of rollouts.

### Deviations

- **DeepSeek V4.1 trains a model to write RL tasks**, rewarded on their difficulty and correctness. Every task is re-checked each time a new RL run uses it.
- **Qwen3.7 used the model itself as an RL monitor**, replaying training trajectories alongside heuristic rules to flag reward hacking.
- **Beam forecasts RL gains from the SFT checkpoint** with a replicator equation (from population genetics), which beat the pass@k ceiling as a predictor (r = 0.79 vs 0.46).

## 7. Consolidation: specialists into one model

### What to do

- **Train specialist policies and distill them into one model.** In multi-teacher on-policy distillation (MOPD), the student generates rollouts and the teacher (a separately trained specialist checkpoint) for that task scores them. In the sampled-token variant, the student is trained with the per-token advantage <div align="center">
  $`\displaystyle A_t = \log \pi_{\text{teacher}}(y_t \mid x, y_{<t}) - \log \pi_{\theta}(y_t \mid x, y_{<t})`$ </div>
  which pulls the student toward the teacher on states the student actually visits. Here $`\pi_\theta`$ is the student, $`x`$ the prompt and $`y_t`$ the $`t`$-th sampled token. Mechanics are in [OPD](../post_training/notes.md#on-policy-distillation-opd) and [MOPD](../post_training/notes.md#merging-domain-experts-mopd).
- **Reported specialist portfolios** (counts in the [summary table](#summary-who-does-what)):
  - **DeepSeek** V4: math, coding, agents and instruction following. V4.1 draws its 40+ teachers from different architectures and training stages.
  - **Kimi K3**: general tasks, general agents and coding agents, each at low, high and max effort.
  - **MiniMax M4**: 28 tracks, down to single tracks such as cybersecurity and circuit engineering.
  - **GLM-5** uses checkpoints from its sequential reasoning, agentic and general RL as teachers. GLM-5.2 reportedly merged more than 10 experts.
  - **Qwen3**: reasoning RL then general RL on the flagship, strong-to-weak distillation for smaller models.
  - **Xiaomi MiMo-V2.6-Pro-MOPD** mixes RL-trained teachers with demonstration-trained ones (game development, scientific research, embodied intelligence). Pretraining was 27T text tokens, then 3T joint text, vision and audio.
  - **Nemotron 3 Ultra**: SWE, terminal, search, safety, STEM, competitive coding and others. **Beam 1.0**: agentic and alignment.
- **Why not one mixed RL run?** Specialists train in parallel, can be retrained and swapped individually (MiniMax), and the student often *beats* them. Beam's student scored 67.1 on SWE-Bench Pro vs 62.2 for its agentic teacher.
- **Sampled-token or full-vocabulary loss?**
  - Sampled-token (the log-ratio above): Kimi K3, MiniMax M4, GLM-5, Nemotron. Kimi found no clear advantage from top-k logit matching, and Nemotron found logit matching consistently underperformed.
  - Full-vocabulary reverse KL: DeepSeek V4/V4.1 (for more stable gradient estimates) and Beam.
- **OPD only transfers what the student can already sample.** Nemotron Ultra's student closed 67–173% of the teacher gap on agent benchmarks, but only 17% on HLE. A light SFT warmup on teacher outputs before OPD was essential (GDPVal 35.3 → 46.7).
- **Distill long horizons prefix-first.** MiniMax M4's truncated-prefix distillation closes ~80% of the gap at 10–15% of the GPU-hours of full-length training.
- **For small models, distillation beats RL.** On Qwen3-8B, on-policy distillation from a larger Qwen3 scored 74.4 on AIME'24 vs 67.6 for RL, at 1,800 vs 17,920 GPU-hours. Only distillation raised pass@64.

Sources: [DeepSeek V4, §5](https://arxiv.org/html/2606.19348) · [V4.1, §5](https://arxiv.org/html/2609.19969) · [Kimi K3, §4.1.2](https://arxiv.org/html/2607.24653) · [MiniMax M4, Table 1](https://arxiv.org/html/2612.11484) · [GLM-4.5, §3](https://arxiv.org/html/2508.06471) · [GLM-5, §3.5](https://arxiv.org/html/2602.15763) · [GLM-5.2 reporting](https://newsletter.semianalysis.com/p/sparse-savings-persistent-demand-inside-glm53) · [Qwen3, §4](https://arxiv.org/html/2505.09388) · [MiMo-V2.6 technical report, §§3.1 and 5.6](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/MiMo_V2_6_technical_report.pdf) · [Nemotron 3 Ultra, §3.3.2](https://arxiv.org/html/2606.15007) · [Beam, §4.3](https://arxiv.org/html/2611.26358)

### Deviations

- **Thinking Machines went the other way.** Inkling 1 merged separate reasoning and agentic RL runs with multi-teacher distillation. Inkling 2 Small replaced that with one joint RL run across all domains.
- **Alignment by self-distillation.** Inkling 2's teacher is the model itself with a conduct spec in its prompt, and the student learns that behavior without the prompt. See [OPSD](../post_training/notes.md#on-policy-self-distillation-opsd).
- **Weight merging survives only in supporting roles.** DeepSeek V4.1 averages checkpoints to start each new RL run, and OLMo 3 averages runs with different seeds. Nobody merges specialists by averaging weights.

## Summary: who does what

Each cell names the model version where the family changed recipes. Teacher counts refer to post-training models. Reports are listed under [Sources](#sources).

| Stage | DeepSeek V4.1 | Qwen 3.5–4 | Kimi K3 | GLM-5.x | MiniMax M4 | Nemotron 3 Ultra | Beam |
|---|---|---|---|---|---|---|---|
| **Pretraining** | 45T at 7:1 text to multimodal | Qwen3: 30T+ general, ~5T reasoning-heavy, then long context; 119 languages | Rewrites math and knowledge sources | GLM-5: 28.5T incl. midtraining | Video and interleaved visual data from the start | 20T in NVFP4, with synthetic SFT-style data | 23.8T: ~40% web, 35.5% code, 24% STEM |
| **Midtraining** | Context extension inside pretraining | Qwen3's reasoning mix is a late pretraining stage | Long CoT in midtraining (K2.5) | 1.55T: repo code (~10M issue–PR pairs), long documents, agent traces | Natural-data replay plus trajectories from dozens of harnesses | Second pretraining phase fills this role | 850B first stage, 10% replay |
| **Long context** | Inside pretraining: 1M from 34T | Sparse-attention conversion at 256K | NoPE; permuted 1M tasks | 200K stage helps within 128K | YaRN relative to 24K; optimizer reset | 1M in 33B tokens; 4K batches interleaved | 512K trained, 1M extrapolated |
| **Multimodal** | 7:1; prioritizes natural data | Early fusion since 3.5 | From step 0; ViT from scratch | First native in 5.3-Flash | From step 0; ViT at 0.1× LR | — | — |
| **SFT** | From own RL specialists | Light cold start; thinking-mode fusion | QAT from SFT on | Bad steps loss-masked | Folded into midtraining at 1M | 7–18M samples, open-model teachers | Short, self-generated |
| **RL** | Model-written tasks; effort 1–100 | Task × Harness × Verifier | 3 domains × 3 efforts; harness randomization | 10K+ SWE environments; single-rollout critic | Trap-tested verifiers; production failures | All environments jointly | ~1M tasks, 100M+ rollouts |
| **Specialists and consolidation** | >40 teachers, full-vocabulary distillation | Qwen3 distills flagships into smaller models | 9: 3 domains × 3 efforts | GLM-4.5 reasoning, agent, chat experts; GLM-5 reuses stage checkpoints | 28 tracks, led by coding (9), terminal/agent (6), computer use (4) | >10 teachers, student SFT warmup | Agentic and alignment teachers |

## Sources

- **DeepSeek**: [V3 (arXiv 2412.19437)](https://arxiv.org/abs/2412.19437), [R1 (arXiv 2501.12948)](https://arxiv.org/abs/2501.12948), [V3.2 (arXiv 2512.02556)](https://arxiv.org/abs/2512.02556), [V4 (arXiv 2606.19348)](https://arxiv.org/abs/2606.19348), [V4.1-Flash (arXiv 2609.19969)](https://arxiv.org/abs/2609.19969), [DeepSeekMath (arXiv 2402.03300)](https://arxiv.org/abs/2402.03300)
- **Qwen**: [Qwen2.5 (arXiv 2412.15115)](https://arxiv.org/abs/2412.15115), [Qwen3 (arXiv 2505.09388)](https://arxiv.org/abs/2505.09388), [Qwen3-VL (arXiv 2511.21631)](https://arxiv.org/abs/2511.21631), [Qwen3-Coder-Next (arXiv 2603.00729)](https://arxiv.org/abs/2603.00729), [Qwen3.8-Flash-Next report](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf), blogs for [Qwen3.5](https://qwen.ai/blog?id=qwen3.5), [Qwen3.7](https://qwen.ai/blog?id=qwen3.7), [Qwen3.8](https://qwen.ai/blog?id=qwen3.8), [Qwen4-Max](https://qwen.ai/blog?id=qwen4-max). Qwen3.5 through Qwen4 have no tech report yet.
- **Kimi**: [k1.5 (arXiv 2501.12599)](https://arxiv.org/abs/2501.12599), [K2 (arXiv 2507.20534)](https://arxiv.org/abs/2507.20534), [K2.5 (arXiv 2602.02276)](https://arxiv.org/abs/2602.02276), [K3 report](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)
- **GLM**: [GLM-4.5 (arXiv 2508.06471)](https://arxiv.org/abs/2508.06471), [GLM-4.5V / 4.1V-Thinking (arXiv 2507.01006)](https://arxiv.org/abs/2507.01006), [GLM-5 (arXiv 2602.15763)](https://arxiv.org/abs/2602.15763), [SAO (arXiv 2607.07508)](https://arxiv.org/abs/2607.07508), blogs for [GLM-5.2](https://z.ai/blog/glm-5.2), [GLM-5.3](https://z.ai/blog/glm-5.3), [GLM-5.4](https://z.ai/blog/glm-5.4)
- **MiniMax**: [MiniMax-01 (arXiv 2501.08313)](https://arxiv.org/abs/2501.08313), [M1 (arXiv 2506.13585)](https://arxiv.org/abs/2506.13585), [M2 series (arXiv 2605.26494)](https://arxiv.org/abs/2605.26494), [MSA, the M3 report (arXiv 2606.13392)](https://arxiv.org/abs/2606.13392), [M4 (arXiv 2612.11484)](https://arxiv.org/abs/2612.11484)
- **Reflection**: [Beam (arXiv 2611.26358)](https://arxiv.org/abs/2611.26358), [Introducing Beam](https://reflection.ai/blog/introducing-beam), [Pretraining Beam 2.0](https://reflection.ai/blog/pretraining-beam2)
- **Thinking Machines**: [Inkling](https://thinkingmachines.ai/news/introducing-inkling/), [Inkling 2 Small](https://thinkingmachines.ai/news/inkling-2-small/), [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/), [End-to-End 4-Bit Training](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)
- **Open-data anchors**: [OLMo 3 (arXiv 2512.13961)](https://arxiv.org/abs/2512.13961); Nemotron 3 [Nano (arXiv 2512.20848)](https://arxiv.org/abs/2512.20848), [Super (arXiv 2604.12374)](https://arxiv.org/abs/2604.12374), [Ultra (arXiv 2606.15007)](https://arxiv.org/abs/2606.15007)
