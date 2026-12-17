# Pretraining Data

How a web-scale pretraining corpus gets built: from raw Common Crawl to a weighted mix of filtered, deduplicated, partly rephrased documents. This is the pipeline every lab builds on. How much data each training stage uses, and where individual labs deviate, is in [Training Recipes](notes.md). The math for repeating data is in [Scaling §1](../optimization/scaling.md#1-scaling-compute-n-vs-d).

Primary sources: [FineWeb (arXiv 2406.17557)](https://arxiv.org/abs/2406.17557), [DCLM (arXiv 2406.11794)](https://arxiv.org/abs/2406.11794), [Nemotron-CC (arXiv 2412.02595)](https://arxiv.org/abs/2412.02595). Others are linked where they're used.

## The pipeline

Intuition first, evidence for each step below.

1. **Extract** text yourself from raw HTML (Common Crawl's WARC files), not from its pre-extracted text (WET files).
2. **Heuristic filters**: language ID, URL blocklist, a few repetition and line-quality rules. Keep them light.
3. **Deduplicate** with MinHash, aimed at the huge duplicate clusters.
4. **Score quality** with a learned classifier and bucket documents into tiers. This is the step that matters most.
5. **Rephrase** part of the web with a small open model, to stretch the high-quality tiers and clean up the low ones.
6. **Mix**: filtered web as the backbone, code and math added on purpose, weights set by small proxy runs.
7. **Repeat** the best tiers up to ~4 epochs. Past that, swap repeats for rephrasings.
8. **Decontaminate** against every eval you report.

### How a data choice gets judged

- Every number below comes from a **data ablation**: train a small model (~1–2B parameters) for a fixed token budget on each candidate dataset and compare benchmark scores. FineWeb's ablations were 1.71B models on 28B or 350B tokens.
- The usual score is DCLM's **CORE**: accuracy averaged over 22 tasks that are low-variance at small scale, rescaled per task so 0 is random guessing and 1 is perfect. MMLU is reported alongside it.
- Two caveats worth remembering:
  - **Small ablations can't see dedup.** Take a corpus where every document appears 100 times: a 1B-token sample of it still looks almost entirely unique (FineWeb App. E.2). Dedup has to be judged at ≥100B tokens.
  - **Agreeing with human quality labels isn't the goal.** DCLM's AskLLM filter (prompting an LLM "is this useful for pretraining?") matched human labels best (~82% ROC-AUC vs ~73% for fastText filters), and the model trained on its output was among the worst (DCLM App. N). Judge a filter by the model trained on what it keeps.

## 1. Extraction

- **Run your own extractor on the WARC HTML.** WET text keeps menus and boilerplate. At 1B scale, CORE goes from 20.7 on WET text to 24.5 with trafilatura (DCLM Table 3). resiliparse scores about the same (24.1) and is 8× faster, so it's the practical choice at scale.
- **When unique tokens are the bottleneck, pick the extractor by yield.** Justext gave 28.6% more high-quality tokens than trafilatura at the same downstream accuracy (Nemotron-CC §2.1).
- **PDFs are the under-used source.** They need OCR or layout models, but they are long and knowledge-dense. HF's [FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) (~3T tokens) helps when merged with web text, and the card recommends keeping PDFs under 25% of the mix (qualitative, no numbers published). Labs lean on this hard: Qwen3 OCRs "trillions" of tokens out of PDFs with its own vision model, see [Recipes §1](notes.md#1-pretraining).

## 2. Heuristic filtering

- **The base layer everyone uses**: a URL blocklist, fastText language ID (FineWeb keeps English with score ≥0.65), and the quality and repetition rules from DeepMind's Gopher paper (e.g. drop documents with too many repeated lines or too few real words). DCLM adopts RefinedWeb's version of the same set.
- **C4's terminal-punctuation rule** (drop lines that don't end in punctuation) gives the biggest single boost but removes ~30% of tokens. FineWeb replaced it with thresholds chosen by contrasting a known-good and known-bad slice of the crawl: three line-level filters that remove ~22% of tokens for about +1% aggregate score.
- **Don't run heuristics on documents a classifier already rates high-quality.** The heuristics throw away ~18% of the high-quality tokens. Nemotron-CC applies them only to the low-quality buckets, which is worth +2 MMLU at 8B parameters / 1T tokens.
- Heuristic and model-based filters remove largely different documents (Dolma §5.2), so stacking them compounds.

## 3. Deduplication

- **Why dedup: memorization and train–test leakage, more than loss.** Deduplicating C4 cut the rate of verbatim memorized output by 10× with no worse perplexity ([Lee et al., arXiv 2107.06499](https://arxiv.org/abs/2107.06499)). One 61-word sentence appeared 61,036 times in C4.
- **The standard tool is MinHash** over word 5-grams, tuned to catch documents ≥75% similar (FineWeb: 112 hashes in 14 bands of 8). Exact-substring dedup (a suffix array finding repeated spans of ≥50 tokens) catches mostly the same documents: 77% of MinHash removals on C4 also have a 50-token exact match.
- **The surprise: deduplicating across all crawls hurt.** FineWeb's global dedup over 96 Common Crawl snapshots removed up to 90% of the oldest ones, and what survived was *worse* than what was removed (ads, keyword lists, broken formatting). Deduplicating each snapshot separately matched RefinedWeb.
  - FineWeb's hypothesis: the gain comes from killing clusters with hundreds of thousands of copies. Documents duplicated fewer than ~100 times (≈ the number of crawls) are often good pages re-crawled, so their duplication is a quality signal.
- **Counterpoint (Nemotron-CC):** per-snapshot dedup leaves FineWeb-Edu and DCLM with ~80% fuzzy duplicates. Nemotron-CC dedups globally, then puts repetition back on purpose, per quality tier (§7).
- Let's reconcile: both agree that crawl duplication was acting as an accidental quality weight. **Dedup aggressively, then choose repetition explicitly by quality tier.**
  - [OLMo 3 (arXiv 2512.13961)](https://arxiv.org/abs/2512.13961) does exactly this, aiming for "minimal repetition overall, with any duplication concentrated in high-quality data". It runs exact dedup, then MinHash at 0.80 Jaccard similarity, then suffix-array removal of repeated 500-byte spans. Together these remove 75% of documents, before repetition is added back per tier (§7).

## 4. Model-based quality filtering

The recipe: label a sample with a strong LLM (or pick a set of positive examples), train a cheap classifier on it, score the whole corpus, then keep or upweight the top.

- **FineWeb-Edu.** Llama-3-70B rated 460K pages 0–5 for educational value, and a linear head on a small embedding model learned those ratings. Keeping score ≥3 leaves 1.3T of 15T tokens.
  - MMLU goes 33% → 37% at 1.71B / 350B tokens, and FineWeb-Edu reaches a given MMLU with ~10× fewer tokens than other open web sets.
  - Scoring 15T tokens cost 6,000 H100-hours, which is cheap next to pretraining.
- **DCLM.** A fastText classifier whose positives are instruction data (OpenHermes-2.5) plus top Reddit ELI5 answers, and whose negatives are random web pages. Keep the top 10%.
  - It beat every fancier option tried: PageRank, embedding classifiers, AskLLM, perplexity filtering.
  - **The positive set is the real design choice.** With Wikipedia as positives instead, CORE drops by 5 points at 7B.
  - The result, DCLM-Baseline, is 3.8T tokens. A 7B model trained on 2.6T of it reaches 64% MMLU.
- **A classifier trained on careful LLM-judge labels beats both.** Beam had an LLM judge label several hundred thousand documents and trained its own classifier on them. It was 1.35× more compute-efficient than DCLM's fastText filter across Beam's ladder of scaled-down models ([Beam, arXiv 2611.26358](https://arxiv.org/abs/2611.26358) §2.2.1).
- **One classifier has low recall.** The FineWeb-Edu and DCLM classifiers each flag ~10% of tokens as high-quality, and they mostly disagree on which. Nemotron-CC ensembles three classifiers (taking the max over their rank-buckets) and groups documents into 5 quality tiers. The high-quality share goes from 9% to 25% of tokens at equal accuracy.
- **Domain recall loops** build math and code corpora. DeepSeekMath seeded a fastText classifier with OpenWebMath, recalled math pages from Common Crawl, hand-labeled which domains are math to get more positives, and retrained. After 4 rounds: 120B math tokens, 98% of them already found by round 3 ([DeepSeekMath, arXiv 2402.03300](https://arxiv.org/abs/2402.03300)).
- **Don't drop the low tiers entirely.** MiniMax-01 found that removing all low-scored data hurt downstream, so it down-samples them instead ([arXiv 2501.08313](https://arxiv.org/abs/2501.08313) §4.1). GLM-5 adds a "world knowledge" classifier to rescue long-tail facts from medium- and low-quality pages ([arXiv 2602.15763](https://arxiv.org/abs/2602.15763) §2.2).

## 5. Synthetic rephrasing

- **The idea ([WRAP, arXiv 2401.16380](https://arxiv.org/abs/2401.16380)): don't ask an LLM to invent knowledge, ask it to rewrite existing pages.** Mistral-7B rewrote C4 in Wikipedia style and as Q&A. Mixed 1:1 with real data, this pretrains ~3× faster.
- **Rephrasing can't add knowledge, only make existing knowledge easier to learn.** Keep plenty of real data: synthetic text lacks the noise and styles of real web pages, and dropping real data hurts on noisy eval domains.
- **Nemotron-CC is the production version.** Low-quality documents get a Wikipedia-style rewrite. High-quality ones get four prompts: diverse QA pairs, distill, extract knowledge, knowledge list. A 12B model produced 1.8T synthetic tokens.
  - The gains are modest and uneven: +1.5 average on the low-quality tier, but MMLU *dropped* 1 point, which they attribute to misinformation introduced by the rewriter.
- **What makes it work at scale ([BeyondWeb, arXiv 2508.10975](https://arxiv.org/abs/2508.10975)):**
  - **Diversity of prompts and styles matters most** once synthetic data reaches ~1T tokens.
  - The generator doesn't need to be big: gains plateau past ~3B parameters.
  - Naive continuation ("keep writing this page") is no better than repeating the data.
- **Textbooks from scratch** (phi-1's GPT-3.5 textbooks, HF's [Cosmopedia](https://huggingface.co/blog/cosmopedia)) work at small scale but collapse into near-duplicates without heavy prompt engineering. Even swapping audience and style words in the prompt left many duplicates. Seeded rephrasing has replaced them.
- **Labs disagree on synthetic pretraining text.** Kimi rephrases its knowledge and math corpora. DeepSeek V4.1 filters weak-model text *out* as "implicit duplication". See [Recipes §1](notes.md#1-pretraining).

## 6. Mixtures

- **Filtered web is the backbone.** When [DoReMi (arXiv 2305.10429)](https://arxiv.org/abs/2305.10429) learned domain weights for the Pile, web text went from 11% to 61% and arXiv / PubMed went to ~0.
- **Set the weights with small proxy runs, not by hand.**
  - DoReMi: a 280M proxy model's weights made an 8B model reach baseline accuracy 2.6× faster.
  - [RegMix (arXiv 2407.01492)](https://arxiv.org/abs/2407.01492): train 512 tiny (1M-parameter) models on random mixtures, regress score on mixture, pick the best. The ranking transferred to 1B models, at 10% of DoReMi's compute.
  - [Data Mixing Laws (arXiv 2403.16952)](https://arxiv.org/abs/2403.16952): fit each domain's loss as an exponential of a linear combination of the mixture proportions, then extrapolate.
  - OLMo 3: a swarm of 30M-parameter proxies, five per domain, each on a random mixture near the natural one. Fit a model of score vs mixture, then optimize it under a cap of ~4–7 repeats per domain. Late-arriving sources (code languages, then PDFs) are added by freezing the existing mix as one "virtual domain" and re-running the swarm on it plus the new sources. The result "dramatically upweights STEM domains".
- **With a strong web filter, the classic "high-quality extras" can hurt.** Adding Wikipedia, books, StackExchange and arXiv at Llama-1 ratios cost DCLM-Baseline 1.2 CORE points. **Add code and math because you want those capabilities**, not as generic quality.
- Code up to ~50% of a data-constrained mix didn't hurt natural-language tasks; past that, they drop fast ([Muennighoff et al., arXiv 2305.16264](https://arxiv.org/abs/2305.16264) §7).

## 7. Repetition

- **Up to ~4 epochs costs almost nothing**: an 8.7B model on 4 epochs of 44B unique tokens ends with only 0.5% higher loss than 1 epoch of 178B unique tokens. Repeats lose value with a decay constant of ~15 repetitions. Derivation and the newer overfitting-penalty view are in [Scaling §1](../optimization/scaling.md#1-scaling-compute-n-vs-d).
- **In practice, repetition is set per quality tier: drop the bottom, repeat the top.**
  - OLMo 3 throws away the bottom 40% of each topic and repeats the best tiers up to 7×. At matched total repetition this beat keeping only the top 10% (math bits-per-byte 0.740 vs 0.858, lower is better).
  - Beam keeps the top 9 of 20 tiers (45% of web tokens) with at most ~2× repetition, about 10% more compute-efficient than sampling them uniformly. The best fraction to keep grew with model scale.
  - GLM-4.5's top quality bucket is seen 3.2+ epochs. MiniMax-01 caps low-quality data at ~2 epochs and high-quality at ~4, after finding low-quality data degrades past 2.
- **Past ~4 epochs, swap repeats for rephrasings.** Nemotron-CC replaced 4 of 8 epochs of its high-quality tier with synthetic rephrasings, for +0.9 average. Kimi K2 found the same thing on knowledge QA ([Recipes §1](notes.md#1-pretraining)).

## 8. Decontamination

- **Contamination comes mostly from GitHub and from synthetic data seeds.** Dolma found six eval sets 100% present in its corpus, because public repos store copies of benchmarks.
- **Detect with n-gram overlap**, typically 10–13-grams, or by matching the question text plus one answer option (DCLM). DeepSeek removed ~6M math documents by 10-gram matching against eval questions and solutions.
- **Verify with a remove-and-retrain ablation**, not just overlap counts. In DCLM, removing the flagged overlaps didn't lower MMLU (51.8 → 52.7), so the scores weren't inflated by it.
- **n-gram decontamination isn't enough.** Reflection cut held-out sets from its own corpus and fuzzy-decontaminated the training data against them (Beam drops any document sharing ≥30% of a held-out sample's 13-grams). Beam 2 still did far better on those sets than its scaling law predicted: an apparent compute multiplier of 3.4× on code and 18× on Wikipedia. Reflection reads this as "harmful memorization of residual contaminants" ([Pretraining Beam 2.0](https://reflection.ai/blog/pretraining-beam2)).
- **Decontaminate the late-stage data hardest.** OLMo 3 focuses on midtraining data because memorization is strongest near the end of training. Fixing one benchmark (DROP) alone meant removing over 60,000 examples, mostly from Flan.
- **Synthetic data is a second leakage path.** The generator may have seen the benchmark, so the rewritten data can carry it in. Cosmopedia ran a separate decontamination pass on its synthetic data and found hundreds of matches for one benchmark (BoolQ).
