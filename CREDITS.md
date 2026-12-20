# Credits and sources

Every outside project, model, paper, dataset, prompt source, hardware specification, and AI model that shaped this work is listed here.

Where an outside engine or project is GPL-licensed, we used **ideas only**—no GPL code was copied into our MIT-licensed patches or tools.

## Software, models, and guides

| Source | Link | Licence | How it shaped this project |
|---|---|---|---|
| `llama.cpp` (`ggml-org` and contributors) | https://github.com/ggml-org/llama.cpp | MIT | The inference engine we patch and benchmark (pinned at commit `59b716523`, build `b12973`, and, from `v1.1`, tag `v1.2.0`, commit `7b923e60a`; commit messages and diffs of the 395 commits between them were read to plan the rebase), the stock correctness reference, the `vendor/hash` SHA-256 implementation used by `llama-qwen4-dump`, and the MIT-licensed benchmark/gate source texts. Qwen4 (`qwen4exp`) support merged in PR `#33626` (Xuan-Son Nguyen, Sigbjørn Skjæret, Pedro Cuenca, Pascal). |
| Qwen4-35B-A3B (Qwen team / Alibaba Cloud) | https://huggingface.co/Qwen/Qwen4-35B-A3B | Apache-2.0 ([LICENSE](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/LICENSE)) | The target model and its recommended non-thinking sampling settings (`temperature 0.7`, `top_p 0.8`, `top_k 20`, `min_p 0.0`, `presence_penalty 1.5`, `repeat_penalty 1.0`). Model weights are not redistributed here. |
| Unsloth (`unsloth/Qwen4-35B-A3B-GGUF` and Qwen4 guide) | https://unsloth.ai/docs/models/qwen4 , https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF | Apache-2.0 ([LICENSE](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/LICENSE), Copyright 2026 Alibaba Cloud) | Supplied the 4-bit GGUF quants tested (`UD-Q4_K_XL` reference, plus `UD-IQ4_NL`, `UD-IQ4_XS`, `UD-Q4_K_M`), reference KLD/accuracy numbers cited in our format comparison (`UD-IQ4_XS` is also the quant of the v1.1 `UD-IQ4_XS` section), and recommended thinking-mode sampling settings (`temperature 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0.0`, `presence_penalty 0.0`, `repeat_penalty 1.0`). |
| llama.cpp issue [#24055](https://github.com/ggml-org/llama.cpp/issues/24055) (commenters GurjapSingh and DevelopmentCats), PR [#28992](https://github.com/ggml-org/llama.cpp/pull/28992) and its comment by andreacampi | linked | MIT (`llama.cpp`) | Background for the one-slot prompt-cache work: they describe the same kind of missed checkpoint or cache entry on other hybrid models, and the same workaround (`--slot-prompt-similarity 0`). Our own comment on #24055 links back to our test. |
| `lm-eval` (EleutherAI `lm-evaluation-harness`) and IFEval's verifiers | https://github.com/EleutherAI/lm-evaluation-harness | MIT | The IFEval instruction verifiers used for scoring all 541 prompts (the quality harness calls them; item 1122's random draw is seeded). |
| @bennettrunlocal (Bluesky) | — | — | Asked for time-to-first-token numbers (cold prompt cache), which are in the README. |
| `inkling-2-mini-metal-kernel-tuning` (Chris Patil) | https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning | MIT | Supplied the paired alternating benchmark protocol, quiet-Mac monitoring rules, keep/noise thresholds (`> 3 SE` and `> 0.3 %`; noisy `SE > 0.4 %` or base `CV > 1.0 %`), the frozen GPQA Diamond 50 / IFEval 100 quality-checkpoint slice and scoring harness (adapted here for `llama-server`), and Metal dispatch/barrier tuning lessons that informed our first exact-lane batch (ideas only; no patches copied). |
| `autoresearch` (Andrej Karpathy) | https://github.com/karpathy/autoresearch | — | The automated loop pattern: fixed rulebook, single benchmark, mechanical keep-or-revert. Pattern only, no code. |
| Looped Qwen4 (`sliderforthewin/Looped-Qwen4-35B-A3B`, `loopedqwen`, `loopedqwen-next`, Jason Titus and collaborators) | https://github.com/jasontitus/loopedqwen , https://github.com/jasontitus/loopedqwen-next , https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/ | MIT | Evaluated in our separate looped-Qwen4 experiment (`mlx/default_t2` and `mlx/default_t3` adapters, recurrent loop math, LiveCodeBench v6 60-problem selection and prompt/extraction logic, and reference scorecard). |
| `mlx-community/Qwen4-35B-A3B-4bit-text` | https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text | Apache-2.0 | The 4-bit MLX base weights (`a273992`) used for the looped-Qwen4 comparison on this Mac. |
| MLX and `mlx-lm` (Apple / `ml-explore`) | https://github.com/ml-explore/mlx , https://github.com/ml-explore/mlx-lm | MIT | Runtime (`mlx 0.32.5`) and Qwen4 MoE model code (`mlx-lm` PR `#2140` by `jundot`, commit `7b35ab57`) used in the looped-Qwen4 evaluation. |
| `jayyun98/Looped-Qwen4-35B-A3B-MLX` | https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX | Apache-2.0 / MIT | Read only, as structural reference showing an MLX loop wrapper around native Qwen4 layers fits on a 64 GB Mac. |

## Datasets, specifications, and prose style

| Source | Link | Licence / Notes | How it was used |
|---|---|---|---|
| GPQA Diamond (Rein et al.) | https://huggingface.co/datasets/Idavidrein/gpqa , https://github.com/idavidrein/gpqa | CC BY 4.0 (gated data card; no items published here) | Frozen 50-item slice for the paired end-to-end quality checkpoints. |
| IFEval (Zhou et al., Google Research) | https://huggingface.co/datasets/google/IFEval , https://github.com/google-research/google-research/tree/master/instruction_following_eval | Apache-2.0 | Frozen 100-prompt (154-instruction) slice for the paired end-to-end quality checkpoints, and (v1.1) all 541 prompts (834 instructions) for the MTP quality runs. |
| LiveCodeBench (`code_generation_lite`, `test6.jsonl`, rev `0fe84c39`, Jain et al.) | https://huggingface.co/datasets/livecodebench/code_generation_lite | MIT | 60-problem coding suite used in the separate looped-Qwen4 comparison. |
| Apple M3 Max specifications | — | — | Stated memory bus bandwidth (~400 GB/s) used for back-of-the-envelope bandwidth estimates. |
| Simon Willison, "details-summary" pattern | — | — | Inspired this repository's layered README style: plain prose on top, technical detail folded one level deep in `<details><summary>` blocks. |

## Benchmark and gate prompt texts

*(Prompt token IDs are frozen locally for our harness; their text sources are credited here.)*

| Suite / prompt | Tokens | Source & licence |
|---|---:|---|
| Benchmark `decode-short` | 128 | First 128 tokens of `llama.cpp` `src/llama-sampler.cpp` (MIT). |
| Benchmark `prefill-10k` / `decode-10k` | 10,000 | First 10,000 tokens of `llama.cpp` `tools/server/README.md` (MIT). |
| Benchmark / MTP `chat-story`, `chat-explain`, `chat-code` | 3 prompts | Original short prompts (story, CRISPR explanation, Python interval-merge function) rendered through Qwen4's chat template with thinking off (MIT). |
| Gate `factual` | 418 | Original factual summary of the Panama Canal's history written for this project (MIT). |
| Gate `poetry` | 307 | Original high-entropy verse written for this project (MIT). |
| Gate `code` | 800 | First 3,200 bytes (first 800 tokens) of `llama.cpp` `src/llama-batch.cpp` (MIT). |
| Gate `tool_call` | 948 | Original synthetic system prompt, four tool schemas, two tool calls with results, and follow-up request rendered through Qwen4's chat template with thinking off (MIT). |
| Gate `long3k` | 3,000 | First 3,000 tokens of `llama.cpp` `docs/function-calling.md` (MIT); exceeds the sparse-attention indexer's `top_k = 2048`. |
| Gate `long20k` / `long32k` | `long20k`: 20,480 prefill + 64 decode (20,544 fed tokens + 1 trailing next-token target ID = 20,545 IDs used) / `long32k`: 32,768 prefill + 64 decode (32,832 total IDs) | Concatenated `llama.cpp` documentation files (`build.md`, `autoparser.md`, `speculative.md`, `function-calling.md`, `ops.md`, `development/parsing.md`, `multimodal/tts.md`, `install.md`, `docker.md`, MIT). |

## Prompts used in v1.1

| Suite / prompt | Source & licence |
|---|---|
| Time-to-first-token cases | The 50-token prompt is the first 50 tokens of the `decode-short` text (`llama.cpp` `src/llama-sampler.cpp`, MIT); the 10,000-token prompt is the `prefill-10k` text (`llama.cpp` `tools/server/README.md`, MIT). |
| One-slot prompt-cache reproducer (`tools/s3a-repro/`) | Synthetic, generated from made-up syllables with a fixed random seed (MIT, this repository). No private text. The 8-request real-agent run in the README used private prompts of a local coding agent; only counts are published. |

## Tools and AI contributors

Patch authorship here matches the `Written-by:` trailers in `patches/llama.cpp-b12973/`, `patches/llama.cpp-v1.2.0/` and `tools/qwen4-dump/`.

| Contributor | Role |
|---|---|
| Prime Agent (Prime Intellect) | Agent harness everything ran inside. |
| GPT-6.2 Astra (OpenAI) | **Kernel patch author:** wrote all **21 kept Metal kernel patches** (`0001`–`0018` from 44 unique exact-lane candidates in 51 runs on `UD-Q4_K_XL`; `0019`–`0021` from 6 candidates on `UD-IQ4_XS`; `Written-by: GPT-6.2 Astra (OpenAI)`) without touching the GPU; also reviewed the initial correctness-gate design and designed the numerical-lane shadow/whole-model calibration protocols. |
| Claude Sonnet 5.5 (Anthropic) | **Verification and loop-harness author:** wrote `llama-qwen4-dump` (`tools/qwen4-dump/`, `0001`–`0003`, `Written-by: Claude Sonnet 5.5 (Anthropic)`), the exact-lane comparator, and the automated loop runner; reviewed the adapted quality harness; for `v1.1`, changed the harness to take a model profile (`UD-IQ4_XS`), a `--model` option and time-to-first-token cases for the benchmark runner (reviewed by Gemini 4 Neon). |
| GPT-6.1 Terra (OpenAI) | **Adversarial reviewer and quality-harness author:** adapted the GPQA/IFEval quality harness to `llama-server` and ran adversarial code reviews of `llama-qwen4-dump`, the MTP reference suite, and the loop runner (two rounds); for `v1.1` reviewed the new text (the README, the numbers against their sources, the patch series) and rechecked the corrections. |
| Gemini 4 Neon (Google) | **Adversarial reviewer and repo writer:** reviewed the correctness-gate design, the loop runner, and the numerical-lane design and enablement packages; drafted the `v1.0.x` public repository; for `v1.1` reviewed the `UD-IQ4_XS` harness changes, the benchmark-runner changes and the six `UD-IQ4_XS` candidates (static review, before they were gated). |
| Claude (Anthropic) | **Orchestration:** project planning, coordination, baseline/profiling/checkpoint/looped-Qwen4 execution, and decisions with Chris; for `v1.1` also the `v1.2.0` rebase and measurement runs, the 541-prompt IFEval runs, the one-slot cache tests, and the text of the `v1.1` update. |
