# Qwen4 Metal kernel patches for llama.cpp b12973 (`59b716523`)

A series of **18 exact-lane patches** to [llama.cpp](https://github.com/ggml-org/llama.cpp) at commit `59b716523` (build `b12973`, 2026-12-03, four commits after Qwen4 support merged in PR `#33626`) that speed up Qwen4-35B-A3B (`UD-Q4_K_XL`) on an M3 Max (64 GB). Across our finite gate fixtures, the checked logit rows and specified MTP artifacts matched stock `59b716523` at the same shapes.

- **Base:** commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523` (`b12973`).
- **Reproducible tree hash (18 patches applied to `59b716523`):** `aeafc55cbeeab806fb2be4e77291d418439c08d0`.
- **Files touched (14 files, all under `ggml/src/ggml-metal/`):**
  - Host encoding & pipelines: `ggml-metal-common.{cpp,h}`, `ggml-metal-device.{cpp,h}`, `ggml-metal-impl.h`, `ggml-metal-ops.cpp`
  - Metal shaders: `kernels/argsort.metal`, `kernels/common.h`, `kernels/gated_delta_net.metal`, `kernels/mul_mm.metal`, `kernels/mul_mv.metal`, `kernels/norm.metal`, `kernels/ssm.metal`, `kernels/unary.metal`
- **Untouched:** model graph (`src/models/qwen4exp.cpp`), sampler, tokenizer, server, weights, and precision. No benchmark timing hooks are included in this series.
- **Authorship:** all 18 patches carry `Candidate:`, `Lane: exact`, and `Written-by: GPT-6.2 Astra (OpenAI)` trailers. Each patch message records the paired 5-pair gain measured against the build immediately before it.
- **License:** modifies MIT-licensed `llama.cpp`; `LICENSE-LLAMA.CPP` in this folder keeps `llama.cpp`'s copyright and MIT notice.

## How to apply and build

```bash
./patches/llama.cpp-b12973/apply.sh ./llama.cpp ./build-qwen4-metal
```

The script resolves both paths relative to your current directory, clones upstream `llama.cpp` (or uses an existing clean checkout), creates branch `qwen4-tuned-b12973` at `59b716523`, applies patches `0001`–`0018` in order with `git am`, and builds `llama-server` in Release mode (set `APPLY_TARGETS="llama-server llama-cli llama-bench"` to build the extra binaries too). The built server lands at `./build-qwen4-metal/bin/llama-server`. Note that `llama.cpp`'s build number is `git rev-list --count HEAD`: `+llama.cpp-b12973` names the pinned upstream base, while the patched server normally reports `build 12991` (12,973 + 18 patch commits, with a `git am`-dependent short hash; not a newer upstream release; adding the 3 optional `tools/qwen4-dump/` patches adds 3 more commits to `12994`, and shallow clones report different counts).

## Patch list (in apply order)

| # | Patch | Area | Qualifying paired gain vs base (5 pairs) |
|---:|---|---|---|
| 01 | `astra-001-half-open-barriers` | Barriers | prefill-10k **+0.57 ± 0.08 %** *(short noisy)* |
| 02 | `astra-002-hc-scale-silu` | Hyper-connections | decode-10k **+1.29 ± 0.22 %**, MTP **+1.16 ± 0.33 %** *(short noisy)* |
| 03 | `astra-007-ssm-decode-rows` | Linear attn / SSM | decode-short **+3.73 ± 0.23 %** *(10k noisy)* |
| 04 | `astra-008-q8-short-k` | Hyper-connections | decode-short **+1.49 ± 0.40 %** *(noisy)*, decode-10k **+1.20 ± 0.31 %** |
| 05 | `astra-010-gdn-input-gates` | Linear attn / GDN | prefill-10k **+0.34 ± 0.06 %** |
| 06 | `astra-012-ssm-small-batch` | Linear attn / SSM | decode-mtp **+2.80 ± 0.30 %** *(short, 10k noisy)* |
| 07 | `astra-013-moe-q5k-paired-rows` | MoE experts | decode-short **+1.84 ± 0.45 %** *(noisy)*, decode-10k **+1.41 ± 0.30 %**, MTP **+2.54 ± 0.17 %** |
| 08 | `astra-014-hc-q8-scale-silu` | Hyper-connections | decode-short **+1.53 ± 0.20 %**, decode-10k **+1.71 ± 0.42 %** *(noisy)* |
| 09 | `astra-017-hc-gate-pre` | Hyper-connections | decode-short **+1.33 ± 0.26 %**, decode-10k **+2.26 ± 0.59 %** *(noisy)* |
| 10 | `astra-019-expert-map-histogram` | MoE prefill map | prefill-10k **+0.73 ± 0.06 %** |
| 11 | `astra-020-gdn-row-pair` | Linear attn / GDN | prefill-10k **+2.11 ± 0.15 %** *(decode & MTP noisy; kernel runs only for `n_tokens > 1`)* |
| 12 | `astra-023-moe-shared-add` | MoE tail | decode-mtp **+1.63 ± 0.37 %** *(10k noisy)* |
| 13 | `astra-024-moe-reuse-id-map` | MoE prefill map | prefill-10k **+0.66 ± 0.06 %** *(10k noisy)* |
| 14 | `astra-025-concat-state-conv` | Linear attn / SSM | decode-short **+2.26 ± 0.28 %** *(10k noisy)* |
| 15 | `astra-029-moe-map-rank` | MoE prefill map | prefill-10k **+0.52 ± 0.05 %** *(short noisy)* |
| 16 | `astra-031-norm-gate-hc` | Linear attn / GDN | prefill-10k **+0.41 ± 0.03 %** *(10k noisy)* |
| 17 | `astra-033-f32-router-row-partials` | MoE router | decode-short **+0.96 ± 0.30 %** *(10k noisy)* |
| 18 | `astra-039-beta-alpha-gate-epilogue` | Linear attn / GDN | decode-10k **+0.92 ± 0.26 %** *(short noisy)* |

## Cumulative speed vs stock `59b716523`

Two 10-pair alternating runs on **all 18 patches (`7521efd5e9ae`)** plus our clean 17-patch milestone (`c17626c717ee`)—all on an M3 Max (64 GB), AC 140 W, `UD-Q4_K_XL`, `-c 16384 -np 1`, 10 counted pairs + 1 warm-up pair against stock `59b716523` (`8b017e5d6`). Together they give about **+15–17 %** single-stream decode (both 18-patch runs noisy on decode), **+5.40 ± 0.13 %** 10k prefill (clean 2026-12-11 run; consistent with `c17626c71`'s +5.50 %, since patch 18 is decode-only), and **+6.4 % to +8.1 %** MTP depth-1 chat decode (observed range across the two 18-patch runs, not a confidence interval: stock MTP mean shifted from 73.47 on 12-08 and 72.95 on 12-10 to 74.39 tok/s on 12-11, while tuned means were 78.8–79.1 tok/s across the 17-patch 12-08 run [79.02] and the 18-patch 12-10/12-11 runs [78.82 / 79.11]; compared across two separate runs against stock without MTP at 59.0 tok/s on 2026-12-04 at `-c 12288`, that is about +34 %, mostly from turning on stock MTP).

**All 18 patches — run 2 (`2026-12-11`, `quiet: clear`, 0 monitor events; two earlier attempts aborted by other processes and not counted; prefill and MTP clean, both decode cases noisy with one 72.05 tok/s tuned outlier at 10k):**

| Case | Stock mean / median (CV) | All 18 patches mean / median (CV) | Mean paired gain ± SE | Post-hoc median per-pair gain |
|---|---:|---:|---:|---:|
| Short decode (128 → +256 tok) | 59.11 / 58.93 (1.07 %) | 69.40 / 69.33 (1.14 %) | **+17.42 ± 0.64 %** *(noisy)* | +17.40 % |
| 10k decode (10k → +128 tok) | 58.08 / 58.21 (1.74 %) | 67.19 / 66.55 (2.74 %) | **+15.73 ± 1.42 %** *(noisy)* | +14.35 % |
| 10k prefill (10k prompt) | 1,006.8 / 1,006.3 (0.16 %) | 1,061.2 / 1,061.8 (0.39 %) | **+5.40 ± 0.13 %** *(clean)* | +5.41 % |
| MTP decode (depth 1, 3 chat prompts × 384 tok) | 74.39 / 74.30 (0.86 %) | 79.11 / 79.10 (0.49 %) | **+6.36 ± 0.21 %** *(clean)* | +6.45 % |

**All 18 patches — run 1 (`2026-12-10`; ALL 4 cases flagged noisy — base CV 1.84–5.20 %, 6 download-like 7.2–10.1 MB/s network events in pair 1 discarded/rerun, slow stock arms e.g. 869.05 tok/s prefill; post-hoc median shown beside pre-specified mean ± SE as a descriptive robustness check):**

| Case | Stock mean / median (CV) | All 18 patches mean / median (CV) | Mean paired gain ± SE | Post-hoc median per-pair gain |
|---|---:|---:|---:|---:|
| Short decode (128 → +256 tok) | 59.36 / 59.50 (1.84 %) | 68.81 / 68.49 (1.42 %) | **+15.93 ± 0.62 %** *(noisy)* | +15.63 % |
| 10k decode (10k → +128 tok) | 57.54 / 57.58 (2.24 %) | 66.74 / 66.48 (1.46 %) | **+16.02 ± 0.83 %** *(noisy)* | +15.83 % |
| 10k prefill (10k prompt) | 963.0 / 985.4 (5.20 %) | 1,029.6 / 1,043.7 (3.72 %) | **+7.09 ± 1.66 %** *(noisy)* | +5.57 % |
| MTP decode (depth 1, 3 chat prompts × 384 tok) | 72.95 / 73.17 (2.50 %) | 78.82 / 79.03 (1.01 %) | **+8.08 ± 0.68 %** *(noisy)* | +7.79 % |

**Previous clean milestone — patches 1–17 (`c17626c717ee`, measured 2026-12-08, 10 quiet pairs, zero noisy flags):**

| Case | Stock `59b716523` | Patches 1–17 (`c17626c717ee`) | Paired gain ± SE |
|---|---:|---:|---:|
| Short decode (128 → +256 tok) | 59.08 tok/s | **67.82 tok/s** | **+14.81 ± 0.29 %** |
| 10k decode (10k → +128 tok) | 57.39 tok/s | **65.90 tok/s** | **+14.83 ± 0.39 %** |
| 10k prefill (10k prompt) | 1,005.1 tok/s | **1,060.4 tok/s** | **+5.50 ± 0.03 %** |
| MTP decode (depth 1, 3 chat prompts × 384 tok) | 73.47 tok/s | **79.02 tok/s** | **+7.55 ± 0.18 %** |

## What was checked and what was not

- **Checked (all 18 patches, M3 Max 64 GB, `UD-Q4_K_XL`, `-np 1`):** the checked logit rows and specified MTP artifacts matched stock `59b716523` for our 31 fixed-text fixtures at the same shapes across two separate launches (62 comparisons: 17 main fixtures covering `-ub` 1, 2, 3, 4, 5, 8, 9, 16, 31, 32, 33, server-shaped prefill up to 512, and a 3,000-token sparse-indexer prompt; plus 14 MTP fixtures at depths 1 and 2 compared against same-shape stock MTP); 20k and 32k long-context checkpoints matched stock on all 65/65 checked logit rows (the last prefill row plus 64 decoded rows); and `llama-server -c 65536 -np 1` thinking-off GPQA 50 (37/50) and IFEval 100 (79/100) matched stock on 50/50 GPQA answers and 100/100 IFEval responses.
- **Not checked / not claimed:** no equality between MTP and non-MTP decoding is claimed (stock MTP already diverged from non-MTP after ~170 tokens in our greedy smoke test because verification runs multi-row batches). Untested: inputs, prompt positions, or batch shapes outside those fixed fixtures; MTP depth 3+; multi-slot serving (`-np > 1`); thinking-on quality on patches 11–18 (checked at patch 10 `a03e42f80787` only, where 50/50 GPQA and 100/100 IFEval responses matched stock); tuned MTP-on answer quality (GPQA/IFEval); vision (`mmproj-BF16.gguf`); other quants (`UD-IQ4_XS`, `UD-IQ4_NL`, `UD-Q4_K_M`, BF16); or Apple Silicon chips other than M3 Max. Full tables and caveats are in [docs/results.md](../../docs/results.md).
