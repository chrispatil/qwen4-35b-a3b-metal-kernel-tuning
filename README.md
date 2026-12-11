# Qwen4-35B-A3B Metal Kernel Tuning

I am a hobbyist, not a GPU programmer. This repository documents an experiment on my M3 Max MacBook Pro (64 GB unified memory): running an automated AI loop to speed up the Metal GPU kernels—the small programs a Mac's graphics chip runs thousands of copies of at once—inside [llama.cpp](https://github.com/ggml-org/llama.cpp) (commit `59b716523`, build `b12973`, MIT-licensed) for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

Qwen4-35B-A3B is a **Mixture-of-Experts (MoE)** model with 35 billion total parameters (~3 billion active per token, or word piece). Most of its 40 layers (30 of them) use **linear attention**—a recurrent layer that keeps a fixed-size running state instead of re-reading every earlier token—while the other 10 layers use **sparse attention**, which picks the top 2,048 earlier tokens to attend to. Every layer also mixes four parallel hidden streams through **hyper-connections**, a built-in **Multi-Token Prediction (MTP)** head can guess tokens ahead for the main model to check at once, and an 11.5 GB **Engram** lookup table holds per-layer token embeddings. I serve it using Unsloth's [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 4-bit quantised weights—weights shrunk to fewer bits per number so they fit in memory and read faster (24.72 GB shard 1 + 11.5 GB engram shard 2)—with one request slot (`-np 1`) and `llama.cpp`'s default on-demand memory-mapped engram (`--lazy-mode auto`).

The release patch series holds **18 kept Metal kernel patches** out of **51 candidate runs** (44 unique ideas), touching only files under `ggml/src/ggml-metal/`. Across two 10-pair stock-versus-head runs on all 18 patches, single-stream decode (generating one token at a time) is about **15–17 % faster** (both runs noisy on decode), 10k prefill (reading the prompt in one batch) is **+5.4 % faster** (clean run), and MTP depth-1 chat decode is **+6.4 % to +8.1 % faster** ([see the noise flags, both runs, and the clean 17-patch +14.8 % / +5.5 % / +7.6 % milestone below](#headline-results-and-compatibility)). Every kept patch sits on our **exact lane**: on an M3 Max (64 GB) with `UD-Q4_K_XL` and one request slot (`-np 1`), the checked logit rows and specified MTP artifacts matched stock `59b716523` for our 31 fixed fixtures at the same shapes, plus 20k/32k checkpoints and our GPQA/IFEval quality checkpoint.

---

## Headline results and compatibility

We have **two** 10-pair stock-versus-head cumulative runs on **all 18 patches (`7521efd5e`)**—run 1 on **2026-12-10** and run 2 on **2026-12-11** (two attempts before run 2 were aborted by other processes and not counted)—plus our earlier **clean** 10-pair milestone on **patches 1–17 (`c17626c71`, 2026-12-08, zero noisy flags)**. All three ran on the same **M3 Max 64 GB**, 140 W AC power, single stream (`-np 1`), `-c 16384`, `UD-Q4_K_XL`, 10 alternating pairs plus 1 discarded warm-up pair against stock `llama.cpp` `59b716523` (with the inert `qwen4-dump` build base `8b017e5d6`).

**Noise flags (both 18-patch runs):**
- **2026-12-11 (run 2, `quiet: clear`, 0 monitor events):** **10k prefill and MTP depth-1 are clean** (within both noise limits), while **both decode cases are still flagged noisy** (base CV 1.07 % / 1.74 %, SE > 0.40 %; 10k decode also had one tuned-head outlier at 72.05 tok/s, giving a +26.53 % pair ratio).
- **2026-12-10 (run 1):** **all four cases flagged noisy** (base CV 1.84–5.20 %, SE 0.62–1.66 %; the quiet monitor logged 6 download-like network receive events of 7.2–10.1 MB/s during pair 1 whose pairs were discarded and rerun, yet several counted stock arms still came in slow, e.g. stock prefill 869.05 tok/s in one pair).

Taking the two 18-patch runs together (reporting pre-specified paired mean ± SE, with post-hoc median per-pair gains—chosen after seeing noisy runs as a descriptive robustness check with no uncertainty interval—alongside):

- **Single-stream decode (short & 10k): about +15–17 %** *(both 18-patch runs noisy on decode)*:
  - **Short decode (128 → +256 tok):** **2026-12-11 +17.42 ± 0.64 %** (*noisy*, base CV 1.07 %; post-hoc median +17.40 %, median 58.93 → 69.33 tok/s) | **2026-12-10 +15.93 ± 0.62 %** (*noisy*, base CV 1.84 %; post-hoc median +15.63 %, median 59.50 → 68.49 tok/s)
  - **10k decode (10k → +128 tok):** **2026-12-11 +15.73 ± 1.42 %** (*noisy*, base CV 1.74 %; post-hoc median +14.35 %, median 58.21 → 66.55 tok/s) | **2026-12-10 +16.02 ± 0.83 %** (*noisy*, base CV 2.24 %; post-hoc median +15.83 %, median 57.58 → 66.48 tok/s)
- **10k prefill (10,000-token prompt): +5.40 ± 0.13 %** on the **clean 2026-12-11 run** (base CV 0.16 %, median 1,006.3 → 1,061.8 tok/s)—consistent with our clean 17-patch run's +5.50 ± 0.03 %, since patch 18 is decode-only (the noisy 2026-12-10 run measured +7.09 ± 1.66 % mean / +5.57 % post-hoc median, 985.4 → 1,043.7 tok/s).
- **MTP depth-1 chat decode (3 chat prompts × 384 tok, thinking off): +6.4 % to +8.1 %** *(observed range across the two 18-patch runs, not a confidence interval)* — **2026-12-11 +6.36 ± 0.21 %** (*clean*, base CV 0.86 %, mean 74.39 → 79.11 tok/s, median 74.30 → 79.10) vs **2026-12-10 +8.08 ± 0.68 %** (*noisy*, base CV 2.50 %, mean 72.95 → 78.82 tok/s, post-hoc median +7.79 %, median 73.17 → 79.03). The two runs disagree by more than their SEs: **stock MTP mean measured higher on 2026-12-11 (74.39 tok/s vs 73.47 on 12-08 and 72.95 on 12-10), while tuned means sat in 78.8–79.1 tok/s across those three milestones** (79.02 on 12-08 with 17 patches `c17626c71`, 78.82 on 12-10 and 79.11 on 12-11 with all 18 patches `7521efd5e`; cause of the shift not established). We report both runs rather than picking the larger number.
- **Tuned head with MTP depth 1 vs stock without MTP (two separate runs, not one paired measurement):** tuned means with MTP depth 1 reached **78.8–79.1 tok/s** on the three chat prompts across those three cumulative runs (`-c 16384`: 79.02 with 17 patches on 12-08; 78.82 and 79.11 with all 18 patches on 12-10 and 12-11), compared with **59.0 tok/s** for unmodified stock *without* MTP on the same three prompts in our separate Phase 1 baseline (2026-12-04, `-c 12288`)—about **+34 %** faster overall, **most of which comes from turning on stock `llama.cpp`'s built-in MTP** (stock with MTP depth 1 already ran at ~73–74 tok/s on these prompts). Treat this as a comparison across two separate runs, not a single paired measurement.
- **Previous clean milestone — patches 1–17 (`c17626c71`, 2026-12-08, 10 quiet pairs, zero noisy flags):** short decode **59.08 → 67.82 tok/s (+14.81 ± 0.29 %)**, 10k decode **57.39 → 65.90 tok/s (+14.83 ± 0.39 %)**, 10k prefill **1,005.1 → 1,060.4 tok/s (+5.50 ± 0.03 %)**, MTP depth-1 chat decode **73.47 → 79.02 tok/s (+7.55 ± 0.18 %)**. (Patch 18 itself measured +0.92 ± 0.26 % on 10k decode and +1.09 ± 0.43 % [noisy] on short decode over patch 17.)
- **Quality checkpoint on all 18 patches (`7521efd5e`, `llama-server -c 65536 -np 1`, MTP off, thinking off, pinned seeds):** **PASS** — GPQA Diamond 50 **37/50** vs stock 37/50, IFEval 100 **79/100** (131/154 instructions) vs stock 79/100, **0 discordant items**, and **50/50 GPQA answers + 100/100 IFEval responses matched stock byte for byte** (finite sampled checkpoint, not a proof of general quality). Thinking on at `low` effort was checked at patch 10 (`a03e42f80`): GPQA **44/50** vs 44/50, IFEval **80/100** vs 80/100, 50/50 and 100/100 identical responses; not re-run on patches 11–18.

### Compatibility table

| Patch series | `llama.cpp` base | Decode gain (short / 10k) | Prefill gain (10k) | MTP depth-1 gain (chat) | Correctness & quality |
|---|---|---|---|---|---|
| [`patches/llama.cpp-b12973/`](patches/llama.cpp-b12973/README.md) (18 patches, unchanged since `v1.0.0`; current release `v1.0.1+llama.cpp-b12973`) | `59b716523` (`b12973`) | ~+15–17 % across 2 noisy 18-patch runs *(12-11: +17.42 % / +15.73 %; 12-10: +15.93 % / +16.02 %; clean 17-patch: +14.81 % / +14.83 %)* | **+5.40 %** *(clean 12-11; noisy 12-10: +7.09 % mean / +5.57 % med; clean 17-patch: +5.50 %)* | **+6.4 % to +8.1 %** *(clean 12-11: +6.36 %; noisy 12-10: +8.08 %; clean 17-patch: +7.55 %)* | Checked logit rows & MTP artifacts matched stock on 62/62 fixture comparisons + 20k/32k (all 18 patches); GPQA 37/50 & IFEval 79/100 PASS |

*(Gains are paired comparisons on an M3 Max 64 GB, single stream `-np 1`, `UD-Q4_K_XL`. Exact scope—and everything not tested, including other quants, other Macs, MTP depth 3+, and multi-slot serving—is in [Correctness checking and honest blind spots](#correctness-checking-and-honest-blind-spots).)*

<details>
<summary>Full 10-pair cumulative tables (both 18-patch runs + 17-patch clean run) and where a decode token's time goes</summary>

**All 18 patches — run 2 (`20261211T081004Z`, head `7521efd5e` vs stock `59b716523`/`8b017e5d6`, `-c 16384 -np 1`, `UD-Q4_K_XL`, 10 counted pairs + 1 warm-up pair, `quiet: clear`, 0 monitor events; prefill and MTP clean, both decode cases noisy with one 72.05 tok/s tuned outlier at 10k):**

| Case | Stock mean / median (CV) | Tuned `7521efd5e` mean / median (CV) | Mean paired gain ± SE | Post-hoc median per-pair gain |
|---|---:|---:|---:|---:|
| Short decode (128 → +256) | 59.11 / 58.93 (1.07 %) | 69.40 / 69.33 (1.14 %) | **+17.42 ± 0.64 %** *(noisy)* | +17.40 % |
| 10k decode (10k → +128) | 58.08 / 58.21 (1.74 %) | 67.19 / 66.55 (2.74 %) | **+15.73 ± 1.42 %** *(noisy)* | +14.35 % |
| 10k prefill (10k prompt) | 1,006.8 / 1,006.3 (0.16 %) | 1,061.2 / 1,061.8 (0.39 %) | **+5.40 ± 0.13 %** *(clean)* | +5.41 % |
| MTP depth-1 chat decode | 74.39 / 74.30 (0.86 %) | 79.11 / 79.10 (0.49 %) | **+6.36 ± 0.21 %** *(clean)* | +6.45 % |

**All 18 patches — run 1 (`20261210T023407Z`, same binaries/settings; ALL 4 cases flagged noisy — base CV 1.84–5.20 %, 6 network events discarded/rerun; post-hoc median shown beside pre-specified mean ± SE as a descriptive robustness check):**

| Case | Stock mean / median (CV) | Tuned `7521efd5e` mean / median (CV) | Mean paired gain ± SE | Post-hoc median per-pair gain |
|---|---:|---:|---:|---:|
| Short decode (128 → +256) | 59.36 / 59.50 (1.84 %) | 68.81 / 68.49 (1.42 %) | **+15.93 ± 0.62 %** *(noisy)* | +15.63 % |
| 10k decode (10k → +128) | 57.54 / 57.58 (2.24 %) | 66.74 / 66.48 (1.46 %) | **+16.02 ± 0.83 %** *(noisy)* | +15.83 % |
| 10k prefill (10k prompt) | 963.0 / 985.4 (5.20 %) | 1,029.6 / 1,043.7 (3.72 %) | **+7.09 ± 1.66 %** *(noisy)* | +5.57 % |
| MTP depth-1 chat decode | 72.95 / 73.17 (2.50 %) | 78.82 / 79.03 (1.01 %) | **+8.08 ± 0.68 %** *(noisy)* | +7.79 % |

**Previous clean 10-pair milestone (`20261208T095125Z`, patches 1–17 `c17626c71` vs stock `59b716523`/`8b017e5d6`, zero noisy flags):**

| Case | Stock `59b716523` (CV) | Tuned `c17626c71` (CV) | Paired gain ± SE |
|---|---:|---:|---:|
| Short decode (128 → +256) | 59.08 tok/s (0.65 %) | **67.82 tok/s** (0.75 %) | **+14.81 ± 0.29 %** |
| 10k decode (10k → +128) | 57.39 tok/s (0.61 %) | **65.90 tok/s** (0.94 %) | **+14.83 ± 0.39 %** |
| 10k prefill (10k prompt) | 1,005.1 tok/s (0.09 %) | **1,060.4 tok/s** (0.08 %) | **+5.50 ± 0.03 %** |
| MTP depth-1 chat decode | 73.47 tok/s (0.33 %) | **79.02 tok/s** (0.43 %) | **+7.55 ± 0.18 %** |

**Where the decode time goes (non-quiet command-buffer profile, directional shares only):**

| Per single-token decode (128-tok context) | Stock `59b716523` (2026-12-04) | Tuned 8 keeps `ed51ea530` (2026-12-06) |
|---|---:|---:|
| Wall time per token | 16.5 ms | 14.9 ms |
| GPU busy | 15.7 ms | 14.0 ms |
| GPU idle between tokens | 0.59 ms | 0.66 ms |
| Dispatches (encoded nodes / fused groups) | 2,179 | 1,930 |
| Memory barriers | 1,391 | 1,172 |

On stock, ~5,386 graph nodes became ~2,179 GPU dispatches separated by ~1,391 memory barriers—meaning the GPU drained roughly every 11 µs. Large matrix multiplications (`result_output` `q6_K` at ~400 GB/s, `linear_attn_qkvz` `q8_0` at 2.01 ms, `linear_attn_out` `q8_0` at 0.89 ms) were already near memory-bus saturation, while ~1,400 tiny elementwise, norm, and hyper-connection dispatches took ~5 ms isolated (~1/3 of a token). Prefill (~1,000 tok/s across 20 chunks of ~500 tokens) was compute-bound in dense `MUL_MAT` (37 %), MoE `MUL_MAT_ID` (33 %), `FLASH_ATTN_EXT` (14 %), and `GATED_DELTA_NET` (6 %). A profile refresh on the final 18-keep head has not yet been taken.

</details>

---

## Why I tried this

After tuning Inkling 2 Mini on Strata ([`inkling-2-mini-metal-kernel-tuning`](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning)), I wanted to see what the same correctness-gated AI loop could win on `llama.cpp`'s brand-new Metal support for Qwen4-35B-A3B (`PR #33626`, merged 2026-12-03). A rough estimate before writing any code suggested real headroom: `UD-Q4_K_XL`'s main weight file is 24.72 GB for 35B parameters (~5.6 bits per weight), so ~3B active parameters is roughly ~2.1 GB of weight reads per generated token (estimate, not measured). At stock `llama.cpp`'s 59 tok/s, that is only ~125 GB/s—less than a third of an M3 Max's stated 400 GB/s memory bus (Apple's spec). Our command-buffer profile confirmed why: the big matrix multiplications were already fast, but every token fired **~2,179 small GPU dispatches** across **~1,391 serial memory barriers** (points where the GPU waits for one step to finish before starting the next), plus poorly packed launch grids on small recurrent and gate steps.

---

## How the loop works

The workflow borrows the pattern—not the code—from Andrej Karpathy's [`autoresearch`](https://github.com/karpathy/autoresearch) and our earlier Inkling loop. Different AI models handled separate roles—writing patches without touching the GPU, building the gate tool and runner, reviewing code, orchestrating runs, and drafting these docs (see [CREDITS.md](CREDITS.md) for the model-by-model list).

One Python runner owns the MacBook's GPU so nothing competes on the memory bus. For every queued patch, it builds `llama-server` and our diagnostic dump binary in an isolated worktree, checks that the diff stays inside `ggml/src/ggml-metal/`, runs our **exact-lane gate** (62 comparisons against stock `59b716523` across two launches), and then runs a **paired alternating benchmark** against the current head (1 warm-up pair + 5 counted pairs across short decode, 10k decode, 10k prefill, and MTP depth-1 chat decode at `-c 16384 -np 1`) under quiet-Mac monitoring. A patch is kept only if at least one case gains **`> 3 standard errors` (SE) and `> 0.3 %`**, with no case losing **`> 3 SE` and `> 1.0 %`**. Non-kept runs with any noisy case (`SE > 0.40 %` or base `CV > 1.0 %`) are held as `noisy-revert` so promising ideas can be re-measured at 10 pairs. Full details are in [docs/measurement.md](docs/measurement.md).

<details>
<summary>Runner pipeline, allowed files, and cycle timings</summary>

1. **Patch intake:** rejects any diff touching files outside `ggml/src/ggml-metal/` (no edits to `src/models/qwen4exp.cpp`, sampler, tokenizer, server, or weights).
2. **Incremental build:** CMake Release build of `llama-server` and `llama-qwen4-dump` (~43–45 s).
3. **Exact-lane gate vs unmodified stock `59b716523`:** 17 main fixtures + 14 MTP fixtures run twice across separate launches (62 comparisons of checked logit rows and specified MTP artifacts, zero non-finite values, exact metadata match; ~5.5–6.0 min).
4. **Paired alternating benchmark:** 1 warm-up pair + 5 counted pairs (~17–18 min; 10-pair re-runs ~26 min) across `decode-short`, `decode-10k`, `prefill-10k`, and `decode-mtp` (exact output token-ID equality enforced on every prompt).

Total cycle for a passing 5-pair candidate: ~24–25 minutes.

</details>

---

## What we tried, by idea

Rather than a chronological diary, all **44 unique candidates** (**51 runs**: **18 kept**, **26 non-kept**) are grouped below into **five idea families**, ordered by logical dependency and complexity. Failed attempts sit beside wins—they show where M3 Max hardware limits already bite.

> **Important:** every per-patch gain below was timed against the build immediately before it, **not** against stock `llama.cpp`. Per-patch percentages do **not** add up. Full tables with every base commit and every noise flag live in [docs/results.md](docs/results.md).

### 1. Command-buffer barriers and host scheduling

**The idea:** Before submitting GPU work, `llama.cpp` checks whether two operations touch overlapping memory to decide if they can run side by side without waiting at a memory barrier. Its overlap check treated two buffers that merely touched edge to edge as conflicting, which could force an unnecessary barrier and pause an entire batch of parallel work.

**What worked (1 kept):** Treating touching memory ranges as non-overlapping (**patch 1**) won **+0.57 ± 0.08 %** on 10k prefill (short decode was noisy at +0.17 ± 0.65 %; 10k decode +0.25 ± 0.34 %).

**What failed and why:** Two host-side encoding cleanups—indexing the fusion lookup table (tested three times, including a 10-pair re-run: +0.24 ± 0.36 % short, +0.35 ± 0.36 % 10k) and skipping unused command-buffer planning work (+0.30 ± 0.31 % short)—did not beat noise. Our profile showed the CPU already finished encoding while the GPU was busy, leaving only ~0.6 ms of idle time between tokens.

<details>
<summary>Kept patch and failed attempts in barriers & host scheduling (kernel details)</summary>

- **Kept:** `astra-001-half-open-barriers` (#01, `ggml-metal-common.cpp` half-open interval test `[a, b)` vs `[b, c)`): **prefill-10k +0.57 ± 0.08 %**; short +0.17 ± 0.65 % *(noisy)*, 10k +0.25 ± 0.34 %, MTP −0.10 ± 0.27 % (vs `8b017e5d6`).
- **Not kept:** `astra-006-index-fusion-table` (3 runs; 10-pair re-run: +0.24 ± 0.36 % short, +0.35 ± 0.36 % 10k, `noisy-revert`); `astra-021-skip-unused-cb-plan` (+0.30 ± 0.31 % short, +0.63 ± 0.31 % MTP, `noisy-revert`).

</details>

### 2. Hyper-connection mixers and fusions

**The idea:** Qwen4 runs four parallel hidden streams through every layer and mixes them twice per layer—80 small serial chains per generated token. Stock `llama.cpp` ran each tiny step (scale, activation, small gate projection, stream mix) in its own GPU launch with a barrier between steps, and on the small gate projection it left three out of four **SIMD groups** (32 GPU lanes working in lockstep) sitting idle.

**What worked (4 kept, collapsing the chain step by step):**
- Merging the rescaling and activation steps into one launch (**patch 2**) won **+1.29 ± 0.22 %** on 10k decode and **+1.16 ± 0.33 %** on MTP (short decode +1.23 ± 0.56 %, noisy).
- Putting the idle SIMD groups to work on separate output rows in the small gate projection (**patch 4**) won **+1.49 ± 0.40 %** *(noisy)* on short decode and **+1.20 ± 0.31 %** on 10k decode.
- Folding the rescaling and activation straight into the end of the preceding mixer projection (**patch 8**) removed ~80 launches and ~80 barriers per token for another **+1.53 ± 0.20 %** on short decode and **+1.71 ± 0.42 %** *(noisy)* on 10k decode.
- Merging the small gate projection with the four-stream pre-mix (**patch 9**) removed ~80 more launches and barriers for another **+1.33 ± 0.26 %** on short decode and **+2.26 ± 0.59 %** *(noisy)* on 10k decode.

**What failed and why:** Reshaping the standalone mix launch grids (−1.15 ± 0.52 % short, noisy) and three attempts to merge the *post*-mix step into neighbouring operations—including a clean 10-pair re-run merging it with layer normalisation (−0.23 ± 0.20 % short / +0.47 ± 0.27 % 10k)—all failed to beat noise. Pairing two gate outputs inside patch 9's fused kernel regressed 10k decode by **−2.47 ± 0.34 %** (measured regression; cause not separately profiled).

<details>
<summary>Kept patches and failed attempts in hyper-connections (kernel details)</summary>

- **Kept:**
  - `astra-002-hc-scale-silu` (#02, fuse `SCALE(1/hc)` + low-rank `SILU`): **10k +1.29 ± 0.22 %**, **MTP +1.16 ± 0.33 %**, short +1.23 ± 0.56 % *(noisy)* (vs `29ee947a0`).
  - `astra-008-q8-short-k` (#04, 4 independent row pairs/group in `K ≤ 256` `Q8_0` `hc_gate` matvec): **short +1.49 ± 0.40 %** *(noisy)*, **10k +1.20 ± 0.31 %** (vs `7f95ec28d`).
  - `astra-014-hc-q8-scale-silu` (#08, fold `SCALE` + `SILU` into `Q8_0` mixer matvec store): **short +1.53 ± 0.20 %**, **10k +1.71 ± 0.42 %** *(noisy)* (vs `5634c4a94`).
  - `astra-017-hc-gate-pre` (#09, fuse `Q8_0` `hc_gate` matvec + gated 4-stream `DSV4_HC_PRE`): **short +1.33 ± 0.26 %**, **10k +2.26 ± 0.59 %** *(noisy)* (vs `ed51ea530`).
- **Not kept:** `astra-003-hc-threadgroups` (2 runs: −1.15 ± 0.52 % short, `noisy-revert`); `astra-018-hc-post-norm` (3 runs, clean 10-pair run: −0.23 ± 0.20 % short, +0.47 ± 0.27 % 10k, `reverted`); `astra-022-add-hc-post` (−0.31 ± 0.80 % short, +0.61 ± 0.51 % 10k, `noisy-revert`); `astra-027-moe-tail-hc-post` (−0.06 ± 0.66 % short, +0.81 ± 0.66 % 10k, `noisy-revert`); `astra-037-hc-pre-pair` (**regression −2.47 ± 0.34 %** 10k, `noisy-revert`).

</details>

### 3. Linear attention and recurrent convolution

**The idea:** Thirty of Qwen4's 40 layers are linear-attention layers fronted by a short 4-step convolution across 8,192 channels, tiny input-gate steps, and a gated output normalisation. On single-token decode, stock `llama.cpp` ran that convolution as **8,192 one-thread groups**—leaving 31 out of 32 lanes empty in every SIMD group—and used tiny 2- or 8-thread groups during 2–8 token MTP checks. On prompt prefill, the linear-attention recurrence processed one state row per SIMD group, reloading the same per-token inputs redundantly for every row across a 500-token loop.

**What worked (7 kept—delivering our biggest single decode, MTP, and prefill gains):**
- **Packing 32 convolution channels per SIMD group on decode (patch 3)** won **+3.73 ± 0.23 %** on short decode—our **single largest decode gain** (10k decode +1.95 ± 1.12 %, noisy).
- **Packing `(row, token)` pairs per SIMD group for 2–8 token batches (patch 6)** won **+2.80 ± 0.30 %** on MTP chat decode—our **single largest MTP gain** (decode arms noisy).
- **Merging state update, state copy, convolution, and activation into one launch on decode (patch 14)** removed ~29 barriers and ~58 launches per token for **+2.26 ± 0.28 %** on short decode (10k +1.15 ± 0.61 %, noisy).
- **Merging input-gate preparation into one launch (patch 5)** won **+0.34 ± 0.06 %** on 10k prefill, and later **folding those gate transforms into the end of the projection that feeds them (patch 18)** won **+0.92 ± 0.26 %** on 10k decode (+1.09 ± 0.43 % noisy on short decode).
- **Processing two state rows per SIMD group during multi-token linear attention (patch 11)** shared per-token loads and exponentials for **+2.11 ± 0.15 %** on 10k prefill—our **single largest prefill gain** (the single-token decode path is untouched; decode/MTP arms were noisy in that run).
- **Merging the layer's output normalisation, output gate, and hyper-connection inject into one launch (patch 16)** won **+0.41 ± 0.03 %** on 10k prefill (on single-token decode it measured slightly negative within noise: −0.39 ± 0.22 % short, −0.41 ± 0.47 % noisy 10k; a later attempt to disable it on single-token steps did not clear 3 SE).

**What failed and why:** Tweaking linear-attention launch grids on decode looked like ~+1 % in two noisy 5-pair runs, then vanished to **+0.18 ± 0.48 % short / 0.00 ± 0.32 % 10k** in a 10-pair re-run—showing why noisy results need 10-pair checks. Merging the output gate *without* the preceding normalisation (−0.15 ± 0.35 % short) removed no serial barrier (fixed by including the norm in patch 16). Four other attempts—vectorised state I/O, a short-sequence gate prologue, a fused MTP rollback convolution chain, and extending patch 14 to include Q/K norms—were all flat or noisy.

<details>
<summary>Kept patches and failed attempts in linear attention & SSM convolution (kernel details)</summary>

- **Kept:**
  - `astra-007-ssm-decode-rows` (#03, 32 rows/SIMD group in 1-token `SSM_CONV`): **short +3.73 ± 0.23 %**, 10k +1.95 ± 1.12 % *(noisy)* (vs `b8ba9d722`).
  - `astra-010-gdn-input-gates` (#05, fuse `[ADD(alpha, dt)]` + `SOFTPLUS` + `MUL(a)` + `SIGMOID(beta)`): **prefill +0.34 ± 0.06 %**, short +0.34 ± 0.17 % (vs `9f09836fb`).
  - `astra-012-ssm-small-batch` (#06, `(row, token)` SIMD packing for 2..8-token `SSM_CONV`): **MTP +2.80 ± 0.30 %**; short/10k *(noisy)* (vs `1ad41f5f0`).
  - `astra-020-gdn-row-pair` (#11, `R=2` state rows/SIMD group in `GATED_DELTA_NET` when `n_tokens > 1`): **prefill +2.11 ± 0.15 %**; decode/MTP *(noisy)* (vs `a03e42f80`).
  - `astra-025-concat-state-conv` (#14, fuse `CONCAT(state, x)` + state `CPY` + `SSM_CONV` + `SILU` on decode): **short +2.26 ± 0.28 %**, 10k +1.15 ± 0.61 % *(noisy)* (vs `cb2e8b66a`).
  - `astra-031-norm-gate-hc` (#16, fuse `RMS_NORM+MUL` + `SIGMOID(z)` + `MUL` + `SCALE(SIGMOID(inject))`): **prefill +0.41 ± 0.03 %**, short −0.39 ± 0.22 %, 10k −0.41 ± 0.47 % *(noisy)* (vs `502201d01`).
  - `astra-039-beta-alpha-gate-epilogue` (#18, fold `010` alpha/beta gate transforms into `Q8_0` `beta_alpha` matvec store): **10k +0.92 ± 0.26 %**, short +1.09 ± 0.43 % *(noisy)* (vs `c17626c71`).
- **Not kept:** `astra-005-gdn-row-groups` (3 runs, 10-pair re-run: +0.18 ± 0.48 % short, 0.00 ± 0.32 % 10k, `noisy-revert`); `astra-009-output-gate-hc` (−0.15 ± 0.35 % short, −0.49 ± 0.46 % 10k, `noisy-revert`); `astra-015-gdn-state-vector-io` (−0.36 ± 0.26 % short, `noisy-revert`); `astra-028-gdn-gate-prologue` (+1.42 ± 0.96 % noisy short, −0.45 ± 0.33 % prefill, `noisy-revert`); `astra-030-replay-conv-chain` (−0.11 ± 0.22 % short, −0.05 ± 0.18 % MTP, `reverted`); `astra-035-single-token-output-gate` (+0.48 ± 0.28 % short, −0.01 ± 0.08 % 10k, `reverted`); `astra-043-state-conv-qk-norm` (−0.32 ± 0.40 % short, +0.46 ± 0.51 % 10k, `noisy-revert`).

</details>

### 4. MoE experts, router, and prefill routing maps

**The idea:** At every layer, Qwen4's router picks 8 of 256 expert sub-networks plus one shared expert. Our profile turned up three clear bottlenecks: (a) in 15 of 40 layers, the expert down-projection uses a 5-bit format whose block layout left **half the lanes in every SIMD group idle**; (b) the small 256-row decode router bounced partial sums through shared memory across two barriers; and (c) during prompt prefill, building the table that groups tokens by expert scanned all 256 experts × 512 tokens twice and then rebuilt the exact same table a second time for the paired expert projection.

**What worked (6 kept: 3 decode/MTP, 3 prefill routing-map):**
- **Putting the 16 idle lanes onto a second output row in the 5-bit expert down-projection (patch 7)** won **+1.84 ± 0.45 %** *(noisy)* short decode, **+1.41 ± 0.30 %** 10k decode, and **+2.54 ± 0.17 %** on MTP verify.
- **Merging the shared-expert gate multiply, 8-expert sum, and final add into one launch (patch 12)** won **+1.63 ± 0.37 %** on MTP (+0.92 ± 0.37 % short, +1.26 ± 0.55 % noisy 10k).
- **Combining the decode router's partial sums in registers on one SIMD group per row (patch 17)** won **+0.96 ± 0.30 %** on short decode (+0.51 ± 0.44 % noisy 10k).
- **Three consecutive prefill routing-map speedups (patches 10, 13, 15):** counting routed experts from the input side instead of scanning all 256 experts (**+0.73 ± 0.06 %** prefill), reusing the first expert projection's map for the adjacent paired projection (**+0.66 ± 0.06 %** prefill), and replacing the second pass's 131,072-step scan with a chunked bitmap popcount (**+0.52 ± 0.05 %** prefill).

**What failed and why:** Combining the two expert input projections into one dual-weight launch (−0.23 ± 0.34 % short) and merging the 6-bit expert down-projection into patch 12's tail (+0.33 ± 0.67 % short) did not beat noise. Merging the expert down-projection, shared expert, and tail into a single large launch **regressed decode by −1.00 ± 0.30 % short and −1.69 ± 0.28 % 10k** (measured regression; cause not separately profiled). One prefill-map candidate (`astra-026`) was our **only gate failure in all 51 runs**—a Metal shader load error from mismatched scalar/vector grid attributes; after fixing that attribute, the retry passed all 62 gate comparisons and measured flat (−0.04 ± 0.04 % prefill).

<details>
<summary>Kept patches and failed attempts in MoE experts, router & ID-map (kernel details)</summary>

- **Kept:**
  - `astra-013-moe-q5k-paired-rows` (#07, 2 rows/SIMD group in `K = 512` `Q5_K` `ffn_moe_down` `MUL_MAT_ID`, 15/40 layers): **short +1.84 ± 0.45 %** *(noisy)*, **10k +1.41 ± 0.30 %**, **MTP +2.54 ± 0.17 %** (vs `bc6a8c74d`).
  - `astra-019-expert-map-histogram` (#10, input-side shared histogram in `kernel_mul_mm_id_map0` pass 1): **prefill +0.73 ± 0.06 %** (vs `2a1d37f33`).
  - `astra-023-moe-shared-add` (#12, encode-only fusion of shared-expert `MUL` + 8-node `MOE_REDUCE` + `ffn_out ADD`): **MTP +1.63 ± 0.37 %**, short +0.92 ± 0.37 %, 10k +1.26 ± 0.55 % *(noisy)* (vs `85583b6f3`).
  - `astra-024-moe-reuse-id-map` (#13, share `MUL_MAT_ID` map between adjacent `gate` and `up` projections): **prefill +0.66 ± 0.06 %** (vs `1978e7493`).
  - `astra-029-moe-map-rank` (#15, chunked bitmap + popcount stable rank in `map0` pass 2, 4,096 stores vs 131,072): **prefill +0.52 ± 0.05 %** (vs `4d71c2039`).
  - `astra-033-f32-router-row-partials` (#17, single-SIMD-group register reduction for `K = 2048` F32 decode router): **short +0.96 ± 0.30 %**, 10k +0.51 ± 0.44 % *(noisy)* (vs `0067c1752`).
- **Not kept:** `astra-004-router-picked-weights` (−0.44 ± 0.36 % short, `reverted`); `astra-026-moe-map-zero` (**`gate-failed`**: Metal shader load error on mixed scalar/vector thread-grid attribute); `astra-026-map-zero-scalar-grid` (fixed retry: passed gate 62/62, −0.04 ± 0.04 % prefill, `noisy-revert`); `astra-032-moe-dual-matvec` (−0.23 ± 0.34 % short, +0.54 ± 0.39 % 10k, `reverted`); `astra-040-q6-down-moe-tail` (+0.33 ± 0.67 % short, +0.31 ± 0.40 % 10k, `noisy-revert`); `astra-042-shared-expert-down-tail` (**regression −1.00 ± 0.30 %** short, **−1.69 ± 0.28 %** 10k, `reverted`).

</details>

### 5. General dense matrix-vector tweaks (negative family: 0 kept, 6 tried)

**The idea:** Because dense matrix-vector multiplies account for a third of isolated decode time, we tried six exact-lane tweaks to `llama.cpp`'s general 8-bit, 16-bit, and 32-bit decode kernels (different partial-sum handoffs, reusing input vectors across four rows, packed 4-byte loads with software pipelining, and register reductions).

**What we found:** **None of the six beat noise.** That fits our workload map: `llama.cpp`'s large dense projections are already limited by memory bandwidth on M3 Max. Edits to dense projections only won when they filled idle SIMD groups (patches 4 and 17) or folded away separate downstream launches and barriers (patches 8, 9, and 18).

<details>
<summary>All six non-kept dense matvec candidates</summary>

- `astra-011-matvec-partial-barrier`: short +0.38 ± 0.32 %, 10k −0.58 ± 0.62 % (`noisy-revert`).
- `astra-016-q8-dense-rows4`: short +0.36 ± 0.31 %, 10k +0.06 ± 0.53 % (`noisy-revert`).
- `astra-034-q8-packed-loads`: short −0.66 ± 0.34 %, 10k +0.01 ± 0.42 % (`noisy-revert`).
- `astra-036-q8-out-partials`: short +0.37 ± 0.32 %, 10k −0.16 ± 0.42 % (`noisy-revert`).
- `astra-038-narrow-float-row-partials`: short +0.45 ± 0.30 %, 10k −0.04 ± 0.65 % (`noisy-revert`).
- `astra-041-register-row-partials`: short +0.67 ± 0.74 %, 10k −0.20 ± 0.51 % (`noisy-revert`).

</details>

---

## Engram placement, built-in MTP, and 4-bit quant formats

Before starting the kernel loop, we measured three Qwen4 serving choices on unmodified stock `llama.cpp` `59b716523` (2026-12-04, quiet Mac, 140 W AC, `-c 12288 -np 1`) and later re-tested MTP depth on the tuned head (`-c 16384 -np 1`):

- **Leave the Engram on default lazy mmap (`--lazy-mode auto`).** Keeping all 11.5 GB resident (`--lazy-mode off`, ~35.7 GB RAM) or pinning it to CPU (`-ot per_layer_token_embd=CPU`) measured within 0.4 % of the default (~26.5 GB RAM) on every case, with identical outputs—saving **~9 GB of RAM for free** (measured from a warm page cache; cold SSD start not measured).
- **MTP depth 1 was faster on every measured prompt here; depth 2 depends on the text.** On three fresh stock chat prompts (thinking off, 384 tokens each), MTP depth 1 gained **+9.7 %** on a story, **+23.2 %** on an explanation, and **+37.3 %** on Python code (+23.4 % average); depth 2 jumped to **+45.0 %** on code but dropped to **+1.1 ± 0.41 %** *(flagged noisy)* on a story (+23.7 % average); depth 3 lost **−12.6 %** on a story. MTP cost **~9 % on 10k prefill** (880 vs 969 tok/s on stock; note that in this Phase 1 stock run, absolute prefill drifted up ~8 % over rounds 0–4 across all configs alike, giving base CV 2.23 % and ±4 % absolute uncertainty, though paired ratios stayed tight at SE ≤ 0.18 %). On our 14-keep tuned head (`4d71c2039`, 2026-12-07, 10 quiet pairs), MTP depth 2 edged out depth 1 by **+0.97 ± 0.21 %** across the three chat prompts combined (79.83 vs 79.06 tok/s; acceptance 57.2 % vs 75.8 %). **Caveat:** MTP verification runs 2–4 rows at once, so under greedy decoding its output diverges from plain single-token decoding (after ~170 tokens in our stock smoke test; see below), and **MTP-on answer quality was not tested** on GPQA/IFEval.
- **4-bit quant formats (`UD-IQ4_XS` is faster on stock, parked for later):** on stock `llama.cpp` (10 quiet rounds, `-c 12288`), Unsloth's smaller `UD-IQ4_XS` (20.52 GB shard 1) decoded **+6.56 ± 0.31 %** faster at short context (63.0 vs 59.1 tok/s) and **+6.82 ± 0.21 %** at 10k context (61.4 vs 57.5 tok/s) at equal prefill (1,005 vs 1,004 tok/s). `UD-IQ4_NL` gained +1.09 / +1.29 % decode and +1.64 % prefill, while `UD-Q4_K_M` was **−2.62 ± 0.17 % slower** on short decode and **−2.13 ± 0.41 %** *(flagged noisy)* on 10k decode despite a smaller file. We kept `UD-Q4_K_XL` as our reference throughout; `UD-IQ4_XS` has not yet been tested on the tuned kernels.

<details>
<summary>Baseline tables for Engram placement, MTP depths, and 4-bit quant formats</summary>

**Stock chat MTP (6 quiet rounds, `-c 12288`, 384 tok each, thinking off):**

| Prompt | No MTP (`S0`) | Depth 1 (`M1`) | Depth 2 (`M2`) | Depth 3 (`M3`) |
|---|---:|---:|---:|---:|
| `chat-story` | 59.0 tok/s | 64.7 (+9.7 ± 0.3 %, 56 % acc) | 59.6 (+1.1 ± 0.41 % *(noisy)*, 38 % acc) | 51.5 (−12.6 ± 0.3 %, 26 % acc) |
| `chat-explain` | 59.0 tok/s | 72.8 (+23.2 ± 0.2 %, 75 % acc) | 73.7 (+24.9 ± 0.2 %, 59 % acc) | 64.8 (+9.8 ± 0.3 %, 41 % acc) |
| `chat-code` | 59.1 tok/s | 81.1 (+37.3 ± 0.3 %, 95 % acc) | 85.7 (+45.0 ± 0.2 %, 77 % acc) | 82.3 (+39.2 ± 0.3 %, 61 % acc) |

**Stock 4-bit formats (10 quiet rounds, `-c 12288`, shared engram shard 2):**

| Format | Shard 1 | `decode-short` | `decode-10k` | `prefill-10k` |
|---|---:|---:|---:|---:|
| `UD-Q4_K_XL` (reference) | 24.72 GB | 59.1 tok/s | 57.5 tok/s | 1,004 tok/s |
| `UD-IQ4_NL` | 21.58 GB | 59.8 (+1.09 ± 0.23 %) | 58.3 (+1.29 ± 0.38 %) | 1,021 (+1.64 ± 0.03 %) |
| `UD-IQ4_XS` | 20.52 GB | **63.0 (+6.56 ± 0.31 %)** | **61.4 (+6.82 ± 0.21 %)** | 1,005 (+0.05 ± 0.06 %) |
| `UD-Q4_K_M` *(2nd block, ref 59.0/57.6/1,001)* | 23.66 GB | 57.5 (−2.62 ± 0.17 %) | 56.4 (−2.13 ± 0.41 % *(noisy)*) | 1,006 (+0.53 ± 0.25 %) |

Full tables (including text-suite MTP and tuned depth-2 vs depth-1 pairs) are in [docs/results.md](docs/results.md#phase-1-baseline-engram-placement-mtp-depths-and-4-bit-quant-formats-stock-59b716523).

</details>

---

## A stock `llama.cpp` finding: batch-shape sensitivity on Metal

While probing tools to build our correctness gate, we found that **unmodified stock `llama.cpp` `59b716523` produces noticeably different Qwen4 next-word scores (logits) depending on how many tokens are processed in one micro-batch (`-ub`)**:

- At a fixed batch size, stock is **100 % deterministic** across separate launches.
- Changing `-ub` from `1` (decode) to `2..16` gives a mean KL divergence (a measure of how far two probability distributions differ) of ~`0.006` (~98.3 % same top word). At `-ub 32` through `512` (prefill), KLD jumps to **`0.0294`** (95.4 % same top word)—nearly as large as Unsloth's reported KLD for the entire 4-bit quantisation (`0.0375` vs BF16).
- **Root cause:** reading `llama.cpp`'s Metal shaders and testing a temporary diagnostic build (not in our patch series) showed that stock's multi-row matrix-matrix kernels stage activations in **16-bit half precision**, while its single-row matrix-vector kernels keep **32-bit float** activations. Forcing both dense and MoE multiplies onto the 32-bit matrix-vector path at `-ub 512` dropped KLD against `-ub 1` from **`0.0294` down to `0.00048`** (99.6 % same top word).

**What this means:** our gate never compares across batch shapes—it compares candidate against stock at the **same batch shape**. It also explains why MTP greedy decoding diverges from single-token decoding (verification runs 2–4 rows). **Caveat:** we have **not** downloaded or run a full 16-bit (BF16) Qwen4 reference, so we cannot say whether the 32-bit or 16-bit activation path is closer to full-precision Qwen4; this is an observation of stock `llama.cpp`, not an upstream bug claim.

<details>
<summary>Stock batch-shape KLD sweep and mat-vec diagnostic table</summary>

Stock `59b716523` (`UD-Q4_K_XL`, `llama-perplexity --kl-divergence`, `-c 512 -b 512`, Metal `-ub 1` reference; `kernel_mul_mm` and `kernel_mul_mm_id` use `S1 = half` in `ggml/src/ggml-metal/kernels/mul_mm.metal`, while `mul_mv` / `mul_mv_id` keep `f32` activations):

| Metal run | Mean KLD vs `-ub 1` | Same top-1 |
|---|---:|---:|
| `-ub 2` / `-ub 8` / `-ub 16` | 0.0062 / 0.0063 / 0.0059 | 98.3 % / 98.4 % / 98.2 % |
| `-ub 32` / `-ub 512` (stock) | 0.0283 / 0.0294 | 94.9 % / 95.4 % |
| `-ub 512`, MoE mat-vec only | 0.0254 | 96.7 % |
| `-ub 512`, dense mat-vec only | 0.0249 | 96.3 % |
| **`-ub 512`, both mat-vec (`f32` activations)** | **0.00048** | **99.6 %** |

Full table (including CPU backend comparisons) is in [docs/results.md](docs/results.md#stock-llamacpp-batch-shape-sensitivity-2026-12-04-and-12-05).

</details>

---

## Correctness checking and honest blind spots

Every one of the **18 kept patches** sits on the **exact lane**—no floating-point reduction reorders, no lower precision, and no tolerance budgets. On an **M3 Max (64 GB)** with **`UD-Q4_K_XL`** and one request slot (`-np 1`), **the checked logit rows and specified MTP artifacts matched stock `59b716523` for our fixed fixtures at the same shapes** (exact SHA-256 on every checked 248,320-entry 32-bit float logit row, zero non-finite values, using our callback-off `llama-qwen4-dump` tool):

- **62/62 per-candidate fixture comparisons** (31 fixed-text fixtures × 2 separate launches): full single-token decode across 4 texts (`factual`, `code`, `tool_call`, `poetry`; 2,345 rows); a 3,000-token prompt exceeding the sparse-attention indexer's `top_k = 2048` (256 decode rows); server-shaped prefill chunks up to 512 tokens; **micro-batch kernel-switching thresholds** (`-ub` = 2, 3, 4, 5, 8, 9, 16, 31, 32, 33); and **14 MTP fixtures at depths 1 and 2** compared against **same-shape stock MTP** (target hidden states, teacher-forced draft-head logits, live greedy traces, and verification replay after accept, reject, and recurrent-state rollback).
- **Long-context checkpoints (`-c 65536 -np 1`):** all **65/65 checked logit rows (the last prefill row plus 64 decoded rows)** matched stock on both the **20,480-token** and **32,768-token** prefill fixtures.
- **End-to-end quality checkpoint (`llama-server -c 65536 -np 1`, MTP off, thinking off, pinned seeds):** GPQA Diamond 50 **37/50** vs 37/50, IFEval 100 **79/100** (131/154 instructions) vs 79/100, **0 discordant items**, and **50/50 GPQA answers + 100/100 IFEval responses matched stock byte for byte**.

**Here is what our checks do *not* prove (plain blind spots):**

- **Finite fixtures, not a universal guarantee:** matching stock on our 31 fixed fixtures and 150 sampled quality prompts does not exhaustively verify arbitrary inputs, arbitrary prompt lengths, or untested batch-size combinations.
- **MTP scope and untested modes:** **MTP depth 3 and higher were not tested** in the gate. No equality between MTP and non-MTP decoding is claimed—our gate checks tuned MTP against same-shape stock MTP only (in our stock greedy smoke test, MTP already diverged from non-MTP decoding after ~170 tokens because verification runs multi-row batches). **Tuned MTP-on answer quality** was not run on GPQA/IFEval.
- **Single request slot only (`-np 1`):** we never tested multi-slot concurrent serving (`-np ≥ 2`) or continuous batching with mixed requests.
- **Thinking-on quality was only checked up to patch 10:** at 10 keeps (`a03e42f80`, `effort = low`), GPQA 44/50 and IFEval 80/100 matched stock on **50/50 GPQA and 100/100 IFEval responses**; thinking-on quality was **not** re-run after patches 11–18.
- **Vision (`mmproj-BF16.gguf`) was not checked** on the tuned build.
- **One quant format and one Mac:** only `UD-Q4_K_XL` on an M3 Max (64 GB) was gated and timed. Other quants (`UD-IQ4_XS`, `UD-IQ4_NL`, `UD-Q4_K_M`, `Q8_0`, `BF16`), other models, and other Apple Silicon chips (M1/M2/M4/M5) were not tested.
- **No `llama-qwen4-dump`-free build re-timed separately:** our benchmarks and checkpoints ran on binaries built with `tools/qwen4-dump/` present in the tree (which adds a separate binary without modifying `llama-server` or `ggml/src/ggml-metal/`). The 18-patch series without `tools/qwen4-dump/` (`aeafc55cbeeab806fb2be4e77291d418439c08d0`) applies cleanly to stock `59b716523` via `git am`, builds `llama-server`, and its `ggml/src/ggml-metal/` files are byte-identical to our tested tree.

---

## Other experiments: Looped Qwen4 showed no gain on this Mac

Separately from `llama.cpp`, I tested whether the recurrent-depth **"Looped Qwen4-35B-A3B"** adapters (`sliderforthewin/Looped-Qwen4-35B-A3B`, which run layers 12..27 `T` times) beat stock Qwen4 on this Mac using 4-bit MLX weights (`mlx-community/Qwen4-35B-A3B-4bit-text` @ `a273992`, `mlx 0.32.5`, `mlx-lm` PR `#2140`), to decide whether it was worth tuning (~34 GPU hours total).

**Result: no measurable quality gain on this 4-bit MLX setup, at 2.6–2.9× the wall time per token**, so I stopped and did not tune it. Across paired evaluations with identical seeds and settings:
- **LiveCodeBench v6 (60 problems, `xhigh` thinking):** `T = 3` scored **30/60** vs stock **27/60** (+5/−2 discordant pairs, exact two-sided *p* = 0.45; approximate 95 % interval −4 to +14 points).
- **GPQA Diamond 50 (`high` thinking):** **39/50** vs **39/50** (*p* = 1.0), with more runaway generations hitting the token cap at `T = 3` (5 vs 2 unanswered).
- **IFEval 100 (`high` thinking):** **72/100** vs **73/100** (*p* = 1.0).
- **Non-thinking (`off`):** GPQA **38/50** vs 34/50 (*p* = 0.34; `T = 2` 35/50); IFEval **70/100** vs 76/100 (*p* = 0.146; `T = 2` 68/100, *p* = 0.039).
- **Speed cost:** decode fell from 55.0 → 40.7 → 32.0 tok/s (512 ctx) and 50.0 → 36.0 → 28.7 tok/s (16k ctx) for `T = 1 / 2 / 3` (19–20 vs 55–64 tok/s on long generations), with no reduction in output length (LCB mean 16.8k vs 16.4k tokens).

**Caveats:** our custom MLX wrapper matched the authors' `MlxLoopedQwen4Adapter` with **difference 0** in single-pass forward checks, but this tested **4-bit MLX weights** (not the authors' FP8 + vLLM H100 stack where they reported 29/60 → 40/60 on LCB 60), used a sandboxed per-test LCB grader, ran one seed per item, and at `n = 60` cannot rule out a modest gain (full table in [docs/results.md](docs/results.md#other-experiment-looped-qwen4-on-this-mac-2026-12-06-to-12-08)).

---

## How to use it

This repository ships clean patches only—no forked `llama.cpp` repository and no model weights:
- [`patches/llama.cpp-b12973/`](patches/llama.cpp-b12973/README.md): the **18 Metal kernel patches** (`0001`–`0018`), `apply.sh`, and `LICENSE-LLAMA.CPP`.
- [`tools/qwen4-dump/`](tools/qwen4-dump/README.md): optional 3-patch series adding `llama-qwen4-dump`, the C++ streaming logit/MTP **diagnostic building block** used by our internal gate. The `v1.0.x` releases (`v1.0.0`, `v1.0.1`) do not ship the Python automation harness, fixture manifests, frozen token IDs, or frozen stock reference hashes needed to re-run our full 62-comparison gate suite.
- [`docs/results.md`](docs/results.md), [`docs/measurement.md`](docs/measurement.md), and [`results/scoreboard.tsv`](results/scoreboard.tsv): every measurement, noise flag, and non-kept run.

1. Make sure you have macOS on Apple Silicon, Xcode Command Line Tools (`clang`, Metal), `git`, and `cmake` (`ninja` is used automatically if installed).
2. Run `./patches/llama.cpp-b12973/apply.sh ./llama.cpp ./build-qwen4-metal`. It resolves both paths relative to your current directory, clones upstream `llama.cpp` (or uses an existing clean checkout), creates branch `qwen4-tuned-b12973` at commit `59b716523`, applies all 18 patches with `git am`, builds `llama-server` in `./build-qwen4-metal/bin/llama-server`, and prints its `--version`. *(Note: `llama.cpp`'s CMake build sets the build number from `git rev-list --count HEAD`, so on a full-history clone the patched server normally reports `build 12991` [12,973 base commits + 18 patch commits] with a local commit hash from `git am`—not a newer upstream release; adding the 3 optional `qwen4-dump` patches makes it `12994`, and shallow clones report different counts.)*
3. Serve `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` with `./build-qwen4-metal/bin/llama-server -c 65536 -np 1` (leaving `--lazy-mode auto` at its default). Add `--spec-type draft-mtp --spec-draft-n-max 1` if you want the MTP speedup that won on every measured prompt here (or `2` for code-heavy work, keeping in mind MTP diverges from non-MTP greedy decoding and MTP-on quality was not tested).

*(Tip: if you benchmark on a Mac, pause Spotlight indexing with `sudo mdutil -a -i off`, close heavy desktop apps, and re-enable Spotlight afterward with `sudo mdutil -a -i on`.)*

<details>
<summary>Copy-paste commands to apply patches, build, and run llama-server</summary>

```bash
# 1. Clone llama.cpp at 59b716523 (b12973), apply all 18 patches, build llama-server,
#    and print --version (set APPLY_TARGETS="llama-server llama-cli llama-bench" for extra tools)
./patches/llama.cpp-b12973/apply.sh ./llama.cpp ./build-qwen4-metal

# 2. Serve Qwen4-35B-A3B UD-Q4_K_XL (single slot, default lazy mmap engram)
./build-qwen4-metal/bin/llama-server   -m ~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf   -c 65536 -np 1 --port 8080

# Optional: turn on built-in MTP drafting (depth 1 won on every prompt we measured;
# MTP-on answer quality was not tested)
./build-qwen4-metal/bin/llama-server   -m ~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf   -c 65536 -np 1 --spec-type draft-mtp --spec-draft-n-max 1 --port 8080
```

</details>

---

## Versions and updates

This patch set uses its own Semantic Versioning starting at `v1.0.0`, with the pinned **upstream `llama.cpp` base** in the build metadata. The current release is **`v1.0.1+llama.cpp-b12973`** (commit `59b716523`; a docs-only update adding our second 18-patch cumulative run—the 18 patches are unchanged from `v1.0.0+llama.cpp-b12973`; see [CHANGELOG.md](CHANGELOG.md)). Because `llama.cpp` derives its `--version` build number from `git rev-list --count HEAD`, a patched full-history build normally reports `b12991-<hash>` (18 patch commits on top of `b12973`, not a newer upstream release; +3 commits to `b12994` if the optional `tools/qwen4-dump/` series is also applied, and shallow or altered git histories produce different counts).

- **Minor bump (`v1.1.0+…`):** new kept patches or a rebase onto a newer `llama.cpp` build.
- **Patch bump (`v1.0.1+…`):** fixes, fresh cumulative benchmarks, and documentation updates.
- **Major bump (`v2.0.0+…`):** breaking changes (for example dropping an older `llama.cpp` base).

Each upstream `llama.cpp` base keeps its own directory under `patches/` (`patches/llama.cpp-b12973/`, later `patches/llama.cpp-<next>/`). Before cutting a release for a newer `llama.cpp` build, the checklist is: rebase the patch series, rebuild the stock reference, re-run the full 62-comparison gate, 20k/32k checkpoints, paired 10-pair cumulative benchmark, and GPQA/IFEval quality checkpoint.

---

## Parked ideas for later

Items outside this `v1.0.x` exact-lane patch series:

- **Numerical lane (parked at HOLD, 2026-12-08):** all 18 released patches keep identical floating-point addition order. To see if we could safely allow kernels that reorder floating-point sums (such as alternative normalisation reductions), we tested a two-stage calibration. On isolated single-layer replay, harmless reorders stayed tiny and separated cleanly from planted bugs by **1,901×**. Across the full 40-layer model, however, those tiny harmless shifts snowballed through recurrent state, hyper-connections, and expert routing into logit shifts up to `2.51` and 1–2 top-word flips—overlapping our weakest planted bug on mean-level checks. Following our pre-committed rule, we refused to widen tolerances, left the holdout untouched, and parked the numerical lane pending router-tie diagnostics (full calibration table in [docs/results.md](docs/results.md#parked-numerical-lane-calibration-2026-12-06-and-12-08)).
- **Shipping the Python automation & gate harness:** not included in `v1.0.0` or `v1.0.1` (only the `llama-qwen4-dump` C++ diagnostic binary is in `tools/qwen4-dump/`); packaging the non-sensitive gate runner, manifests, and benchmark scripts is left for a later release.
- **`UD-IQ4_XS` on tuned kernels:** +6.7 % faster decode than `UD-Q4_K_XL` on stock `llama.cpp`; not yet gated or benchmarked with our 18 patches.
- **Multi-slot concurrent serving (`-np ≥ 2`)** and **MTP-on quality / depth-2 tuning**.
- **Runaway thinking mitigation:** thinking-on runs occasionally hit the token cap on hard GPQA/LiveCodeBench items (seen in the looped experiment); reasoning budgets and repetition controls remain unstudied here.
- **Second-engine baseline (Strata `v0.2.26`):** planned for comparison, not yet run.

---

## Credits

This work builds directly on MIT-licensed [llama.cpp](https://github.com/ggml-org/llama.cpp) (`ggml-org` and contributors; Qwen4 support from PR `#33626`), serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) via Unsloth's [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) GGUF quant, borrows the automated loop pattern from Andrej Karpathy's [`autoresearch`](https://github.com/karpathy/autoresearch) and [`inkling-2-mini-metal-kernel-tuning`](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning), and evaluates [Looped Qwen4](https://github.com/jasontitus/loopedqwen-next) on Apple's [MLX](https://github.com/ml-explore/mlx) / `mlx-lm`. Every source, dataset, prompt text origin, and AI model role is detailed in [CREDITS.md](CREDITS.md).

## License

This repository (`qwen4-35b-a3b-metal-kernel-tuning`) is released under the [MIT License](LICENSE) (Copyright © 2026 Chris Patil). The patches in `patches/llama.cpp-b12973/` and `tools/qwen4-dump/` modify MIT-licensed [llama.cpp](https://github.com/ggml-org/llama.cpp) and keep `llama.cpp`'s own MIT copyright notice (`LICENSE-LLAMA.CPP` in each folder, Copyright © 2023–2026 The ggml authors). The Qwen4-35B-A3B model weights and Unsloth GGUF quants are licensed under Apache-2.0 (Copyright 2026 Alibaba Cloud; [LICENSE](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/LICENSE)) and are not included in this repository. All patches were written by AI models under Chris Patil's direction, with each model credited via `Written-by:` trailers in the patch commits (see [CREDITS.md](CREDITS.md)).
