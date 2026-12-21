# Qwen4 Metal kernel patches for llama.cpp v1.2.0 (`7b923e60a`)

A series of **21 exact-lane patches** to [llama.cpp](https://github.com/ggml-org/llama.cpp) tag `v1.2.0` (commit `7b923e60a`) that speed up Qwen4-35B-A3B on an M3 Max (64 GB). Patches 1–18 are the series from [`../llama.cpp-b12973/`](../llama.cpp-b12973/README.md), rebased onto `v1.2.0`; patches 19–21 are three new kernels aimed at the `UD-IQ4_XS` quant. Across our finite gate fixtures, the checked logit rows and specified MTP artifacts of the 21-patch build matched stock `v1.2.0` at the same shapes, on `UD-Q4_K_XL`.

- **Base:** commit `7b923e60af99239b876f33c192b736623ab573cf` (tag `v1.2.0`, 395 commits after `59b716523`).
- **Reproducible tree hash (21 patches applied to `7b923e60a`):** `ee692607f0ff101b4cb03c6cfc707224e1859258`. With the 3 optional `tools/qwen4-dump/` patches applied as well: `147bc8973fc29f3c1a3a041e767cb6eb38c882ea`, the same **tree** as our tested head `7f92a3036`. The tested head's history put the three tool commits *before* the 21 kernel commits, while the instructions here apply the tool patches after them (or alone); the order does not change the tree (checked), but the commit history is not identical to the tested one.
- **Files touched:** the same 14 files under `ggml/src/ggml-metal/` as the `b12973` series (the three new patches touch only `ggml-metal-device.cpp` and `kernels/mul_mv.metal`). The model graph, sampler, tokenizer, server and weights are untouched.
- **Rebase:** all 21 patches applied to `v1.2.0` with `git am` and no conflict. The resulting `ggml/src/ggml-metal/` files are byte-identical to the tree we tested. No patch was edited to make it fit.
- **Authorship:** every patch carries `Candidate:`, `Lane: exact` and `Written-by: GPT-6.2 Astra (OpenAI)` trailers. This is the published patch metadata (author Chris Patil, written for this repository); the commits in our internal tuning repository carry different author fields, and patches 1–18 keep the messages published in `v1.0.x`, with their per-patch gains measured on `b12973`.
- **License:** modifies MIT-licensed `llama.cpp`; `LICENSE-LLAMA.CPP` keeps its copyright and MIT notice.

## How to apply and build

```bash
./patches/llama.cpp-v1.2.0/apply.sh ./llama.cpp ./build-qwen4-metal
```

The script resolves both paths relative to your current directory, clones upstream `llama.cpp` (or uses an existing clean checkout), creates branch `qwen4-tuned-v1.2.0` at `7b923e60a`, applies patches `0001`–`0021` with `git am`, and builds `llama-server` in Release mode. The server lands at `./build-qwen4-metal/bin/llama-server`. `apply.sh` was run end to end on 2026-12-18 on a clean clone (AppleClang 21.0.0.21000503): all 21 patches applied and `llama-server` built. Its `--version` printed `1.2.0-dev (build 13389, ...)`. The build number is `git rev-list --count HEAD` (13,368 commits in the `v1.2.0` tag + 21 patch commits; +3 with the optional `qwen4-dump` series = 13,392), so it is not a newer upstream release. The "-dev" suffix is what the `v1.2.0` tag itself prints; I did not look into why.

## Patch list (in apply order)

Per-patch gains below were each measured **against the build immediately before the patch, on `llama.cpp` `b12973`** (5 alternating pairs), not on `v1.2.0` and not against stock, so they do not add up and were **not re-measured on `v1.2.0`**. Patches 19–21 were measured on **`UD-IQ4_XS`**, not `UD-Q4_K_XL`. The only measurement of the whole 21-patch series on `v1.2.0` is the cumulative run below.

| # | Patch | Area | Qualifying paired gain vs base (5 pairs, `b12973`) |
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
| 19 | `astra-iq4xs-001` | MoE experts (Q4_K down) | decode-mtp **+2.12 ± 0.21 %** *(short, 10k noisy)*; measured on `UD-IQ4_XS` |
| 20 | `astra-iq4xs-003` | Hyper-connections (Q6_K dense) | decode-short **+1.63 ± 0.38 %**, decode-10k **+1.34 ± 0.41 %** *(both noisy)*; measured on `UD-IQ4_XS` |
| 21 | `astra-iq4xs-004` | MoE experts (IQ4_XS gate/up) | decode-mtp **+0.69 ± 0.23 %** *(10k noisy)*; measured on `UD-IQ4_XS` |

## Cumulative speed vs stock `v1.2.0` (`UD-Q4_K_XL`)

One 10-pair alternating run, 2026-12-18 (`20261218T095938Z`): tuned head `7f92a3036` (21 patches + `qwen4-dump`) against stock `v1.2.0` + `qwen4-dump` (`e374b94bb`), same compiler (AppleClang 21.0.0.21000503), M3 Max 64 GB, AC 140 W, `-c 16384 -np 1`, `quiet: clear`, 1 warm-up pair + 10 counted pairs (one extra pair was discarded by the memory guard: a swap-in of 4 pages in the tuned arm). Exact output token ids matched between the arms on every case. "Noisy" uses the loop's rule: paired SE > 0.40 % or base-arm CV > 1.0 %.

| Case | Stock `v1.2.0` median | Tuned median | Mean paired gain ± SE | Flag |
|---|---:|---:|---:|---|
| Short decode (128 → +256 tok) | 59.6 tok/s | 69.2 tok/s | **+15.68 ± 0.20 %** | noisy (base CV 1.09 %) |
| 10k decode (10k → +128 tok) | 57.5 tok/s | 66.5 tok/s | **+15.25 ± 0.34 %** | noisy (base CV 1.17 %) |
| 10k prefill | 1,015.6 tok/s | 1,067.2 tok/s | **+5.05 ± 0.03 %** | clean |
| MTP depth-1 chat decode | 72.9 tok/s | 78.6 tok/s | **+7.79 ± 0.21 %** | clean |

MTP acceptance was 4,890 / 6,590 = 74.2 % in both arms. Time-to-first-token cases (50-token prompt, 10k-token prompt) are in the [top-level README](../../README.md#time-to-first-token-cold-prompt-cache) and [docs/results.md](../../docs/results.md#time-to-first-token-v120-run-2026-12-18).

## What was checked and what was not

- **Checked (21 patches, `UD-Q4_K_XL`, `-np 1`, M3 Max 64 GB, 2026-12-18):** stock `v1.2.0` is deterministic against its own reference (62/62 comparisons identical over 2 passes), and the 21-patch head matched stock `v1.2.0` on 62/62 comparisons (31 fixtures × 2 passes: the same 17 main fixtures and 14 MTP fixtures as before) plus the 20k and 32k long-context checkpoints. Same method as `b12973`: SHA-256 of every checked logit row, no tolerance.
- **Shader compile check (2026-12-17, offline, no GPU):** every Metal source of the `v1.2.0` tree with the 21 patches (and the stock `v1.2.0` tree, and both `b12973` trees) compiles with the Apple `metal` compiler with 0 errors, on both the configuration this Mac uses and a Metal 4 tensor configuration it does not use. One new warning class appears (`-Wsign-compare` in the MoE ID-map kernel of patches 10 and 15, a `uint` expert id compared with the `int` expert count; harmless as the count is small and positive). Limits: kernels are specialised with function constants only at load time, and the runtime's default language version was not checked, so the GPU run above is the real test.
- **Quality on `v1.2.0`:** with `UD-Q4_K_XL` the GPQA/IFEval checkpoint (2026-12-19) ran on **stock** `v1.2.0` and passed with all 150 generations identical to stock `b12973`; it was not run on the 21-patch build with that quant. With `UD-IQ4_XS` it ran on the 21-patch build (head `7f92a3036`, 2026-12-21): QUALITY PASS, GPQA 37/50 and IFEval 77/100, all 150 generations byte-identical to stock `UD-IQ4_XS`.
- **Not checked:** GPQA/IFEval quality of the 21-patch build on `v1.2.0` with `UD-Q4_K_XL`; thinking on; the timing of `UD-IQ4_XS` on `v1.2.0` (the three IQ4_XS patches were gated and timed on `b12973`; on `v1.2.0` the 21-patch build matched stock `v1.2.0` on `UD-IQ4_XS` on 62/62 gate comparisons over 2 passes and on the 20k/32k checks, 2026-12-20); MTP depth 3+; multi-slot serving; vision; other Macs. Because `v1.2.0` changed the MTP draft head (PR `#33778`), MTP outputs differ from `b12973`'s; the gate compares tuned against stock **on `v1.2.0`**, so that change is not a patch effect.
- The gate fixtures, frozen references and Python harness are still not shipped; see [docs/measurement.md](../../docs/measurement.md).
