# Qwen4-35B-A3B Metal Kernel Tuning

I am a hobbyist, not a GPU programmer. This repository documents an experiment on my M3 Max MacBook Pro (64 GB unified memory): running an automated AI loop to speed up the Metal GPU kernels—the small programs a Mac's graphics chip runs thousands of copies of at once—inside [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT-licensed) for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). The loop ran on commit `59b716523` (build `b12973`); since `v1.1` the patches are also rebased onto the upstream release `v1.2.0` (commit `7b923e60a`).

Qwen4-35B-A3B is a **Mixture-of-Experts (MoE)** model with 35 billion total parameters (~3 billion active per token, or word piece). Most of its 40 layers (30 of them) use **linear attention**—a recurrent layer that keeps a fixed-size running state instead of re-reading every earlier token—while the other 10 layers use **sparse attention**, which picks the top 2,048 earlier tokens to attend to. Every layer also mixes four parallel hidden streams through **hyper-connections**, a built-in **Multi-Token Prediction (MTP)** head can guess tokens ahead for the main model to check at once, and an 11.5 GB **Engram** lookup table holds per-layer token embeddings. I serve it using one of Unsloth's [4-bit quantised GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)—weights shrunk to fewer bits per number so they fit in memory and read faster. **From `v1.1` I recommend `UD-IQ4_XS`** (20.52 GB shard 1 + 11.5 GB engram shard 2); `UD-Q4_K_XL` (24.72 GB shard 1 + the same engram shard) was the reference format through `v1.0.x`, and every number in this repository is on it except those in the `UD-IQ4_XS` sections. I run with one request slot (`-np 1`) and `llama.cpp`'s default on-demand memory-mapped engram (`--lazy-mode auto`).

This repository ships two patch series. **`patches/llama.cpp-v1.2.0/` is the current one (`v1.1`)**: **21 exact-lane Metal kernel patches** for `llama.cpp` `v1.2.0` — the original 18 patches rebased with no conflict, plus 3 new kernels for the smaller `UD-IQ4_XS` quant — touching only files under `ggml/src/ggml-metal/`. On `UD-Q4_K_XL`, in one 10-pair run against unmodified `v1.2.0` on my M3 Max, single-stream decode (generating one token at a time) was **+15.7 %** faster at short context and **+15.3 %** at 10k context (both decode cases flagged noisy by our own rule), 10k prefill (processing a 10,000-token prompt before the first new token) **+5.1 %**, MTP depth-1 chat decode **+7.8 %**, and time to first token (TTFT: the time from the client sending a request to the first streamed chunk that carries a token, with the prompt cache off) **+4.8 %** faster for a 50-token prompt (flagged noisy) and **+4.9 %** for a 10,000-token prompt. TTFT here excludes server start-up and tokenisation, and ran with the model files already in the operating system's file cache and a warm GPU ([details and noise flags below](#headline-results-and-compatibility)). This is one run on one Mac, not a promise for yours. The earlier series, **`patches/llama.cpp-b12973/` (`v1.0.x`)**, is unchanged: 18 patches on `59b716523`, with its own results further down. **Which quant?** In a partial, indicative paired run (9 of 10 pairs, `b12973`) the tuned build decoded about 4–5 % faster on `UD-IQ4_XS` than on `UD-Q4_K_XL` (about 3 % faster with MTP) and processed prompts about 0.1 % faster, and on our two small quality checks I measured no significant difference (details and limits in [A smaller quant](#a-smaller-quant-ud-iq4_xs)); the headline numbers right below are still on `UD-Q4_K_XL`.

Every kept patch sits on our **exact lane**: on an M3 Max (64 GB) with `UD-Q4_K_XL` and one request slot (`-np 1`), the checked logit rows and specified MTP artifacts matched the stock build of the same `llama.cpp` version for our 31 fixed fixtures at the same shapes (62/62 comparisons, plus 20k/32k checkpoints; on `v1.2.0` that is the 21-patch build against stock `v1.2.0`). GPQA/IFEval quality checkpoints with outputs identical to stock exist for the 18-patch series on `b12973`. On `v1.2.0` the quality checkpoint ran on **stock** `v1.2.0` (it matched stock `b12973` on all 150 generations); the 21-patch build's own quality run on `v1.2.0` with `UD-Q4_K_XL` was not done. With `UD-IQ4_XS`, the 21-patch build passed the quality run on `v1.2.0` (150/150 generations identical to stock `UD-IQ4_XS`) and the gate (62/62 identical to stock `v1.2.0`); `UD-IQ4_XS` timing on `v1.2.0` was not done (see [MTP and answer quality](#mtp-and-answer-quality-full-ifeval) and [A smaller quant](#a-smaller-quant-ud-iq4_xs)).

---

## What is new in v1.1

- **Rebased onto `llama.cpp` `v1.2.0`** (395 upstream commits after `59b716523`): all 21 patches apply with no conflict, and the 21-patch build matched stock `v1.2.0` on every gate comparison. One 10-pair run on `UD-Q4_K_XL` is in [Headline results](#headline-results-and-compatibility).
- **`UD-IQ4_XS` is now the recommended quant**, with three new kernels for it (patches 19–21) from a second, smaller loop: [A smaller quant](#a-smaller-quant-ud-iq4_xs). The paired `UD-IQ4_XS` versus `UD-Q4_K_XL` comparison is **partial** (9 of 10 pairs, indicative; `b12973`, not `v1.2.0`). For `v1.2.0` this quant has the gate result and a quality run of the tuned build (PASS, added in `v1.1.1`), but no timing.
- **Time to first token with a cold prompt cache**, which a reader asked for on Bluesky: [Time to first token](#time-to-first-token-cold-prompt-cache).
- **Does MTP lower answer quality?** A full 541-prompt IFEval run found no evidence of a loss, with limits: [MTP and answer quality](#mtp-and-answer-quality-full-ifeval).
- **For people running local agents on one slot:** one flag, `--slot-prompt-similarity 0`, avoided re-reading a ~21k-token prompt on every follow-up in our tests: [Agents on one slot](#agents-on-one-slot-sharing-a-long-system-prompt).
- **Not done:** a GPQA/IFEval run of the 21-patch build on `v1.2.0` with `UD-Q4_K_XL` (only stock `v1.2.0` was run with that quant), `UD-IQ4_XS` timing on `v1.2.0`, and a complete 10-pair `UD-IQ4_XS` versus `UD-Q4_K_XL` run on `v1.2.0`.

---

## Headline results and compatibility

### v1.1 (current): 21 patches on `llama.cpp` `v1.2.0`, `UD-Q4_K_XL`

One 10-pair stock-versus-head run on **2026-12-18** (`20261218T095938Z`): the 21-patch head (`7f92a3036`, with the `qwen4-dump` tool in the tree) against unmodified `v1.2.0` plus the same tool (`e374b94bb`). Both builds used the same compiler. M3 Max 64 GB, 140 W AC, `-c 16384 -np 1`, `UD-Q4_K_XL`, `quiet: clear` with 0 monitor events, 1 warm-up pair + 10 counted pairs (one further pair was discarded by the memory guard because the tuned arm swapped in 4 memory pages). Exact output token ids were required to match between the arms, and they did.

| Case | Stock `v1.2.0` median | Tuned median | Mean paired gain ± SE | Noise flag |
|---|---:|---:|---:|---|
| Short decode (128 → +256 tok) | 59.6 tok/s | 69.2 tok/s | **+15.68 ± 0.20 %** | noisy: base CV 1.09 % |
| 10k decode (10k → +128 tok) | 57.5 tok/s | 66.5 tok/s | **+15.25 ± 0.34 %** | noisy: base CV 1.17 % |
| 10k prefill (10,000-token prompt) | 1,015.6 tok/s | 1,067.2 tok/s | **+5.05 ± 0.03 %** | clean |
| MTP depth-1 chat decode (3 chat prompts × 384 tok, thinking off) | 72.9 tok/s | 78.6 tok/s | **+7.79 ± 0.21 %** | clean |

*"Noisy" is the loop's rule, which I applied to this run myself: paired SE > 0.40 % or base-arm coefficient of variation (CV, spread of the stock arm's own repeats) > 1.0 %. For both decode cases the paired SE is small (0.20 % and 0.34 %); only the stock arm's own spread is a little above the limit. MTP accepted 4,890 of 6,590 drafted tokens (74.2 %) in both arms, as expected when the kernels are exact.* **Time to first token (TTFT)**, from the same run, is in [its own section](#time-to-first-token-cold-prompt-cache). In plain words: the client's clock starts when it sends the request and stops when the first streamed chunk that carries a token arrives. It leaves out server start-up and tokenisation (the prompt is sent as token ids), and it ran with the model files already in the operating system's file cache and a warm GPU. The 50-token result (+4.83 ± 0.51 %) is flagged noisy; the 10,000-token result (+4.88 ± 0.08 %) is clean.

**How much of this is `llama.cpp` and how much is our patches?** The table compares tuned against stock **of the same version**, so it does not include upstream's own changes. A comparison of stock `v1.2.0` against stock `59b716523` is only **indicative**: both runs were stopped early by the memory guard (after 5 and 6 counted pairs), and the harness kept only the per-pair ratios, so these are not results under our pair protocol. Over the 11 pairs, stock `v1.2.0` was within about 1 % of `59b716523` on short and 10k decode (+0.51 ± 0.19 % and +0.35 ± 0.50 %; 10k decode changes sign between the two runs, so treat it as zero), about **+1.15 ± 0.10 %** on 10k prefill, and about **−1.17 ± 0.14 %** on MTP decode. The MTP change is expected: `v1.2.0` changed the MTP draft head, and that run did not record acceptance, so speed and acceptance are mixed together. Stock `v1.2.0`'s main-model logits were byte-identical to `59b716523`'s on all 19 non-MTP gate fixtures; only the MTP draft head differs (see [Correctness](#correctness-checking-and-honest-blind-spots)).

<details>
<summary>The stock `v1.2.0` versus stock `59b716523` runs, and why they stopped</summary>

Mean ± SE of the per-pair ratios the harness printed (`v1.2.0` / `59b716523` − 1). The harness kept no raw values for these two stopped runs.

| Case | Run 1 (5 pairs) | Run 2 (6 pairs) | Both (11 pairs) |
|---|---:|---:|---:|
| Short decode | +0.10 ± 0.25 % | +0.86 ± 0.22 % | +0.51 ± 0.19 % |
| 10k decode | −0.60 ± 0.75 % | +1.14 ± 0.52 % | +0.35 ± 0.50 % |
| 10k prefill | +1.38 ± 0.19 % | +0.97 ± 0.03 % | +1.15 ± 0.10 % |
| MTP depth-1 decode | −1.15 ± 0.31 % | −1.19 ± 0.07 % | −1.17 ± 0.14 % |
| TTFT, first request | −4.45 ± 2.44 % | −3.92 ± 2.70 % | −4.16 ± 1.75 % |
| TTFT, 50 tokens | −1.44 ± 0.74 % | −1.97 ± 0.15 % | −1.73 ± 0.33 % |
| TTFT, 10k tokens | +1.04 ± 0.04 % | +1.05 ± 0.03 % | +1.05 ± 0.03 % |

The memory guard stopped each run after more than 2 invalid pairs. Four of the six invalid segments were page-in bursts of one fixed size (47,134–47,146 pages, about 736 MiB) in the arm that ran next; the other two were a burst of 27,561 pages and a swap-in of 4 pages. There were no pageouts or swapouts. In a comparison where both arms were `v1.2.0`, no pair was invalid on page-ins, so it looks like page-cache pressure from alternating two builds, not the cost of one build. That is a guess; I could not trace the 736 MiB block to a file. These two runs were reported as they stood, with no further attempt that night.

</details>

<details>
<summary>Run details: where each number comes from</summary>

- Run `20261218T095938Z`, head `7f92a3036619` vs stock `e374b94bb033`, toolchain AppleClang 21.0.0 (`clang-2100.5.3.3`) for both. Per-pair values are in [`results/cumulative/v1.2.0-20261218T095938Z-pairs.tsv`](results/cumulative/v1.2.0-20261218T095938Z-pairs.tsv) and the run's summary in [`results/cumulative/v1.2.0-20261218T095938Z.md`](results/cumulative/v1.2.0-20261218T095938Z.md).
- The per-pair values are published at full precision. I recomputed every gain, SE and base CV in the table above from the public TSV file itself, and they agree with the harness summary to three decimals; medians and ranges are also computed from that file.
- The stock reference for `v1.2.0` is stock `v1.2.0` plus our 3-patch `qwen4-dump` tool (`e374b94bb`), exactly as `8b017e5d6` is for `59b716523`. The tool adds a separate binary and does not touch `llama-server` or `ggml/src/ggml-metal/`.

</details>

### v1.0.x: 18 patches on `llama.cpp` `59b716523` (latest published release)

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

### Compatibility table (both series)

| Patch series | `llama.cpp` base | Decode gain (short / 10k) | Prefill gain (10k) | MTP depth-1 gain (chat) | Correctness & quality |
|---|---|---|---|---|---|
| [`patches/llama.cpp-v1.2.0/`](patches/llama.cpp-v1.2.0/README.md) (21 patches; current release `v1.1.0+llama.cpp-v1.2.0`) | `7b923e60a` (`v1.2.0`) | **+15.68 % / +15.25 %** *(one 10-pair run; both noisy by base CV; vs stock `v1.2.0`)* | **+5.05 %** *(clean)* | **+7.79 %** *(clean)* | Checked logit rows & MTP artifacts matched stock `v1.2.0` on 62/62 fixture comparisons + 20k/32k (all 21 patches, `UD-Q4_K_XL`); GPQA 37/50 & IFEval 79/100 PASS on **stock** `v1.2.0` (150/150 generations identical to stock `b12973`); the 21-patch build's own quality run not done |
| [`patches/llama.cpp-b12973/`](patches/llama.cpp-b12973/README.md) (18 patches, unchanged since `v1.0.0`; last release for this base `v1.0.1+llama.cpp-b12973`) | `59b716523` (`b12973`) | ~+15–17 % across 2 noisy 18-patch runs *(12-11: +17.42 % / +15.73 %; 12-10: +15.93 % / +16.02 %; clean 17-patch: +14.81 % / +14.83 %)* | **+5.40 %** *(clean 12-11; noisy 12-10: +7.09 % mean / +5.57 % med; clean 17-patch: +5.50 %)* | **+6.4 % to +8.1 %** *(clean 12-11: +6.36 %; noisy 12-10: +8.08 %; clean 17-patch: +7.55 %)* | Checked logit rows & MTP artifacts matched stock on 62/62 fixture comparisons + 20k/32k (all 18 patches); GPQA 37/50 & IFEval 79/100 PASS |

*(Gains are paired comparisons against the stock build of the same `llama.cpp` version, on an M3 Max 64 GB, single stream `-np 1`, `UD-Q4_K_XL`. Exact scope—and everything not tested, including other quants, other Macs, MTP depth 3+, and multi-slot serving—is in [Correctness checking and honest blind spots](#correctness-checking-and-honest-blind-spots).)*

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

## Time to first token (cold prompt cache)

A reader on Bluesky (@bennettrunlocal) asked how long you wait before the first word appears (time to first token, TTFT), not only how fast words stream afterwards. Here "cold" means **the server has no earlier prompt to reuse** (`cache_prompt` off, so it must process the whole prompt), nothing more: the model files were in the operating system's file cache and the GPU was warm.

| Case (`UD-Q4_K_XL`, `v1.2.0`) | Stock median (min–max of 10) | Tuned median (min–max of 10) | Faster by (mean paired gain ± SE) | Noise flag |
|---|---:|---:|---:|---|
| First request to a freshly started server, 50-token prompt | 160 ms (146–164) | 151 ms (141–165) | +3.6 ± 3.3 % | noisy (SE 3.3 %, base CV 4.7 %); **not distinguishable from zero** |
| 50-token prompt, prompt cache cold, server warm | 141 ms (136–144) | 134 ms (133–135) | **+4.83 ± 0.51 %** | noisy (SE 0.51 %, base CV 1.43 %) |
| 10,000-token prompt (a pasted document), prompt cache cold | 9.83 s (9.81–9.85) | 9.36 s (9.35–9.44) | **+4.88 ± 0.08 %** | clean |

How to read it: a "gain" here is the ratio of speeds, 1 / TTFT. For the 10k case that is about **0.47 s less waiting** (9.83 s → 9.36 s); for a 50-token prompt it is about 7 ms, which you will not notice. The 10k number is nearly the same as the prefill gain (+5.05 %) because a 10k prompt is almost all prefill; the 50-token numbers are dominated by fixed per-request costs.

**"First request" is not a cold machine.** It is the first request sent to a server process I had just started, with the model files already in the operating system's file cache (the benchmark had been running) and the GPU warm. It measures first-use costs inside the server process, not loading weights from the SSD after a reboot. Cold-disk start-up was not measured. Because the 50-token first-request case is noisy and its ranges overlap, I do not claim a gain for it.

<details>
<summary>How the time to first token was measured, in detail</summary>

- **Timer:** the clock starts just before the client sends the request (so it includes setting up the local HTTP connection) and stops when the first streamed chunk (server-sent event) arrives that carries a token id or text (`/completion`, `"stream": true`, `n_predict` 2, greedy, `cache_prompt` false). This is what a client sees, not the moment the model internally produced its first token. The prompt is sent as token ids, so tokenisation time is excluded (a few milliseconds); server start-up is excluded.
- **Server:** `-c 16384 -np 1`, MTP off (MTP does not change prefill or the first token). Each arm starts a fresh server for these three cases and sends, in order: the 50-token prompt as the very first request, the same 50 tokens again, then the 10,000-token prompt (first 10,000 tokens of `llama.cpp`'s `tools/server/README.md`, as in the prefill benchmark).
- **Pairing:** arms alternate pair by pair as in every other case (1 warm-up pair, 10 counted pairs). Each pair's value is 1 / TTFT, and the gain is stock TTFT ÷ tuned TTFT − 1.
- **Memory guard:** a timed segment is invalid if pageouts, swapouts or swap-ins grow, or page-ins grow by more than 8,192 pages. **One exception, my decision:** page-ins during the first-request case are logged but not used to invalidate it, because first-use reads are part of what that case measures (pageouts and swapouts still invalidate it).
- Source: run `20261218T095938Z` ([`results/cumulative/v1.2.0-20261218T095938Z-pairs.tsv`](results/cumulative/v1.2.0-20261218T095938Z-pairs.tsv)); medians and ranges are recomputed from its per-pair values.
- **Not measured:** TTFT on `UD-IQ4_XS`, on `b12973`, with MTP on, with thinking on, or for prompts of other lengths.

</details>

## A smaller quant: `UD-IQ4_XS`

Unsloth's [`UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) stores the weights in a smaller 4-bit format (20.52 GB for shard 1 instead of 24.72 GB; the 11.5 GB engram shard is shared). On unmodified `b12973` it already decoded faster than `UD-Q4_K_XL` (+6.56 ± 0.31 % short, +6.82 ± 0.21 % at 10k, [baseline table below](#engram-placement-built-in-mtp-and-4-bit-quant-formats)). Through `v1.0.x` I kept `UD-Q4_K_XL` as the reference format. **From `v1.1` I recommend `UD-IQ4_XS`** (decision of 2026-12-20): in the paired run further down it is faster than `UD-Q4_K_XL` on the same tuned build, and on our small quality checks I measured no significant difference. The numbers behind that, and what is still missing, follow.

**What I did, in order:**

1. **Checked the 18 existing patches on `UD-IQ4_XS` (2026-12-13, `b12973`).** The 18-patch head matched stock on all 33 gate fixtures in two passes, and the GPQA 50 / IFEval 100 checkpoint (thinking off) gave 37/50 and 77/100 (128/154 instructions) for both stock and tuned, with all 150 generations byte-identical. Fifteen of the 18 patches run on this quant as on `UD-Q4_K_XL`. Three do not, because `UD-IQ4_XS` stores some tensors in other formats: patch 4 (a 256-column `Q8_0` kernel) is left with one use per token, patch 7 (`Q5_K` expert down-projection) only runs in the MTP draft block, and patch 9 never runs. The speed of that 18-patch head on `UD-IQ4_XS` was **+9.91 ± 0.45 %** short decode, **+9.46 ± 0.69 %** 10k decode, **+4.92 ± 0.23 %** 10k prefill and **+5.10 ± 0.35 %** MTP (10 pairs; the first three flagged noisy, base CV 1.25 %, 1.29 %, 3.62 %; lid closed and Energy Mode on Automatic that night, stock speeds drifted up during the run).
2. **Ran a second, small loop on `UD-IQ4_XS` (2026-12-16, `b12973`).** GPT-6.2 Astra wrote 6 candidates aimed at this quant's own formats (`Q4_K` expert down-projection, `Q6_K` hyper-connection projection, `IQ4_XS` expert gate/up). Each went through the same exact-lane gate (62/62 comparisons) and a 5-pair timing against the then-current head. **Three were kept** (patches 19, 20 and 21 of the `v1.2.0` series); three were reverted, one of them by a large margin (details below).
3. **Timed the 21-patch head against stock on `UD-IQ4_XS`** (2026-12-16, 8 counted pairs after an 8-minute heat soak, `b12973` base, `quiet: clear`, one compiler for both arms; the harness note on this run mentions a possible warm-up drift in absolute speeds, which the alternating pairs mostly cancel in the ratios but which can add noise):

| Case (`UD-IQ4_XS`) | Stock median | Tuned (21 patches) median | Mean paired gain ± SE | Noise flag |
|---|---:|---:|---:|---|
| Short decode | 62.50 tok/s | 71.68 tok/s | **+14.14 ± 0.39 %** | clean (SE 0.393 %, just under the limit) |
| 10k decode | 60.91 tok/s | 69.52 tok/s | **+13.90 ± 0.52 %** | noisy (SE 0.52 %, base CV 1.01 %) |
| 10k prefill | 1,007.1 tok/s | 1,062.7 tok/s | **+5.43 ± 0.09 %** | clean |
| MTP depth-1 chat decode | 74.93 tok/s | 80.91 tok/s | **+7.82 ± 0.30 %** | clean |

**What I do not know about this quant:**
- `UD-IQ4_XS` was **not** timed on `v1.2.0`. The three new patches were gated on `b12973` for this quant and, on `v1.2.0`, with both `UD-Q4_K_XL` and `UD-IQ4_XS` (see the paragraph below the quality comparison).
- The long-context checkpoints (20k, 32k) and the quality checkpoint were run on `UD-IQ4_XS` for the 18-patch head, **not** for the 21-patch head.
- The 8-pair run above is not directly comparable to the 10-pair 18-patch run in step 1 (different night, and probably a different compiler build); I did not run 18 patches against 21 patches on `UD-IQ4_XS`.
- **The three new patches did not show a gain or a regression on `UD-Q4_K_XL`.** A 10-pair paired run on `UD-Q4_K_XL` (`b12973`, 18-patch head against 18 + 3 patches, 2026-12-17) gave +0.51 ± 0.41 % short decode, −0.20 ± 0.58 % 10k decode, −0.005 ± 0.05 % prefill and +0.42 ± 0.31 % MTP, each within about 1.2 SE of zero; at roughly ±2 SE the ranges are −0.3 … +1.3 % (short decode), −1.4 … +1.0 % (10k decode), ±0.1 % (prefill) and −0.2 … +1.0 % (MTP), so a small gain or a small loss is not excluded (the decode cases are noisy). I did not check by tracing which of the three kernels run at all on `UD-Q4_K_XL`; from the tensor types, `UD-Q4_K_XL` uses `Q5_K`/`Q6_K` expert down-projections and `Q8_0` hyper-connection projections.

**Tuned `UD-IQ4_XS` against tuned `UD-Q4_K_XL`, the same binary (2026-12-20, indicative, partial: 9 of 10 counted pairs).** This is the comparison behind the recommendation. Both arms ran the 21-patch build on `llama.cpp` `b12973` (head `8152985bf`, not `v1.2.0`), alternating model files pair by pair on a quiet Mac, with the usual 8-minute heat soak and one uncounted warm-up pair. The memory guard counted three pairs as invalid (global pageouts of 3 to 5 pages in a timed segment; swap-ins and swap-outs flat, the server's own page-ins at most 65). Two of those pairs were discarded and re-run; the third, pair 10, stopped the run under our strict rule (more than 2 invalid pairs), so **9 valid counted pairs** remain and the run is not complete. Gain = `UD-IQ4_XS` rate ÷ `UD-Q4_K_XL` rate − 1 (for time to first token, positive means `UD-IQ4_XS` waits less). The run wrote no summary when it stopped, so I computed the means and standard errors myself from the nine printed per-pair ratios ([`results/cumulative/iq4xs-vs-xl-20261220-partial.md`](results/cumulative/iq4xs-vs-xl-20261220-partial.md)), which are rounded to 0.01 %.

| Case | Mean paired gain ± SE (9 pairs) | Range over pairs | SE above the 0.40 % noise limit? |
|---|---:|---|---|
| Short decode | **+4.92 ± 0.46 %** | +3.95 … +8.51 % | yes (SE 0.46 %) |
| 10k decode | **+4.48 ± 0.57 %** | +1.19 … +7.71 % | yes (SE 0.57 %) |
| 10k prefill | +0.15 ± 0.02 % | +0.06 … +0.26 % | no |
| MTP depth-1 chat decode | **+2.99 ± 0.07 %** | +2.81 … +3.29 % | no |
| TTFT, first request to a fresh server (50 tokens) | +3.15 ± 1.02 % | −2.17 … +7.96 % | yes (SE 1.02 %); the mean is about 3 SE above zero, but pairs range from −2 % to +8 % |
| TTFT, 50 tokens | +1.97 ± 0.85 % | −1.28 … +6.14 % | yes (SE 0.85 %); the mean is about 2 SE above zero, with pairs from −1 % to +6 % |
| TTFT, 10,000 tokens | +0.11 ± 0.03 % | −0.01 … +0.23 % | no |

**How to read it.** On this Mac, `UD-IQ4_XS` decoded about 4–5 % faster than `UD-Q4_K_XL` in plain decode and about 3 % faster with MTP depth 1, and was slightly faster at prompt processing (prefill +0.15 ± 0.02 %, 10k-prompt TTFT +0.11 ± 0.03 %: a small effect, about 0.1 %). The decode ranges are wide (4.0 to 8.5 % in short decode; one pair out of nine well above the rest), so I would quote "about 4–5 %", not a precise number. The 50-token TTFT gains (+1.97 ± 0.85 % and +3.15 ± 1.02 %) are small, with a wide spread between pairs. Limits: indicative only, as a partial run; `b12973`, not `v1.2.0`; one night; I only checked each SE against the 0.40 % limit and give no clean/noisy verdict, because the stopped run has no base CV (the printed lines do not include per-arm values); absolute tok/s were not recorded in the lines I used. **Quality on our checks:** GPQA 37/50 on both quants, IFEval 77/100 on `UD-IQ4_XS` against 79/100 on `UD-Q4_K_XL` (128/154 against 131/154 instructions). These are separate runs of the same 50 and 100 items with the same seeds and sampler (not a paired run between the two quants), on the 18-patch head on `b12973`. Compared item by item afterwards: GPQA 4 items lost and 4 gained (exact two-sided *p* = 1.0); IFEval prompts 9 lost and 7 gained (exact two-sided *p* = 0.80). **No significant difference was measured.** With 50 and 100 items this can only see large differences, so it does not show the two are equal. The `UD-IQ4_XS` run is identical to stock `UD-IQ4_XS` on all 150 generations; it is not the 21-patch build and not `v1.2.0`. Choose `UD-Q4_K_XL` if you want the format every older number here was measured on.

**`UD-IQ4_XS` on `v1.2.0` (2026-12-20 and 2026-12-21): gate yes, quality run yes, timing no.** On `UD-IQ4_XS`, stock `v1.2.0` gave the same outputs as stock `b12973` on all 33 gate fixtures, except the MTP draft head (the intended upstream change in `v1.2.0`, PR `#33778`: on the two draft-head fixtures 28 of 126 draft rows change their top-1 token and the mean draft negative log-likelihood changes by +0.19). The 21-patch build (head `7f92a3036`) was **byte-identical to stock `v1.2.0` on `UD-IQ4_XS` on 62/62 gate comparisons over 2 passes**, and on the 20k and 32k long-context checks (65/65 logit rows each). **Quality run of the tuned build on `v1.2.0` (2026-12-21): QUALITY PASS.** The 21-patch build (head `7f92a3036`, `UD-IQ4_XS`, thinking off, MTP off, `-c 65536 -np 1`, the same items, seeds and sampler as the earlier `UD-IQ4_XS` run) scored GPQA 37/50 and IFEval 77/100, with 0 discordant items either way and **all 150 generations byte-identical** to the stock `UD-IQ4_XS` reference run (stock `b12973`, 2026-12-13). That is the expected result: the main-model logits of stock `v1.2.0` equal stock `b12973`'s and the tuned build equals stock `v1.2.0`. It is a 150-item check with the same limits as the others, not proof for other inputs. The same run was not made with `UD-Q4_K_XL`. Timing of `UD-IQ4_XS` on `v1.2.0` was not done.

<details>
<summary>The six `UD-IQ4_XS` candidates, with gains against their base build (5 pairs, `b12973`)</summary>

All six passed the exact-lane gate. Keep rule as before (a case gains > 3 SE and > 0.3 %, none regresses > 3 SE and > 1.0 %). Full rows, including noise flags, are in [`results/scoreboard-iq4xs.tsv`](results/scoreboard-iq4xs.tsv).

| Candidate | What it does | Short decode | 10k decode | Prefill | MTP decode | Result |
|---|---|---:|---:|---:|---:|---|
| `astra-iq4xs-001` | `Q4_K` expert down-projection: four rows per SIMD group (K = 512) | +0.63 ± 0.79 % | +0.20 ± 0.75 % | +0.01 ± 0.05 % | **+2.12 ± 0.21 %** | kept (patch 19) |
| `astra-iq4xs-002` | `IQ4_XS` gate/up: spread the 16-entry lookup table across SIMD lanes | −7.33 ± 0.80 % | −6.71 ± 0.63 % | −0.12 ± 0.06 % | −8.48 ± 0.18 % | reverted: large regression (cause not profiled) |
| `astra-iq4xs-003` | dense `Q6_K` hyper-connection projection: idle odd lanes take two more rows (K = 256) | **+1.63 ± 0.38 %** | **+1.34 ± 0.41 %** | +0.14 ± 0.06 % | −0.45 ± 0.26 % | kept (patch 20) |
| `astra-iq4xs-004` | `IQ4_XS` gate/up: four rows per SIMD group, one activation load for four rows | −0.42 ± 0.35 % | +0.06 ± 0.41 % | −0.06 ± 0.05 % | **+0.69 ± 0.23 %** | kept (patch 21; 3.07 SE, barely over the rule) |
| `astra-iq4xs-005` | `IQ4_XS` prefill matrix-matrix kernel: take dequantisation codes from SIMD registers | −0.32 ± 0.32 % | −0.45 ± 0.31 % | −5.83 ± 0.03 % | −0.30 ± 0.13 % | reverted: prefill regression |
| `astra-iq4xs-006` | `Q6_K` hyper-connection verify matmul: 64 output rows per group at 2–3 inputs | +0.20 ± 0.35 % | +0.68 ± 0.50 % | +0.06 ± 0.03 % | −2.80 ± 0.21 % | reverted: MTP regression |

Patch 20's keep run had one quiet-monitor event whose pairs were discarded and rerun. Candidates 002 and 006 had noisy cases (the loop flagged them for a quiet re-run); they were not re-run.

</details>

<details>
<summary>How the `UD-IQ4_XS` kernel gate and quality checks worked, and what the new loop reused</summary>

- Same harness as for `UD-Q4_K_XL`, pointed at the `UD-IQ4_XS` files by a model profile; the stock `UD-IQ4_XS` logit hashes differ from the `UD-Q4_K_XL` ones, so these are separate references. The long and quality checkpoints use the same fixtures and seeds.
- Eight MTP fixtures depend on the model (hidden-state hashes, accept/reject labels), so their `UD-IQ4_XS` manifests were frozen from the stock `UD-IQ4_XS` run itself; for those eight, the stock-vs-tuned hash comparison is the real test. The draft-head fixtures take their input rows from `UD-Q4_K_XL`'s hidden states, so the draft head's kernels were tested on `UD-Q4_K_XL` activations with `UD-IQ4_XS` weights.
- "Which patches fire" was determined by listing the Metal pipelines each fixture compiles (presence, not hit counts) and by reading tensor types; patches 1, 3 and 13 (`astra-001`, `-007`, `-024`) have no pipeline of their own and were judged by reading the code. Hit counts were not measured.

</details>

## MTP and answer quality (full IFEval)

The v1.0 write-up said MTP-on answer quality was untested. A 100-prompt check had hinted at a loss (76/100 with MTP depth 1 against 79/100 without), so I ran **all 541 IFEval prompts** (plus the same 50 GPQA items). MTP drafts the next token with the model's own small head and checks the guess in a single verification pass; if the speed-up were costing answers, this is where it should show.

**Result: no evidence of a quality loss, but a loss of up to about 2.5 percentage points is not excluded.** With MTP depth 1, IFEval prompt-level accuracy was **428/541 (79.1 %) against 432/541 (79.8 %) without MTP**: 4 prompts (0.7 points) lower, 12 prompts lost and 8 gained, exact two-sided *p* = 0.50. The 95 % interval for the paired difference is **−2.4 to +0.9 points**. A second no-MTP run with different random seeds landed 5 prompts *above* the first (437/541), so two plain runs already differ by about as much as MTP does here.

| Run (all `UD-Q4_K_XL`, 18-patch head `7521efd5e`, thinking off, `-c 65536 -np 1`) | GPQA 50 | IFEval prompt-level | IFEval instruction-level | Paired against plain run A (prompt-level) |
|---|---:|---:|---:|---|
| A: plain (reference) | 37/50 | 432/541 (79.8 %) | 716/834 | — |
| B: MTP depth 1, same seeds | 35/50 | 428/541 (79.1 %) | 711/834 | 12 lost / 8 gained, two-sided *p* 0.50, CI −2.4 … +0.9 pts |
| C: plain, different seeds | 39/50 | 437/541 (80.8 %) | 724/834 | 32 lost / 37 gained, *p* 0.63, CI −2.1 … +3.9 pts |

**Limits, in plain words:**
- One seed set per arm. The intervals treat prompts as independent and do not capture how much a single prompt's answer changes from seed to seed.
- GPQA has only 50 items; those rows are given for completeness, not as a result.
- Thinking off only; MTP depth 1 only (depth 2, other quants, long context and thinking-on were not tested); sampled decoding (T = 0.7), not greedy.
- Run on the **18-patch head on `b12973`**, not on `v1.2.0`. `v1.2.0` changed the MTP draft head (PR `#33778`), so this result does not carry over automatically.
- Speed was not measured in these runs (normal-use machine).

**Quality checkpoint on `v1.2.0` (2026-12-19), stock `v1.2.0`, `UD-Q4_K_XL`, thinking off, MTP off, the same seeds and sampler as the `b12973` reference:** **PASS**. GPQA 50 scored 37/50 and IFEval 100 scored 79/100 (131/154 instructions), the same as stock `b12973`, with 0 discordant items, and **all 150 generations were byte-identical** to stock `b12973`'s (reasoning and final text, which fits the main-model logits being byte-identical between the two versions). **Not run:** the same checkpoint on the 21-patch build itself (the gate says it produces stock `v1.2.0`'s logits at the checked shapes, so identical outputs are expected, but that is an expectation, not a measurement), and the same checks with MTP on or thinking on (`v1.2.0` changed the MTP draft head).

<details>
<summary>Setup and statistics for the 541-prompt IFEval runs</summary>

- **Build and model:** tuned 18-patch head (`7521efd5e`, `b12994`), `UD-Q4_K_XL` first shard, `llama-server -c 65536 -np 1 --jinja`, thinking off.
- **Sampler and seeds:** Qwen's non-thinking settings (T 0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5), one pinned seed per item (`seed_base + key`; run C uses another seed base). GPQA ceiling 32,768 tokens, IFEval 16,000; no run hit the ceiling.
- **IFEval:** all 541 prompts of `google/IFEval`, scored with the strict verifiers from `lm-eval` (834 instructions); the 100-prompt slice used earlier is a subset. Where the official verifier draws a random value (item 1122) the scorer is seeded, as in the quality checkpoint.
- **Statistics:** exact McNemar test on the prompts where two runs disagree; the 95 % interval is a Wald interval for paired proportions, `(c − b)/n ± 1.96·√(b + c − (c − b)²/n)/n` with n = 541; the instruction-level numbers in the harness use a prompt-clustered bootstrap (B: −0.6 points, CI −1.8 … +0.6).

</details>

## Agents on one slot sharing a long system prompt

This is for people who use a local `llama-server` as the back end of an agent: a main agent that starts sub-agents, all sharing a long system prompt and tool list. It is a server setting, not a kernel patch, and it is separate from the speed numbers above.

**The problem.** With one request slot (`-np 1`) the server holds one conversation's state at a time. When the next request is another conversation that shares most of its beginning, in the history I observed (one slot, an initially empty host cache) the default slot logic reused the slot and **did not save the outgoing conversation** to the server's host prompt cache (a cache in RAM for the states of earlier conversations, sized by `--cache-ram`). When the first agent comes back for its next turn, its whole prompt is read again. With a Qwen4-35B-A3B prompt of about 21,000 tokens on my M3 Max that costs **about 21 seconds per follow-up**, although only about 50 to 560 of its tokens are new. (This model mixes linear and sparse attention layers, so the server cannot simply rewind a slot to the shared start without a saved checkpoint.)

**The fix I tested.** Start the server with `--slot-prompt-similarity 0` (and a host cache, `--cache-ram`, here 2–4 GiB):

```bash
llama-server -m MODEL -c 65536 -np 1 --cache-ram 4096 --slot-prompt-similarity 0
```

With the flag, in the requests I measured, the outgoing conversation was saved to the host cache and the next turn of that conversation restored it. That is what I saw for this workload, not a guarantee for every workload (whether a state is saved or found depends on the server's slot-choice rules and on the cache having an eligible entry). In my tests a follow-up's prompt time fell from **about 21 s to 0.15–0.8 s**.

**A reproducible test with no private text.** `tools/s3a-repro/s3a_repro.py` builds two synthetic conversations A and B that share 19,301 tokens, then sends A, B, A plus a follow-up (A2), B plus a follow-up (B2). Server prompt time in seconds and tokens reused (`cache_n`), default / `--slot-prompt-similarity 0`; `UD-Q4_K_XL`, `-c 32768 -np 1 --cache-ram 2048`, M3 Max, normal use (not a benchmark), one run per setting:

| Request | Prompt tokens | `llama.cpp` `59b716523`: tokens reused | Prompt time | `llama.cpp` master `08c00f2be`: tokens reused | Prompt time |
|---|---:|---:|---:|---:|---:|
| A (first) | 21,104 | 0 / 0 | 19.95 / 19.91 s | 0 / 0 | 19.85 / 20.10 s |
| B (shares 19,301 with A) | 19,902 | 0 / 0 | 18.94 / 19.48 s | 0 / 0 | 19.28 / 19.51 s |
| A2 (A + follow-up) | 21,300 | 0 / **21,100** | 21.23 / **0.29 s** | 0 / **21,100** | 21.50 / **0.30 s** |
| B2 (B + follow-up) | 19,956 | 0 / **19,898** | 19.34 / **0.16 s** | 0 / **19,898** | 19.15 / **0.17 s** |

The generated ids (8 per request) were equal in both settings. The same behaviour showed up with **real agent requests** (a root agent and three sub-agents, then a follow-up for each; the text is private, so only counts are public): the four follow-ups processed 21,372 / 19,940 / 19,943 / 19,942 tokens by default and **190 / 558 / 48 / 560** with the flag; prompt time 24.00 / 21.80 / 20.63 / 20.80 s against 0.39 / 0.79 / 0.15 / 0.78 s.

**Limits and costs, plainly:**
- **Observations, not benchmarks.** All of this ran under normal use, not a quiet machine; the two master arms ran about 15 hours apart on the same build. One run per setting, so I have no spread to give. The times are server prompt times, not a full agent loop.
- **Not every switch is affected.** In the real run, two sub-agent requests that followed another sub-agent already reused 19,380 tokens from a checkpoint in both settings. The cost shows up when an agent returns after another conversation used the slot.
- **Tested with MTP off**, on `UD-Q4_K_XL`, on one Mac, on two `llama.cpp` versions (`59b716523`, master `08c00f2be`), **not on `v1.2.0`** and not with our patches built in (the test is about the server's slot logic, not about kernels).
- **The flag gives up the default similarity-based slot choice.** With two slots (`-np 2`), the least-recently-used choice cost reuse once in my 2-slot test; with two slots each agent can keep its own slot anyway, and the host cache added nothing there.
- **Memory:** each saved conversation state was 550–586 MiB at about 20k tokens (about 835 MiB with its checkpoints), and `--cache-ram` caps the total. The synthetic test was admitted with an estimated peak of 33 GiB (a computed estimate, not a measured peak) on this 64 GB Mac.
- **Output vs a fresh read:** restoring from the host cache gave the same sampled token ids as the server's own in-slot reuse at the same position and suffix (greedy ids from log-probabilities, two runs each). In one of eight real requests, a from-scratch read gave a different result: it stopped after 2 tokens, while the reused and the restored paths produced 40, and the first token agreed. A plausible explanation is the different batch shapes (a 48-token batch after 19,895 reused tokens against one prompt of 19,943 tokens processed in chunks), but I did not compare full state or logits and did no experiment that separates batch shape from other effects of reusing state, so I cannot call it the cause. The in-slot reuse in stock `llama.cpp` (no flag, no host cache) gave the same 40 tokens, so the difference is not specific to the host cache. I accepted output that varies with batching for this use.

**The related checkpoint problem (S3b).** A different fix, extra periodic checkpoints for hybrid models, is a prototype I described in a comment on the upstream request: [ggml-org/llama.cpp#24055](https://github.com/ggml-org/llama.cpp/issues/24055#issuecomment-7751778061). In a two-agent test the second agent resumed at 18,432 tokens and read its prompt in 1.7 s instead of 21 s, with matching ids and top-20 log-probabilities at the sampled positions. That is **not** in this repository and not a patch I ship; it is a proposal to the `llama.cpp` maintainers, and as of 2026-12-18 no maintainer had replied there.

<details>
<summary>How the server decides, and how to run the reproducer</summary>

- **Why the default misses:** from reading `tools/server/server-slot-sched.cpp` and `server-context.cpp` (master `08c00f2be`; the same lines are in `59b716523`), the slot is chosen by prompt-prefix similarity, and the outgoing state is saved to the host cache only if the part of the old prompt that can be kept is under 50 % (`f_keep < 0.5`), on the least-recently-used path, or when the cache already holds a better entry. Here `f_keep` was 0.91–0.97 and the cache was empty, so nothing was saved. That is my reading of the code plus the observed behaviour, not a statement from the maintainers. As I read it, `--slot-prompt-similarity 0` switches slot choice to least-recently-used, which saves the outgoing state.
- **Reproducer:** [`tools/s3a-repro/`](tools/s3a-repro/README.md) (standard-library Python, client only; it does not start a server). Start a fresh server for each setting, run `s3a_repro.py run`, then `s3a_repro.py compare`. The client tokenizes with the server's own `/tokenize`, sends token arrays, and stops if the server's `cache_n + prompt_n` differs from its own count. The four result files from the runs above are in [`results/s3a/`](results/s3a/).
- **Real-agent run (private text):** `-c 65536 -np 1 --cache-ram 4096` on `59b716523`, default against `+ --slot-prompt-similarity 0`; 8 requests; saved states 550.7–586.2 MiB; at most 2 cache entries (1,832 MiB). One request (`sub2-2`) generated 2 tokens from a fresh read and 40 after a restore; stock's own in-slot reuse gave the same 40 tokens as the restore, in two runs each, so the difference also appears when state is reused without the host cache.

</details>

---

## Why I tried this

After tuning Inkling 2 Mini on Strata ([`inkling-2-mini-metal-kernel-tuning`](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning)), I wanted to see what the same correctness-gated AI loop could win on `llama.cpp`'s brand-new Metal support for Qwen4-35B-A3B (`PR #33626`, merged 2026-12-03). A rough estimate before writing any code suggested real headroom: `UD-Q4_K_XL`'s main weight file is 24.72 GB for 35B parameters (~5.6 bits per weight), so ~3B active parameters is roughly ~2.1 GB of weight reads per generated token (estimate, not measured). At stock `llama.cpp`'s 59 tok/s, that is only ~125 GB/s—less than a third of an M3 Max's stated 400 GB/s memory bus (Apple's spec). Our command-buffer profile confirmed why: the big matrix multiplications were already fast, but every token fired **~2,179 small GPU dispatches** across **~1,391 serial memory barriers** (points where the GPU waits for one step to finish before starting the next), plus poorly packed launch grids on small recurrent and gate steps.

---

## How the loop works

The workflow borrows the pattern—not the code—from Andrej Karpathy's [`autoresearch`](https://github.com/karpathy/autoresearch) and our earlier Inkling loop. Different AI models handled separate roles—writing patches without touching the GPU, building the gate tool and runner, reviewing code, orchestrating runs, and drafting these docs (see [CREDITS.md](CREDITS.md) for the model-by-model list).

One Python runner owns the MacBook's GPU so nothing competes on the memory bus. (The same runner, pointed at the `UD-IQ4_XS` files, drove the second, smaller loop described in [A smaller quant](#a-smaller-quant-ud-iq4_xs); the rebase onto `v1.2.0` needed no new patch work, only a new stock reference, a full gate and a new timing run.) For every queued patch, it builds `llama-server` and our diagnostic dump binary in an isolated worktree, checks that the diff stays inside `ggml/src/ggml-metal/`, runs our **exact-lane gate** (62 comparisons against stock `59b716523` across two launches), and then runs a **paired alternating benchmark** against the current head (1 warm-up pair + 5 counted pairs across short decode, 10k decode, 10k prefill, and MTP depth-1 chat decode at `-c 16384 -np 1`) under quiet-Mac monitoring. A patch is kept only if at least one case gains **`> 3 standard errors` (SE) and `> 0.3 %`**, with no case losing **`> 3 SE` and `> 1.0 %`**. Non-kept runs with any noisy case (`SE > 0.40 %` or base `CV > 1.0 %`) are held as `noisy-revert` so promising ideas can be re-measured at 10 pairs. Full details are in [docs/measurement.md](docs/measurement.md).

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

Rather than a chronological diary, all **44 unique candidates** from the first loop on `UD-Q4_K_XL` (**51 runs**: **18 kept**, **26 non-kept**) are grouped below into **five idea families**, ordered by logical dependency and complexity. The 6 candidates from the second loop on `UD-IQ4_XS` form a sixth family. Failed attempts sit beside wins—they show where M3 Max hardware limits already bite.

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

### 6. Expert and dense kernels for `UD-IQ4_XS` (second loop: 3 kept, 3 reverted)

**The idea:** `UD-IQ4_XS` stores some tensors in formats that `UD-Q4_K_XL` does not use (`Q4_K` expert down-projections, `IQ4_XS` expert gate/up, a `Q6_K` hyper-connection projection), and three of the 18 kept patches barely run on it. The same "fill the idle lanes" idea as patch 7 applies to the new formats.

**What worked (3 kept):** four rows per SIMD group in the `Q4_K` expert down-projection (**patch 19**, **+2.12 ± 0.21 %** MTP); idle odd lanes taking two more rows in the `Q6_K` hyper-connection projection (**patch 20**, **+1.63 ± 0.38 %** short decode, noisy); four rows per group in the `IQ4_XS` gate/up kernel (**patch 21**, **+0.69 ± 0.23 %** MTP, the weakest keep). **What failed (3):** spreading the `IQ4_XS` lookup table across SIMD lanes (**−7.3 %** short decode, cause not profiled), a register-based prefill dequantisation (**−5.8 %** prefill) and a wider `Q6_K` verify matmul (**−2.8 %** MTP). All gains are against the build before, on `UD-IQ4_XS`, `b12973`; on `UD-Q4_K_XL` the three kept patches showed neither a gain nor a regression in one 10-pair run (a small effect either way is not excluded). Tables are in [A smaller quant](#a-smaller-quant-ud-iq4_xs).

---

## Engram placement, built-in MTP, and 4-bit quant formats

Before starting the kernel loop, we measured three Qwen4 serving choices on unmodified stock `llama.cpp` `59b716523` (2026-12-04, quiet Mac, 140 W AC, `-c 12288 -np 1`) and later re-tested MTP depth on the tuned head (`-c 16384 -np 1`):

- **Leave the Engram on default lazy mmap (`--lazy-mode auto`).** Keeping all 11.5 GB resident (`--lazy-mode off`, ~35.7 GB RAM) or pinning it to CPU (`-ot per_layer_token_embd=CPU`) measured within 0.4 % of the default (~26.5 GB RAM) on every case, with identical outputs—saving **~9 GB of RAM for free** (measured from a warm page cache; cold SSD start not measured).
- **MTP depth 1 was faster on every measured prompt here; depth 2 depends on the text.** On three fresh stock chat prompts (thinking off, 384 tokens each), MTP depth 1 gained **+9.7 %** on a story, **+23.2 %** on an explanation, and **+37.3 %** on Python code (+23.4 % average); depth 2 jumped to **+45.0 %** on code but dropped to **+1.1 ± 0.41 %** *(flagged noisy)* on a story (+23.7 % average); depth 3 lost **−12.6 %** on a story. MTP cost **~9 % on 10k prefill** (880 vs 969 tok/s on stock; note that in this Phase 1 stock run, absolute prefill drifted up ~8 % over rounds 0–4 across all configs alike, giving base CV 2.23 % and ±4 % absolute uncertainty, though paired ratios stayed tight at SE ≤ 0.18 %). On our 14-keep tuned head (`4d71c2039`, 2026-12-07, 10 quiet pairs), MTP depth 2 edged out depth 1 by **+0.97 ± 0.21 %** across the three chat prompts combined (79.83 vs 79.06 tok/s; acceptance 57.2 % vs 75.8 %). **Caveat:** MTP verification runs 2–4 rows at once, so under greedy decoding its output diverges from plain single-token decoding (after ~170 tokens in our stock smoke test; see below), and MTP-on answer quality had not been tested when these baselines were run (a later 541-prompt IFEval check is in [MTP and answer quality](#mtp-and-answer-quality-full-ifeval)).
- **4-bit quant formats (`UD-IQ4_XS` is faster on stock, parked for later):** on stock `llama.cpp` (10 quiet rounds, `-c 12288`), Unsloth's smaller `UD-IQ4_XS` (20.52 GB shard 1) decoded **+6.56 ± 0.31 %** faster at short context (63.0 vs 59.1 tok/s) and **+6.82 ± 0.21 %** at 10k context (61.4 vs 57.5 tok/s) at equal prefill (1,005 vs 1,004 tok/s). `UD-IQ4_NL` gained +1.09 / +1.29 % decode and +1.64 % prefill, while `UD-Q4_K_M` was **−2.62 ± 0.17 % slower** on short decode and **−2.13 ± 0.41 %** *(flagged noisy)* on 10k decode despite a smaller file. We kept `UD-Q4_K_XL` as our reference through `v1.0.x`. `UD-IQ4_XS` was later gated and timed on the tuned kernels: see [A smaller quant](#a-smaller-quant-ud-iq4_xs).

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

**What this means:** our gate never compares across batch shapes—it compares candidate against stock at the **same batch shape**. It is also a likely reason why MTP greedy decoding diverges from single-token decoding (verification runs 2–4 rows). **Caveat:** we have **not** downloaded or run a full 16-bit (BF16) Qwen4 reference, so we cannot say whether the 32-bit or 16-bit activation path is closer to full-precision Qwen4; this is an observation of stock `llama.cpp`, not an upstream bug claim.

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

Every one of the **21 kept patches** (18 on `b12973`, 21 on `v1.2.0`) sits on the **exact lane**—no floating-point reduction reorders, no lower precision, and no tolerance budgets. On an **M3 Max (64 GB)** with **`UD-Q4_K_XL`** and one request slot (`-np 1`), **the checked logit rows and specified MTP artifacts matched the stock build of the same `llama.cpp` version (`59b716523` for the 18-patch series, `v1.2.0` for the 21-patch series) for our fixed fixtures at the same shapes** (exact SHA-256 on every checked 248,320-entry 32-bit float logit row, zero non-finite values, using our callback-off `llama-qwen4-dump` tool). On `v1.2.0` the whole gate was redone with a new stock reference built on 2026-12-18 (and, before the GPU run, every Metal source of the patched tree was compiled offline with 0 errors, 2026-12-17):

- **On `v1.2.0` (2026-12-18):** stock `v1.2.0` against its own reference: 62/62 identical over 2 passes (so stock is deterministic on the new code paths); the 21-patch head against stock `v1.2.0`: **62/62 identical** over 2 passes, and the 20k and 32k long checkpoints identical. The fixture list is the same 33 fixtures as below; the manifests were regenerated and differ from the `b12973` ones only by two new fused-op log lines (a direct depthwise convolution is now used, and the sparse-attention row-list path stays off on Metal).
- **On `v1.2.0` with `UD-IQ4_XS` (2026-12-20):** the 21-patch build matched stock `v1.2.0` on 62/62 comparisons over 2 passes and on the 20k/32k checks; stock `v1.2.0`'s `UD-IQ4_XS` outputs equal stock `b12973`'s on all fixtures except the MTP draft head. See [A smaller quant](#a-smaller-quant-ud-iq4_xs).
- **Stock `v1.2.0` against stock `59b716523` (information, not a gate):** the main model's logits were **byte-identical** on all 19 non-MTP fixtures and on the MTP hidden-state and replay fixtures. Only the MTP draft head changed (intended upstream, PR `#33778`): on the draft-head fixtures 25 of 126 draft rows changed their top-1 token and the mean draft negative log-likelihood rose by 0.19. This is a result of upstream's change, not of our patches.
- **62/62 per-candidate fixture comparisons** (31 fixed-text fixtures × 2 separate launches): full single-token decode across 4 texts (`factual`, `code`, `tool_call`, `poetry`; 2,345 rows); a 3,000-token prompt exceeding the sparse-attention indexer's `top_k = 2048` (256 decode rows); server-shaped prefill chunks up to 512 tokens; **micro-batch kernel-switching thresholds** (`-ub` = 2, 3, 4, 5, 8, 9, 16, 31, 32, 33); and **14 MTP fixtures at depths 1 and 2** compared against **same-shape stock MTP** (target hidden states, teacher-forced draft-head logits, live greedy traces, and verification replay after accept, reject, and recurrent-state rollback).
- **Long-context checkpoints (`-c 65536 -np 1`):** all **65/65 checked logit rows (the last prefill row plus 64 decoded rows)** matched stock on both the **20,480-token** and **32,768-token** prefill fixtures.
- **End-to-end quality checkpoint (`llama-server -c 65536 -np 1`, MTP off, thinking off, pinned seeds):** GPQA Diamond 50 **37/50** vs 37/50, IFEval 100 **79/100** (131/154 instructions) vs 79/100, **0 discordant items**, and **50/50 GPQA answers + 100/100 IFEval responses matched stock byte for byte**.

**Here is what our checks do *not* prove (plain blind spots):**

- **Finite fixtures, not a universal guarantee:** matching stock on our 31 fixed fixtures and 150 sampled quality prompts does not exhaustively verify arbitrary inputs, arbitrary prompt lengths, or untested batch-size combinations.
- **MTP scope and untested modes:** **MTP depth 3 and higher were not tested** in the gate. No equality between MTP and non-MTP decoding is claimed—our gate checks tuned MTP against same-shape stock MTP only (in our stock greedy smoke test, MTP already diverged from non-MTP decoding after ~170 tokens because verification runs multi-row batches). **MTP-on answer quality** was checked once, on the 18-patch head on `b12973` with all 541 IFEval prompts (no evidence of a loss, a drop of up to ~2.5 points not excluded; [MTP and answer quality](#mtp-and-answer-quality-full-ifeval)); it was **not** run on `v1.2.0`, whose MTP draft head differs.
- **Single request slot only (`-np 1`):** we never tested our kernels under multi-slot concurrent serving (`-np ≥ 2`) or continuous batching with mixed requests. The slot and host-cache experiments in [Agents on one slot](#agents-on-one-slot-sharing-a-long-system-prompt) used stock `llama.cpp` (one slot, plus a small two-slot test) and are about server behaviour, not our kernels.
- **Quality on `v1.2.0`:** with `UD-Q4_K_XL` the quality checkpoint ran on **stock** `v1.2.0` only (PASS, 150/150 generations identical to stock `b12973`), not on the 21-patch build, for which the check is the logit-hash gate only. With `UD-IQ4_XS` it ran on the 21-patch build (PASS, 150/150 generations identical to stock `UD-IQ4_XS`). The other quality checks above and in `docs/results.md` ran on `b12973`.
- **Thinking-on quality was only checked up to patch 10 (on `b12973`):** at 10 keeps (`a03e42f80`, `effort = low`), GPQA 44/50 and IFEval 80/100 matched stock on **50/50 GPQA and 100/100 IFEval responses**; thinking-on quality was **not** re-run after patches 11–18, and not on `v1.2.0`.
- **Vision (`mmproj-BF16.gguf`) was not checked** on the tuned build.
- **Two quant formats and one Mac:** `UD-Q4_K_XL` is the format of all older numbers and `UD-IQ4_XS` the recommended one from `v1.1`; `UD-IQ4_XS` was gated, quality-checked and timed on `b12973` (18 patches), and gated and quality-checked on `v1.2.0` (21 patches) but not timed there (see [A smaller quant](#a-smaller-quant-ud-iq4_xs) for what was and was not run). Other quants (`UD-IQ4_NL`, `UD-Q4_K_M`, `Q8_0`, `BF16`), other models, and other Apple Silicon chips (M1/M2/M4/M5) were not tested; everything ran on an M3 Max (64 GB).
- **No `llama-qwen4-dump`-free build re-timed separately:** our benchmarks and checkpoints ran on binaries built with `tools/qwen4-dump/` present in the tree (which adds a separate binary without modifying `llama-server` or `ggml/src/ggml-metal/`). The 18-patch series without `tools/qwen4-dump/` (`aeafc55cbeeab806fb2be4e77291d418439c08d0`) applies cleanly to stock `59b716523` via `git am`, builds `llama-server`, and its `ggml/src/ggml-metal/` files are byte-identical to our tested tree. The same holds for the 21-patch series on `v1.2.0` (tree `ee692607f0ff101b4cb03c6cfc707224e1859258`; `apply.sh` run end to end on a clean clone on 2026-12-18; the `ggml/src/ggml-metal/` files are byte-identical to the tested tree).
- **Per-patch gains were not re-measured on `v1.2.0`.** Only the cumulative 21-patch run was. The per-patch numbers in the patch tables come from `b12973` builds, and patches 19–21 from `UD-IQ4_XS`.
- **One timing run on `v1.2.0`:** the headline numbers are a single 10-pair run (both decode cases flagged noisy by base CV), not a pair of runs as for `b12973`.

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
- [`patches/llama.cpp-v1.2.0/`](patches/llama.cpp-v1.2.0/README.md) (**current, `v1.1`**): the **21 Metal kernel patches** (`0001`–`0021`) for `llama.cpp` `v1.2.0`, `apply.sh`, and `LICENSE-LLAMA.CPP`.
- [`patches/llama.cpp-b12973/`](patches/llama.cpp-b12973/README.md) (previous): the **18 Metal kernel patches** (`0001`–`0018`) for `59b716523`, `apply.sh`, and `LICENSE-LLAMA.CPP`.
- [`tools/qwen4-dump/`](tools/qwen4-dump/README.md): optional 3-patch series adding `llama-qwen4-dump`, the C++ streaming logit/MTP **diagnostic building block** used by our internal gate (it applies to both bases). The `v1.0.x` and `v1.1` releases do not ship the Python automation harness, fixture manifests, frozen token IDs, or frozen stock reference hashes needed to re-run our full 62-comparison gate suite.
- [`tools/s3a-repro/`](tools/s3a-repro/README.md): a small client that reproduces the one-slot prompt-cache behaviour in [Agents on one slot](#agents-on-one-slot-sharing-a-long-system-prompt), with no private text.
- [`docs/results.md`](docs/results.md), [`docs/measurement.md`](docs/measurement.md), [`results/scoreboard.tsv`](results/scoreboard.tsv), [`results/scoreboard-iq4xs.tsv`](results/scoreboard-iq4xs.tsv) and [`results/cumulative/`](results/cumulative/): every measurement, noise flag, and non-kept run.

1. Make sure you have macOS on Apple Silicon, Xcode Command Line Tools (`clang`, Metal), `git`, and `cmake` (`ninja` is used automatically if installed).
2. **Current series (`v1.1`, `llama.cpp` `v1.2.0`):** run `./patches/llama.cpp-v1.2.0/apply.sh ./llama.cpp ./build-qwen4-metal`. It does the same as the script below, on tag `v1.2.0` (commit `7b923e60a`) with branch `qwen4-tuned-v1.2.0` and all 21 patches; the patched server reports `1.2.0-dev (build 13389, ...)`. **Published `v1.0.x` series (`b12973`):** run `./patches/llama.cpp-b12973/apply.sh ./llama.cpp ./build-qwen4-metal`. That script resolves both paths relative to your current directory, clones upstream `llama.cpp` (or uses an existing clean checkout), creates branch `qwen4-tuned-b12973` at commit `59b716523`, applies all 18 patches with `git am`, builds `llama-server` in `./build-qwen4-metal/bin/llama-server`, and prints its `--version`. *(Note: `llama.cpp`'s CMake build sets the build number from `git rev-list --count HEAD`, so on a full-history clone the patched server normally reports `build 12991` [12,973 base commits + 18 patch commits] with a local commit hash from `git am`—not a newer upstream release; adding the 3 optional `qwen4-dump` patches makes it `12994`, and shallow clones report different counts.)*
3. Serve `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (recommended; or `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`, the format of all older numbers, each with its own `...-00002-of-00002.gguf` engram shard, whose content is identical for both) with `./build-qwen4-metal/bin/llama-server -c 65536 -np 1` (leaving `--lazy-mode auto` at its default). Add `--spec-type draft-mtp --spec-draft-n-max 1` if you want the MTP speedup that won on every measured prompt here (or `2` for code-heavy work, keeping in mind MTP diverges from non-MTP greedy decoding; MTP depth-1 answer quality showed no confirmed loss on `b12973`, see [MTP and answer quality](#mtp-and-answer-quality-full-ifeval), and has not been checked on `v1.2.0`). If you run several agents that share a long system prompt on one slot, read [Agents on one slot](#agents-on-one-slot-sharing-a-long-system-prompt).

*(Tip: if you benchmark on a Mac, pause Spotlight indexing with `sudo mdutil -a -i off`, close heavy desktop apps, and re-enable Spotlight afterward with `sudo mdutil -a -i on`.)*

<details>
<summary>Copy-paste commands to apply patches, build, and run llama-server</summary>

```bash
# 1. Clone llama.cpp at v1.2.0 (7b923e60a), apply all 21 patches, build llama-server,
#    and print --version (set APPLY_TARGETS="llama-server llama-cli llama-bench" for extra tools).
#    For the previous series use ./patches/llama.cpp-b12973/apply.sh instead (59b716523, 18 patches).
./patches/llama.cpp-v1.2.0/apply.sh ./llama.cpp ./build-qwen4-metal

# 2. Serve Qwen4-35B-A3B UD-IQ4_XS, recommended (single slot, default lazy mmap engram;
#    for UD-Q4_K_XL use the UD-Q4_K_XL folder and file names instead)
./build-qwen4-metal/bin/llama-server   -m ~/models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf   -c 65536 -np 1 --port 8080

# Optional: turn on built-in MTP drafting (depth 1 won on every prompt we measured;
# MTP-on answer quality: no confirmed loss on b12973, not yet checked on v1.2.0)
./build-qwen4-metal/bin/llama-server   -m ~/models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf   -c 65536 -np 1 --spec-type draft-mtp --spec-draft-n-max 1 --port 8080
```

</details>

---

## Versions and updates

This patch set uses its own Semantic Versioning starting at `v1.0.0`, with the pinned **upstream `llama.cpp` base** in the build metadata. The current release is **`v1.1.1+llama.cpp-v1.2.0`** (2026-12-21; docs only, adds the `UD-IQ4_XS` quality run of the tuned build on `v1.2.0`; patches unchanged). It follows **`v1.1.0+llama.cpp-v1.2.0`** (2026-12-20; tag `v1.2.0`, commit `7b923e60a`), a rebase onto a newer base (a minor bump) that added three kept patches (19–21) and recommended `UD-IQ4_XS`. The release for the old base is **`v1.0.1+llama.cpp-b12973`** (commit `59b716523`, 18 patches; see [CHANGELOG.md](CHANGELOG.md)). Because `llama.cpp` derives its `--version` build number from `git rev-list --count HEAD`, a patched full-history build reports `build 13389` on `v1.2.0` (13,368 + 21 patch commits; +3 to `13392` with the optional `tools/qwen4-dump/` series) and `build 12991` on `b12973` (12,973 + 18; `12994` with the tool); shallow or altered git histories produce different counts.

- **Minor bump (`v1.1.0+…`):** new kept patches or a rebase onto a newer `llama.cpp` build.
- **Patch bump (`v1.1.1+…`):** fixes, fresh cumulative benchmarks, and documentation updates.
- **Major bump (`v2.0.0+…`):** breaking changes (for example dropping an older `llama.cpp` base).

Each upstream `llama.cpp` base keeps its own directory under `patches/` (`patches/llama.cpp-b12973/`, `patches/llama.cpp-v1.2.0/`, later `patches/llama.cpp-<next>/`). Before cutting a release for a newer `llama.cpp` build, the checklist is: rebase the patch series, rebuild the stock reference, re-run the full 62-comparison gate, 20k/32k checkpoints, paired 10-pair cumulative benchmark, and GPQA/IFEval quality checkpoint. **For `v1.1.0` / `v1.1.1`:** the gate, the checkpoints and the benchmark were done on the 21-patch build. The quality checkpoint was done on the 21-patch build with `UD-IQ4_XS` (PASS, added in `v1.1.1`), and with `UD-Q4_K_XL` only on **stock** `v1.2.0` (PASS), not on the 21-patch build itself, whose output the gate shows to be byte-identical to stock at the checked shapes.

---

## Parked ideas for later

Items outside the exact-lane patch series:

- **Numerical lane (parked at HOLD, 2026-12-08):** all released patches keep identical floating-point addition order. To see if we could safely allow kernels that reorder floating-point sums (such as alternative normalisation reductions), we tested a two-stage calibration. On isolated single-layer replay, harmless reorders stayed tiny and separated cleanly from planted bugs by **1,901×**. Across the full 40-layer model, however, those tiny harmless shifts snowballed through recurrent state, hyper-connections, and expert routing into logit shifts up to `2.51` and 1–2 top-word flips—overlapping our weakest planted bug on mean-level checks. Following our pre-committed rule, we refused to widen tolerances, left the holdout untouched, and parked the numerical lane pending router-tie diagnostics (full calibration table in [docs/results.md](docs/results.md#parked-numerical-lane-calibration-2026-12-06-and-12-08)).
- **Shipping the Python automation & gate harness:** not included in `v1.0.0` or `v1.0.1` (only the `llama-qwen4-dump` C++ diagnostic binary is in `tools/qwen4-dump/`); packaging the non-sensitive gate runner, manifests, and benchmark scripts is left for a later release.
- **`UD-IQ4_XS`:** gated, quality-checked (18 patches) and timed on `b12973`, with three kernels of its own in `v1.1`; still open: a complete paired run (the one so far is partial, 9 of 10 pairs), and on `v1.2.0` the timing.
- **Our kernels under multi-slot concurrent serving (`-np ≥ 2`)**; **MTP-on quality on `v1.2.0`** and **MTP depth-2 tuning**.
- **Runaway thinking mitigation:** thinking-on runs occasionally hit the token cap on hard GPQA/LiveCodeBench items (seen in the looped experiment); reasoning budgets and repetition controls remain unstudied here.
- **Second-engine baseline (Strata `v0.2.26`):** planned for comparison, not yet run.

---

## Credits

This work builds directly on MIT-licensed [llama.cpp](https://github.com/ggml-org/llama.cpp) (`ggml-org` and contributors; Qwen4 support from PR `#33626`), serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) via Unsloth's [`UD-IQ4_XS` and `UD-Q4_K_XL`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) GGUF quants, borrows the automated loop pattern from Andrej Karpathy's [`autoresearch`](https://github.com/karpathy/autoresearch) and [`inkling-2-mini-metal-kernel-tuning`](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning), and evaluates [Looped Qwen4](https://github.com/jasontitus/loopedqwen-next) on Apple's [MLX](https://github.com/ml-explore/mlx) / `mlx-lm`. `v1.1` also uses upstream `llama.cpp` `v1.2.0`, the `llama.cpp` issue thread [#24055](https://github.com/ggml-org/llama.cpp/issues/24055) and its commenters for the slot-cache work, and a Bluesky question from @bennettrunlocal for the time-to-first-token numbers. Every source, dataset, prompt text origin, and AI model role is detailed in [CREDITS.md](CREDITS.md).

## License

This repository (`qwen4-35b-a3b-metal-kernel-tuning`) is released under the [MIT License](LICENSE) (Copyright © 2026 Chris Patil). The patches in `patches/llama.cpp-b12973/`, `patches/llama.cpp-v1.2.0/` and `tools/qwen4-dump/` modify MIT-licensed [llama.cpp](https://github.com/ggml-org/llama.cpp) and keep `llama.cpp`'s own MIT copyright notice (`LICENSE-LLAMA.CPP` in each folder, Copyright © 2023–2026 The ggml authors). The Qwen4-35B-A3B model weights and Unsloth GGUF quants are licensed under Apache-2.0 (Copyright 2026 Alibaba Cloud; [LICENSE](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/LICENSE)) and are not included in this repository. All patches were written by AI models under Chris Patil's direction, with each model credited via `Written-by:` trailers in the patch commits (see [CREDITS.md](CREDITS.md)).
