# Per-patch results, cumulative milestones, and full tables

This page is the complete numerical ledger for the **18 kept Metal kernel patches** of the first loop (out of **51 candidate runs** across **44 unique candidates**, all authored by GPT-6.2 Astra on the exact lane) on an **Apple M3 Max (64 GB)**, `llama.cpp` `59b716523` (`b12973`), `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`, single stream (`-np 1`), AC 140 W power. Since `v1.1` it also holds the results for the 21-patch series on `llama.cpp` `v1.2.0` and for the second loop on `UD-IQ4_XS` (3 more kept patches); those come first, under [v1.1 results](#v11-results-llamacpp-v120-ud-iq4_xs-and-mtp-quality). The sections from [Cumulative stock-versus-head milestones](#cumulative-stock-versus-head-milestones) on describe `b12973` unless a heading says otherwise.

**Important reading rule:** every candidate patch was timed against the build immediately before it (its `base` commit), **not** against unmodified stock. Per-patch percentages therefore **do not add up**. Cumulative speedups against stock `59b716523` come only from the separate 10-pair stock-versus-head runs below. Every noise flag (`SE > 0.40 %` or `base CV > 1.0 %`) is reported explicitly.

---

## v1.1 results: `llama.cpp` `v1.2.0`, `UD-IQ4_XS` and MTP quality

### Cumulative run on `v1.2.0` (2026-12-18)

Run `20261218T095938Z`. Tuned head `7f92a3036619` (21 patches + `qwen4-dump`) against stock `v1.2.0` + `qwen4-dump` (`e374b94bb033`). `UD-Q4_K_XL`, `-c 16384 -np 1`, M3 Max 64 GB, AC 140 W, `quiet: clear`, no monitor events, both arms built with AppleClang 21.0.0 (`clang-2100.5.3.3`), 1 warm-up pair + 10 counted pairs; one extra pair was discarded by the memory guard (swap-ins +4 in the tuned arm). Exact token ids were required to match between the arms and did. Cells show mean / median (CV). Noise flag: paired SE > 0.40 % or base CV > 1.0 % (applied by me to this run).

| Case | Stock `v1.2.0` mean / median (CV) | Tuned mean / median (CV) | Mean paired gain ± SE | Median per-pair gain | Noise flag |
|---|---:|---:|---:|---:|---|
| Short decode (128 → +256 tok) | 59.87 / 59.57 (1.09 %) | 69.25 / 69.24 (1.11 %) | **+15.68 ± 0.20 %** | +15.64 % | noisy: base CV 1.09 % |
| 10k decode (10k → +128 tok) | 57.79 / 57.53 (1.17 %) | 66.60 / 66.49 (0.72 %) | **+15.25 ± 0.34 %** | +15.08 % | noisy: base CV 1.17 % |
| 10k prefill | 1,015.57 / 1,015.60 (0.08 %) | 1,066.87 / 1,067.22 (0.11 %) | **+5.05 ± 0.03 %** | +5.05 % | clean |
| MTP depth-1 chat decode | 72.90 / 72.90 (0.50 %) | 78.57 / 78.55 (0.44 %) | **+7.79 ± 0.21 %** | +7.96 % | clean |

MTP accepted/drafted over the counted pairs: stock 4,890 / 6,590 = 0.742; tuned 4,890 / 6,590 = 0.742. Per-pair values: [`../results/cumulative/v1.2.0-20261218T095938Z-pairs.tsv`](../results/cumulative/v1.2.0-20261218T095938Z-pairs.tsv); summary: [`../results/cumulative/v1.2.0-20261218T095938Z.md`](../results/cumulative/v1.2.0-20261218T095938Z.md). In the harness output the stock arm is stored under the key `head` (its code calls the first arm the "head"), so the TSV's `stock_value` column is the stock arm.

### Time to first token (`v1.2.0` run, 2026-12-18)

Same run. Cells are the median time to first token (min–max over 10 counted pairs). The paired gain is the ratio of speeds (stock TTFT ÷ tuned TTFT − 1). Method: [measurement.md](measurement.md#time-to-first-token).

| Case | Stock `v1.2.0` | Tuned | Mean paired gain ± SE | Median per-pair gain | Noise flag |
|---|---:|---:|---:|---:|---|
| First request to a fresh server, 50 tokens | 160 ms (146 ms–164 ms) | 151 ms (141 ms–165 ms) | **+3.62 ± 3.28 %** | +5.64 % | noisy: SE 3.28 %, base CV 4.66 % |
| 50 tokens, prompt cache cold, server warm | 141 ms (136 ms–144 ms) | 134 ms (133 ms–135 ms) | **+4.83 ± 0.51 %** | +4.83 % | noisy: SE 0.51 %, base CV 1.43 % |
| 10,000 tokens, prompt cache cold | 9.83 s (9.81 s–9.85 s) | 9.36 s (9.35 s–9.44 s) | **+4.88 ± 0.08 %** | +4.95 % | clean |

### Stock `v1.2.0` against stock `59b716523` (indicative only)

Two comparison runs on 2026-12-18, both **stopped early by the memory guard** (after 5 and 6 counted pairs); the harness kept only the per-pair ratios it printed, no raw values and no MTP acceptance. Mean ± SE of those ratios (`v1.2.0` ÷ `59b716523` − 1); the "both" column pools the 11 pairs.

| Case | Run 1 (5 pairs) | Run 2 (6 pairs) | Both (11 pairs) |
|---|---:|---:|---:|
| `decode-short` | +0.10 ± 0.25 % | +0.86 ± 0.22 % | +0.51 ± 0.19 % |
| `decode-10k` | −0.60 ± 0.75 % | +1.14 ± 0.52 % | +0.35 ± 0.50 % |
| `prefill-10k` | +1.38 ± 0.19 % | +0.97 ± 0.03 % | +1.15 ± 0.10 % |
| `decode-mtp` | −1.15 ± 0.31 % | −1.19 ± 0.07 % | −1.17 ± 0.14 % |
| `ttft-first` | −4.45 ± 2.44 % | −3.92 ± 2.70 % | −4.16 ± 1.75 % |
| `ttft-short` | −1.44 ± 0.74 % | −1.97 ± 0.15 % | −1.73 ± 0.33 % |
| `ttft-long` | +1.04 ± 0.04 % | +1.05 ± 0.03 % | +1.05 ± 0.03 % |

Reading (indicative only, from the two stopped runs; no upstream speed-up or slow-down is established): the pooled ratios suggest about +1 % on 10k prefill and on `ttft-long`, about −1.2 % on MTP decode (mixes the new draft head's acceptance with speed; acceptance was not recorded), and about −1.7 % on `ttft-short`; both decode cases are within about 1 % of zero (10k decode changes sign between the runs). Why they stopped: the guard tripped on page-in bursts of a fixed size (47,134–47,146 pages, about 736 MiB) in 4 of the 6 invalid segments, the other two being 27,561 pages and a swap-in of 4 pages; no pageouts or swapouts. The bursts hit whichever build ran next (the `59b716523` arm in run 1, the `v1.2.0` arm in run 2), only from pair 6–7 on, and a comparison with both arms on `v1.2.0` had no invalid page-in pair. My guess, not verified, is that alternating two builds pushes the file cache over its limit.

### Stock `v1.2.0` against stock `59b716523`: gate fixtures (CPU comparison of the reference hashes)

Stock `v1.2.0`'s target-model logits are **byte-identical** to stock `59b716523`'s on all 19 non-MTP fixtures (decode ×4, 3k indexer, prefill ×2, `-ub` chunks ×10, long 20k/32k) and on the `mtp-hidden` and `mtp-replay` fixtures: every checked row has the same hash. Only the MTP draft head differs (PR `#33778`, a full-width norm in the draft head): on the `mtp-draft-head` fixtures 25 of 126 draft rows change their top-1 token (16 where stock's margin was ≥ 1.0) and the mean draft NLL changes by +0.19 (max absolute 3.50). The new fixture manifests differ from the `b12973` ones only by two fused-op log lines: "direct depthwise conv enabled" (a new upstream PLE convolution path) and "Flash Attention over K/V rows not supported, set to disabled" (so the sparse-attention row-list path stays off on Metal).

### Quality checkpoint on stock `v1.2.0` (2026-12-19)

Stock `v1.2.0` (`UD-Q4_K_XL`, `-c 65536 -np 1 --jinja`, thinking off, MTP off, same seeds and sampler as the `b12973` reference run): **QUALITY PASS** against the stock `b12973` reference: GPQA 37/50 vs 37/50 and IFEval 79/100 vs 79/100 (131/154 instructions), 0 discordant items either way. All 150 generations are byte-identical to the reference's (reasoning and final text compared per item). Not run: the same on the 21-patch build, MTP on, thinking on. Run folder `harness/quality/runs/20261219T113228Z-stock-v120` (not published). Memory peak: server RSS 40.5 GiB, no swap-outs.

### Gate on `v1.2.0`

| Check | Result |
|---|---|
| Stock `v1.2.0` against its own reference (determinism), 2 passes | 62/62 identical |
| 21-patch head `7f92a3036619` against stock `v1.2.0`, 2 passes | 62/62 identical |
| 20k and 32k long-context checkpoints, head against stock `v1.2.0` | identical |
| Rebase | 21 patches + 3 tool patches cherry-picked onto `v1.2.0` with no conflict |
| `apply.sh` on a clean clone | 21 patches applied, `llama-server` built, tree `ee692607f0ff` |

### `UD-IQ4_XS` (all runs)

Quality, gate and speed of the 18-patch head, the second loop, and the 21-patch head. See the README section [A smaller quant](../README.md#a-smaller-quant-ud-iq4_xs) for the story; the numbers:

| Run | Date | Head → base | Pairs | Short decode | 10k decode | 10k prefill | MTP depth 1 | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| 18 patches vs stock, `UD-IQ4_XS` | 2026-12-13 | `7521efd5e` vs `59b716523` | 10 | +9.91 ± 0.45 % | +9.46 ± 0.69 % | +4.92 ± 0.23 % | +5.10 ± 0.35 % | decode and prefill noisy (base CV 1.25 / 1.29 / 3.62 %); medians 63.27 → 69.87, 61.44 → 67.62, 964.5 → 1,013.3, 74.75 → 78.67; lid closed, Energy Mode Automatic; stock values drifted up during the run |
| 21 patches vs stock, `UD-IQ4_XS` | 2026-12-16 | `8152985bf35c` vs `59b716523` + tool | 8 | +14.14 ± 0.39 % | +13.90 ± 0.52 % | +5.43 ± 0.09 % | +7.82 ± 0.30 % | 10k decode noisy (SE 0.52 %, base CV 1.01 %); medians 62.50 → 71.68, 60.91 → 69.52, 1,007.1 → 1,062.7, 74.93 → 80.91; heat soak 480 s; `quiet: clear`; the harness note on this run mentions a possible warm-up drift in absolute speeds |
| 18 patches vs 18 + 3, `UD-Q4_K_XL` | 2026-12-17 | `7521efd5e9ae` vs `8152985bf35c` | 10 | +0.51 ± 0.41 % | −0.20 ± 0.58 % | −0.005 ± 0.047 % | +0.42 ± 0.31 % | decode noisy; one counted pair discarded by the memory guard (pageouts +7); medians 69.01 → 69.87, 67.21 → 66.92, 1,062.3 → 1,061.6, 79.27 → 79.61 |

Quality and gate for the 18-patch head on `UD-IQ4_XS` (2026-12-13): all 33 fixtures identical to stock in two passes (5,132 + 130 + 3,810 rows and records); GPQA 50 37/50 and IFEval 100 77/100 (128/154 instructions) for stock and tuned, McNemar *p* = 1.0, no unanswered or truncated items, all 150 stored generations byte-identical (for reference, `UD-Q4_K_XL` stock: 37/50 and 79/100, 131/154). The 8 model-dependent MTP manifests were frozen from the stock `UD-IQ4_XS` run itself, so for those the stock-vs-tuned hash comparison is the real test; the draft-head fixtures read their input rows from `UD-Q4_K_XL`.

How the 18 patches map onto `UD-IQ4_XS` (tensor types read from the GGUF headers; "fires" = its Metal pipeline appears in a probe run, presence not counts):

| Patch(es) | On `UD-IQ4_XS` |
|---|---|
| 1, 2, 3, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18 (15 patches) | fire as on `UD-Q4_K_XL` (patches 1, 3 and 13 have no pipeline of their own and were judged by code reading) |
| 4 (`astra-008`, `Q8_0` short-K) | mostly not: its main use, the hyper-connection `up` projections, is `Q6_K` here; one use per token remains (output head), count from tensor shapes |
| 7 (`astra-013`, `Q5_K` expert down) | only in the MTP draft block (`blk.40`); the 40 main layers' down projection is `Q4_K` |
| 9 (`astra-017`, hc gate + `HC_PRE`) | never |

On `v1.2.0` (2026-12-20): stock `v1.2.0` on `UD-IQ4_XS` against stock `b12973` (CPU comparison of the reference hashes): identical on all fixtures except the two MTP draft-head fixtures (28 of 126 draft rows change their top-1 token, 17 of them where stock's margin was ≥ 1.0; mean draft NLL +0.19, max absolute 3.43). The 21-patch head `7f92a3036` against stock `v1.2.0` on `UD-IQ4_XS`: 62/62 identical over 2 passes (324 s), long 20k and 32k checks 65/65 identical each. Quality run of the tuned build (head `7f92a3036`) on `UD-IQ4_XS` and `v1.2.0`, 2026-12-21 (thinking off, MTP off, `-c 65536 -np 1 --jinja`, same items, seeds and sampler as the `b12973` `UD-IQ4_XS` stock run): **QUALITY PASS**, GPQA 37/50 vs 37/50 and IFEval 77/100 vs 77/100, 0 discordant items either way, no truncated or unanswered items, and all 150 generations byte-identical (checked per item on reasoning and final text) to the stock `UD-IQ4_XS` reference run. Run folder `harness/quality/runs/20261221T051815Z-v120-head-7f92a3036-iq4xs` (not published). No timing of the tuned build on `UD-IQ4_XS` and `v1.2.0`.

All candidates of the second loop (6 runs) are in [`../results/scoreboard-iq4xs.tsv`](../results/scoreboard-iq4xs.tsv) and in the table in the README.

### Full IFEval (541 prompts) with MTP (2026-12-15)

See the README section [MTP and answer quality](../README.md#mtp-and-answer-quality-full-ifeval) for the table, the limits and the setup. Additional numbers: GPQA 50 (frozen items) with MTP depth 1: 2 lost, 0 gained against plain (35/50 vs 37/50); plain re-seeded 39/50 (3 lost, 5 gained). Instruction-level, prompt-clustered bootstrap: MTP depth 1 −0.6 points (95 % CI −1.8 … +0.6, one-sided *p*(worse) 0.180); plain re-seeded +1.0 (CI −1.1 … +3.1). Runs took 61–67 minutes of IFEval wall time each under normal machine use (not a speed measurement).

### One-slot prompt cache (`--slot-prompt-similarity 0`)

Result files: [`../results/s3a/`](../results/s3a/). Tables and limits are in the README section [Agents on one slot](../README.md#agents-on-one-slot-sharing-a-long-system-prompt). In the real-agent run (8 requests, private text, `59b716523`, `-c 65536 -np 1 --cache-ram 4096`), default against `--slot-prompt-similarity 0`:

| Request | Tokens processed, default / flag | Server prompt time, default / flag | Tokens reused with the flag |
|---|---:|---:|---:|
| root-1 (first) | 21,186 / 21,186 | 21.91 / 21.62 s | 0 |
| sub1-1 | 19,896 / 19,896 | 21.82 / 20.84 s | 0 |
| sub2-1 | 519 / 519 | 0.71 / 0.69 s | 19,380 (checkpoint, both settings) |
| sub3-1 | 518 / 518 | 0.70 / 0.69 s | 19,380 (checkpoint, both settings) |
| root-2 (follow-up) | 21,372 / 190 | 24.00 / 0.39 s | 21,182 |
| sub1-2 (follow-up) | 19,940 / 558 | 21.80 / 0.79 s | 19,382 |
| sub2-2 (follow-up) | 19,943 / 48 | 20.63 / 0.15 s | 19,895 |
| sub3-2 (follow-up) | 19,942 / 560 | 20.80 / 0.78 s | 19,382 |

Exactness against a fresh read (greedy token ids from log-probabilities): root-2, sub1-2 and sub3-2 identical; sub2-2 generated 2 tokens from a fresh read and 40 after the restore (first token equal). Two more runs with the flag, and a run with stock's own in-slot reuse (no host cache, default similarity), gave the same 40 tokens as the restore every time, so the difference also appears when state is reused without the host cache. A plausible explanation is the different batch shape (a 48-token batch after 19,895 reused tokens, against one 19,943-token prompt processed in chunks); I did not compare full state or logits and ran no experiment that isolates it, so it is not shown to be the cause. Saved states: 550.7–586.2 MiB; at most 2 cache entries (1,832 MiB, cap 4,096). Lowest free + inactive memory during the runs 27.1 GiB (default) and 23.6 GiB (flag); largest process RSS 27.9 / 31.9 GiB. Normal use, not a quiet benchmark, one run per setting.

---

## Cumulative stock-versus-head milestones

Each row below is an independent **10 counted pairs + 1 warm-up pair** alternating benchmark directly against stock `59b716523` (with the inert `llama-qwen4-dump` build base `8b017e5d69f2`), quiet Mac (`quiet: clear`, AC 140 W), `-c 16384 -np 1`, `UD-Q4_K_XL`.

| Milestone (UTC) | Head commit | `decode-short` (128 → +256) | `decode-10k` (10k → +128) | `prefill-10k` (10k prompt) | `decode-mtp` (depth 1, 3 chat prompts) | Noise flags |
|---|---|---:|---:|---:|---:|---|
| After 2 keeps (`2026-12-05 06:42`) | `b8ba9d722` | 59.74 → 60.12 (**+0.64 ± 0.27 %**) | 58.17 → 58.66 (**+0.85 ± 0.32 %**) | 1,005.8 → 1,011.2 (**+0.53 ± 0.13 %**) | 73.77 → 74.63 (**+1.16 ± 0.10 %**) | none |
| After 5 keeps (`2026-12-05 10:49`) | `1ad41f5f0` | 59.63 → 63.53 (**+6.53 ± 0.33 %**) | 58.19 → 61.94 (**+6.45 ± 0.63 %**) *(noisy)* | 1,006.0 → 1,014.9 (**+0.88 ± 0.04 %**) | 73.85 → 74.69 (**+1.14 ± 0.12 %**) | `decode-10k` (SE 0.63 %, base CV 1.14 %) |
| After 8 keeps (`2026-12-05 12:55`) | `ed51ea530` | 59.35 → 65.21 (**+9.88 ± 0.25 %**) | 57.84 → 63.24 (**+9.34 ± 0.26 %**) | 1,006.1 → 1,015.4 (**+0.92 ± 0.04 %**) | 73.83 → 78.38 (**+6.16 ± 0.11 %**) | none |
| After 11 keeps (`2026-12-06 09:30`) | `85583b6f3` | 59.37 → 66.23 (**+11.55 ± 0.34 %**) | 57.92 → 64.32 (**+11.07 ± 0.40 %**) *(noisy)* | 1,005.3 → 1,044.2 (**+3.87 ± 0.05 %**) | 73.83 → 78.44 (**+6.24 ± 0.10 %**) | `decode-10k` (SE 0.401 %) |
| After 14 keeps (`2026-12-08 05:26`) | `4d71c2039` | 59.94 → 68.32 (**+13.98 ± 0.45 %**) *(noisy)* | 58.23 → 66.58 (**+14.35 ± 0.42 %**) *(noisy)* | 1,005.9 → 1,052.0 (**+4.58 ± 0.03 %**) | 74.27 → 79.70 (**+7.32 ± 0.13 %**) | `decode-short` (SE 0.45 %), `decode-10k` (SE 0.42 %, base CV 1.04 %) |
| **After 17 keeps (`2026-12-08 09:51`, cleanest quiet run)** | **`c17626c71`** | **59.08 → 67.82 (+14.81 ± 0.29 %)** | **57.39 → 65.90 (+14.83 ± 0.39 %)** | **1,005.1 → 1,060.4 (+5.50 ± 0.03 %)** | **73.47 → 79.02 (+7.55 ± 0.18 %)** | **none** |
| **After 18 keeps — run 1 (`2026-12-10 02:34`, noisy run)** | **`7521efd5e`** | 59.36 → 68.81 (**+15.93 ± 0.62 %** mean; post-hoc med **+15.63 %**, 59.50 → 68.49) *(noisy)* | 57.54 → 66.74 (**+16.02 ± 0.83 %** mean; post-hoc med **+15.83 %**, 57.58 → 66.48) *(noisy)* | 963.0 → 1,029.6 (**+7.09 ± 1.66 %** mean; post-hoc med **+5.57 %**, 985.4 → 1,043.7) *(noisy)* | 72.95 → 78.82 (**+8.08 ± 0.68 %** mean; post-hoc med **+7.79 %**, 73.17 → 79.03) *(noisy)* | **ALL 4 cases noisy** (SE 0.62–1.66 %, base CV 1.84–5.20 %; 6 network receive events 7.2–10.1 MB/s in pair 1 discarded/rerun) |
| **After 18 keeps — run 2 (`2026-12-11 08:10`, prefill & MTP clean; decode noisy)** | **`7521efd5e`** | 59.11 → 69.40 (**+17.42 ± 0.64 %** mean; post-hoc med **+17.40 %**, 58.93 → 69.33) *(noisy)* | 58.08 → 67.19 (**+15.73 ± 1.42 %** mean; post-hoc med **+14.35 %**, 58.21 → 66.55) *(noisy)* | **1,006.8 → 1,061.2 (+5.40 ± 0.13 %)** *(clean; med 1,006.3 → 1,061.8, +5.41 %)* | **74.39 → 79.11 (+6.36 ± 0.21 %)** *(clean; med 74.30 → 79.10, +6.45 %)* | `decode-short` (SE 0.64 %, base CV 1.07 %), `decode-10k` (SE 1.42 %, base CV 1.74 %, tuned CV 2.74 %, one 72.05 tok/s tuned outlier) |

**Reading the two 18-keep cumulative runs together (`20261210T023407Z` and `20261211T081004Z`, `7521efd5e`):**
- **Run 1 (`2026-12-10`):** all four cases exceeded both noise limits (base CV 1.84–5.20 %, SE 0.62–1.66 %). During pair 1, the quiet monitor caught 6 download-like network receive events (7.2–10.1 MB/s) and discarded/reran affected pairs, yet several counted stock arms still came in unusually slow (stock `prefill-10k` dropped to 869.05 tok/s in pair 2 vs 1,057.46 tok/s tuned, a +21.68 % ratio; stock `decode-short` dropped to 57.24 tok/s in pair 2, a +20.65 % ratio).
- **Run 2 (`2026-12-11`, `quiet: clear`, 0 monitor events; two earlier attempts were aborted by other processes and not counted):** `prefill-10k` (**+5.40 ± 0.13 %**, base CV 0.16 %) and `decode-mtp` (**+6.36 ± 0.21 %**, base CV 0.86 %) both came in **clean**, with prefill consistent with the clean 17-keep run's +5.50 ± 0.03 % (patch 18 `astra-039` is decode-only). Both decode cases stayed flagged **noisy** (base CV 1.07 % / 1.74 %, SE 0.64 % / 1.42 %), including one tuned-head outlier of 72.05 tok/s on `decode-10k` in pair 3 (+26.53 % ratio; tuned CV 2.74 %). Post-hoc medians are shown beside pre-specified means as a descriptive robustness check (no uncertainty interval computed; not presented as corrected "true" gains).
- **MTP depth-1 cross-run shift (+6.4 % to +8.1 %, observed range across the two 18-patch runs, not a confidence interval):** run 2 (`+6.36 ± 0.21 %`, clean) and run 1 (`+8.08 ± 0.68 %`, noisy) disagree by more than their SEs: **stock MTP mean measured higher on 2026-12-11 (74.39 tok/s vs 73.47 on 12-08 and 72.95 on 12-10), while tuned means sat in 78.8–79.1 tok/s across those three milestones** (79.02 on 12-08 with 17 patches `c17626c71`, 78.82 on 12-10 and 79.11 on 12-11 with all 18 patches `7521efd5e`; cause of the shift not established). We report both runs rather than picking the larger one.
- **Tuned + MTP depth 1 vs stock without MTP (two separate runs, not one paired measurement):** tuned means with MTP depth 1 reached **78.8–79.1 tok/s** on the three chat prompts across those three cumulative runs (`-c 16384`: 79.02 with 17 patches `c17626c71` on 12-08; 78.82 and 79.11 with all 18 patches `7521efd5e` on 12-10 and 12-11), compared with **59.0 tok/s** for stock without MTP on the same three prompts in our separate Phase 1 baseline (2026-12-04, `-c 12288`)—about **+34 %** faster overall, most of which comes from turning on stock `llama.cpp`'s built-in MTP. (On top of `c17626c71`, patch 18 `astra-039-beta-alpha-gate-epilogue` measured **+0.92 ± 0.26 %** on `decode-10k`, +1.09 ± 0.43 % [noisy] on `decode-short`, +0.12 ± 0.04 % on `prefill-10k`, and +0.28 ± 0.30 % on `decode-mtp` in its 5-pair keep run.)

---

## All 18 kept patches (grouped by idea family)

Ordered by idea family (matching [README.md](../README.md)); `#NN` is the patch sequence number in [`patches/llama.cpp-b12973/`](../patches/llama.cpp-b12973/README.md). Bolded values mark the case(s) that qualified the patch under the keep rule (`> 3 × SE` and `> 0.3 %`, no regression `> 3 × SE` and `> 1.0 %`). All 18 kept patches were authored by GPT-6.2 Astra on the **exact lane**—meaning the checked logit rows and specified MTP artifacts matched stock `59b716523` across all **62 gate comparisons** (31 fixed fixtures × 2 launches at the same shapes)— and ran under `quiet: clear` on 140 W AC power (5 counted pairs + 1 warm-up pair).

| Patch (`#order`) | Idea family | What it does | `decode-short` | `decode-10k` | `prefill-10k` | `decode-mtp` | Base → Commit |
|---|---|---|---:|---:|---:|---:|---|
| `astra-001-half-open-barriers` (#01) | Command-buffer barriers & host scheduling | Treat touching memory intervals `[a, b)` and `[b, c)` as non-overlapping in the Metal encoder's concurrency check so adjacent allocations do not drain concurrent groups. | +0.17 ± 0.65 % *(noisy)* | +0.25 ± 0.34 % | **+0.57 ± 0.08 %** | -0.10 ± 0.27 % | `8b017e5d6` → `29ee947a0` |
| `astra-002-hc-scale-silu` (#02) | Hyper-connection mixers & fusions | Fuse hyper-connection `SCALE(1/hc)` and low-rank `SILU` (80 sites/token) into one dispatch, writing both original outputs. | +1.23 ± 0.56 % *(noisy)* | **+1.29 ± 0.22 %** | -0.03 ± 0.07 % | **+1.16 ± 0.33 %** | `29ee947a0` → `b8ba9d722` |
| `astra-008-q8-short-k` (#04) | Hyper-connection mixers & fusions | Put all four SIMD groups in a threadgroup onto independent row pairs in short-K (`K ≤ 256`) `Q8_0` dense matvecs (`hc_gate`, ~80 calls/token) instead of leaving three groups idle. | **+1.49 ± 0.40 %** *(noisy)* | **+1.20 ± 0.31 %** | -0.04 ± 0.04 % | -0.40 ± 0.24 % | `7f95ec28d` → `9f09836fb` |
| `astra-014-hc-q8-scale-silu` (#08) | Hyper-connection mixers & fusions | Fold `002`'s `SCALE` + `SILU` directly into the `Q8_0` hyper-connection mixer matvec's row store (~80 dispatches and ~80 barriers removed/token). | **+1.53 ± 0.20 %** | **+1.71 ± 0.42 %** *(noisy)* | -0.01 ± 0.04 % | -0.31 ± 0.10 % | `5634c4a94` → `ed51ea530` |
| `astra-017-hc-gate-pre` (#09) | Hyper-connection mixers & fusions | Fuse `008`'s short-K `Q8_0` `hc_gate` matvec with the gated 4-stream `DSV4_HC_PRE` reduction into one dispatch (~80 dispatches and ~80 barriers removed/token). | **+1.33 ± 0.26 %** | **+2.26 ± 0.59 %** *(noisy)* | -0.02 ± 0.07 % | +0.35 ± 0.29 % | `ed51ea530` → `2a1d37f33` |
| `astra-007-ssm-decode-rows` (#03) | Linear attention (Gated Delta Net) & SSM convolution | Pack 32 adjacent independent rows into one SIMD group for 1-token `SSM_CONV` (256 groups instead of 8,192 single-thread groups, 30 layers/token). | **+3.73 ± 0.23 %** | +1.95 ± 1.12 % *(noisy)* | -0.18 ± 0.08 % | -0.09 ± 0.22 % | `b8ba9d722` → `7f95ec28d` |
| `astra-012-ssm-small-batch` (#06) | Linear attention (Gated Delta Net) & SSM convolution | Pack `(row, token)` pairs into 32-thread SIMD groups for 2..8-token `SSM_CONV` batches (MTP verify steps) instead of 8,192–16,384 tiny 2- or 8-thread groups. | +0.28 ± 1.01 % *(noisy)* | +0.11 ± 0.92 % *(noisy)* | -0.13 ± 0.12 % | **+2.80 ± 0.30 %** | `1ad41f5f0` → `bc6a8c74d` |
| `astra-025-concat-state-conv` (#14) | Linear attention (Gated Delta Net) & SSM convolution | Fuse recurrent conv state `CONCAT(state, x)` + state `CPY` + `SSM_CONV` + `SILU` into one dispatch on decode (~29 barriers and ~58 dispatches removed/token). | **+2.26 ± 0.28 %** | +1.15 ± 0.61 % *(noisy)* | -0.05 ± 0.06 % | -0.38 ± 0.29 % | `cb2e8b66a` → `4d71c2039` |
| `astra-010-gdn-input-gates` (#05) | Linear attention (Gated Delta Net) & SSM convolution | Fuse GDN gate prep (`[ADD(alpha, dt)]` + `SOFTPLUS` + `MUL(a)` and `SIGMOID(beta)`) into one float4-indexed dispatch across 30 linear-attention layers. | +0.34 ± 0.17 % | +0.17 ± 0.38 % | **+0.34 ± 0.06 %** | +0.08 ± 0.25 % | `9f09836fb` → `1ad41f5f0` |
| `astra-039-beta-alpha-gate-epilogue` (#18) | Linear attention (Gated Delta Net) & SSM convolution | Fold `010`'s alpha/beta gate transforms into the row store of the 1-token `Q8_0` `beta_alpha` matvec (64 rows, `K = 2048`). | +1.09 ± 0.43 % *(noisy)* | **+0.92 ± 0.26 %** | +0.12 ± 0.04 % | +0.28 ± 0.30 % | `c17626c71` → `7521efd5e` |
| `astra-020-gdn-row-pair` (#11) | Linear attention (Gated Delta Net) & SSM convolution | Have each SIMD group own 2 consecutive state rows in multi-token `GATED_DELTA_NET` (`n_tokens > 1`), sharing per-token `q`, `k`, `beta`, `gate`, and `exp(gate)` loads. Single-token decode path untouched. | -2.25 ± 0.86 % *(noisy)* | -0.32 ± 0.61 % *(noisy)* | **+2.11 ± 0.15 %** | +1.48 ± 0.69 % *(noisy)* | `a03e42f80` → `85583b6f3` |
| `astra-031-norm-gate-hc` (#16) | Linear attention (Gated Delta Net) & SSM convolution | Fuse GDN layer output `RMS_NORM+MUL` + `SIGMOID(z)` + `MUL` + `SCALE(SIGMOID(inject))` into one dispatch (~116 dispatches and ~41 barriers removed/token in traces). | -0.39 ± 0.22 % | -0.41 ± 0.47 % *(noisy)* | **+0.41 ± 0.03 %** | +0.09 ± 0.16 % | `502201d01` → `0067c1752` |
| `astra-013-moe-q5k-paired-rows` (#07) | MoE experts, router & prefill ID-map construction | Assign 2 output rows per SIMD group in `K = 512` `Q5_K` `ffn_moe_down` `MUL_MAT_ID` (15 of 40 layers), putting the 16 previously idle lanes to work on the second row (applies to decode and MTP verify). | **+1.84 ± 0.45 %** *(noisy)* | **+1.41 ± 0.30 %** | -0.09 ± 0.05 % | **+2.54 ± 0.17 %** | `bc6a8c74d` → `5634c4a94` |
| `astra-023-moe-shared-add` (#12) | MoE experts, router & prefill ID-map construction | Fuse `MUL(shared expert, gate)` + the 8-node `MOE_REDUCE` group + `ADD(ffn_out)` into one encode-only dispatch (layers 1..39). | +0.92 ± 0.37 % | +1.26 ± 0.55 % *(noisy)* | -0.03 ± 0.11 % | **+1.63 ± 0.37 %** | `85583b6f3` → `1978e7493` |
| `astra-033-f32-router-row-partials` (#17) | MoE experts, router & prefill ID-map construction | Run all four partitions of the 256-row `K = 2048` F32 decode router matvec on one SIMD group per row and combine lane-zero partials in registers instead of shared memory across two barriers. | **+0.96 ± 0.30 %** | +0.51 ± 0.44 % *(noisy)* | +0.01 ± 0.07 % | +0.23 ± 0.12 % | `0067c1752` → `c17626c71` |
| `astra-019-expert-map-histogram` (#10) | MoE experts, router & prefill ID-map construction | Count routed experts from the input side into shared counters in pass 1 of prefill `MUL_MAT_ID` map construction (`T × K` increments instead of `E × T × K` scans). | -0.28 ± 0.19 % | -0.59 ± 0.18 % | **+0.73 ± 0.06 %** | +0.01 ± 0.19 % | `2a1d37f33` → `a03e42f80` |
| `astra-024-moe-reuse-id-map` (#13) | MoE experts, router & prefill ID-map construction | Reuse the MoE prefill ID-map built by `ffn_moe_gate` for the adjacent `ffn_moe_up` projection over the same `ids` tensor, skipping redundant map0 rebuild and barrier. | +0.13 ± 0.30 % | -0.01 ± 0.52 % *(noisy)* | **+0.66 ± 0.06 %** | +0.33 ± 0.27 % | `1978e7493` → `cb2e8b66a` |
| `astra-029-moe-map-rank` (#15) | MoE experts, router & prefill ID-map construction | Replace pass 2's `E × T` scan (131,072 token visits/stores at 512 tokens) in prefill `MUL_MAT_ID` map construction with a chunked bitmap + popcount stable rank (4,096 stores). | -0.12 ± 0.43 % *(noisy)* | -0.30 ± 0.36 % | **+0.52 ± 0.05 %** | +0.42 ± 0.17 % | `4d71c2039` → `502201d01` |

---

## All 33 non-kept runs (26 unique candidates)

Out of **51 total candidate runs** (44 unique candidates):
- **18 kept** (all exact: checked logit rows and specified MTP artifacts matched stock `59b716523` across all 62 gate comparisons).
- **26 `noisy-revert`** (passed the gate 62/62, did not meet the keep bar, and had at least one case flagged `SE > 0.40 %` or `base CV > 1.0 %`; includes 1 regression: `astra-037-hc-pre-pair`, −2.47 ± 0.34 % on `decode-10k`).
- **6 clean `reverted`** (passed the gate 62/62 with zero noise flags and did not meet the keep bar; includes 1 regression: `astra-042-shared-expert-down-tail`, −1.00 ± 0.30 % short / −1.69 ± 0.28 % 10k).
- **1 `gate-failed`** (`astra-026-moe-map-zero`: Metal shader load failed because of mixed scalar/vector thread-grid attributes in `map0`; fixed and retried as `astra-026-map-zero-scalar-grid`, which passed the gate 62/62 and measured flat).
- **0 math mismatches** on any candidate that compiled and loaded on Metal.

Four candidates were run more than once, including 10-pair quiet re-measures on three promising noisy reverts (`astra-005`, `astra-006`, `astra-018`):
- `astra-003-hc-threadgroups` (2 runs at 5 pairs: both negative/flat).
- `astra-005-gdn-row-groups` (2 runs at 5 pairs showed ~+1.0–1.1 % short decode with high noise; a **10-pair re-run** on `ed51ea530` settled to +0.18 ± 0.48 % short / 0.00 ± 0.32 % 10k).
- `astra-006-index-fusion-table` (2 runs at 5 pairs + a **10-pair re-run**: +0.24 ± 0.36 % short / +0.35 ± 0.36 % 10k).
- `astra-018-hc-post-norm` (1 run at 5 pairs + **2 runs at 10 pairs**: clean 10-pair run settled to −0.23 ± 0.20 % short / +0.47 ± 0.27 % 10k, reverted).

| Date (UTC) | Candidate | Pairs | Status / reason | `decode-short` | `decode-10k` | `prefill-10k` | `decode-mtp` | Noisy flags |
|---|---|---:|---|---:|---:|---:|---:|---|
| 2026-12-05 04:59:41 | `astra-003-hc-threadgroups` | 5 | `noisy-revert` (below keep floor) | -0.10 ± 0.18 % | -0.72 ± 0.23 % | -0.33 ± 0.47 % | +0.02 ± 0.14 % | `prefill-10k` |
| 2026-12-05 05:24:31 | `astra-004-router-picked-weights` | 5 | `reverted` (below keep floor) | -0.44 ± 0.36 % | -0.47 ± 0.35 % | +0.02 ± 0.03 % | +0.19 ± 0.29 % | none |
| 2026-12-05 05:49:30 | `astra-005-gdn-row-groups` | 5 | `noisy-revert` (below keep floor) | +1.01 ± 0.40 % | +0.41 ± 0.53 % | +0.09 ± 0.05 % | -0.10 ± 0.12 % | `decode-10k` |
| 2026-12-05 06:14:31 | `astra-006-index-fusion-table` | 5 | `noisy-revert` (below keep floor) | -0.09 ± 0.30 % | +0.63 ± 1.26 % | +0.01 ± 0.06 % | +0.77 ± 0.34 % | `decode-10k` |
| 2026-12-05 07:07:12 | `astra-003-hc-threadgroups` | 5 | `noisy-revert` (below keep floor) | -1.15 ± 0.52 % | +0.11 ± 0.68 % | +0.23 ± 0.37 % | -0.16 ± 0.17 % | `decode-short,decode-10k` |
| 2026-12-05 07:32:03 | `astra-005-gdn-row-groups` | 5 | `noisy-revert` (below keep floor) | +1.11 ± 0.93 % | +0.11 ± 0.37 % | +0.10 ± 0.05 % | -0.10 ± 0.15 % | `decode-short` |
| 2026-12-05 07:56:58 | `astra-006-index-fusion-table` | 5 | `noisy-revert` (below keep floor) | -0.26 ± 0.31 % | -0.01 ± 0.43 % | +0.06 ± 0.03 % | +0.41 ± 0.15 % | `decode-10k` |
| 2026-12-05 09:31:40 | `astra-009-output-gate-hc` | 5 | `noisy-revert` (below keep floor) | -0.15 ± 0.35 % | -0.49 ± 0.46 % | +0.21 ± 0.05 % | -0.09 ± 0.19 % | `decode-short,decode-10k` |
| 2026-12-05 10:21:23 | `astra-011-matvec-partial-barrier` | 5 | `noisy-revert` (below keep floor) | +0.38 ± 0.32 % | -0.58 ± 0.62 % | +0.01 ± 0.06 % | +0.23 ± 0.12 % | `decode-10k` |
| 2026-12-05 12:27:54 | `astra-015-gdn-state-vector-io` | 5 | `noisy-revert` (below keep floor) | -0.36 ± 0.26 % | -0.27 ± 0.44 % | +0.08 ± 0.03 % | +0.32 ± 0.23 % | `decode-10k` |
| 2026-12-06 01:23:26 | `astra-005-gdn-row-groups` | 10 | `noisy-revert` (below keep floor) | +0.18 ± 0.48 % | +0.00 ± 0.32 % | -0.01 ± 0.13 % | -0.17 ± 0.18 % | `decode-short,decode-10k` |
| 2026-12-06 01:56:21 | `astra-006-index-fusion-table` | 10 | `noisy-revert` (below keep floor) | +0.24 ± 0.36 % | +0.35 ± 0.36 % | -0.02 ± 0.09 % | +0.28 ± 0.20 % | `decode-10k` |
| 2026-12-06 02:21:14 | `astra-016-q8-dense-rows4` | 5 | `noisy-revert` (below keep floor) | +0.36 ± 0.31 % | +0.06 ± 0.53 % | +0.03 ± 0.03 % | -0.17 ± 0.31 % | `decode-10k` |
| 2026-12-06 03:11:05 | `astra-018-hc-post-norm` | 5 | `noisy-revert` (below keep floor) | +0.59 ± 0.33 % | -0.01 ± 0.44 % | -0.05 ± 0.03 % | +0.32 ± 0.12 % | `decode-10k` |
| 2026-12-06 06:08:16 | `astra-018-hc-post-norm` | 10 | `noisy-revert` (below keep floor) | +0.16 ± 1.18 % | +0.44 ± 0.85 % | +0.02 ± 0.07 % | +0.35 ± 0.41 % | `decode-short,decode-10k,decode-mtp` |
| 2026-12-06 08:30:55 | `astra-021-skip-unused-cb-plan` | 5 | `noisy-revert` (below keep floor) | +0.30 ± 0.31 % | +0.19 ± 0.51 % | -0.19 ± 0.19 % | +0.63 ± 0.31 % | `decode-10k` |
| 2026-12-06 09:03:48 | `astra-018-hc-post-norm` | 10 | `reverted` (below keep floor) | -0.23 ± 0.20 % | +0.47 ± 0.27 % | +0.04 ± 0.05 % | +0.19 ± 0.09 % | none |
| 2026-12-06 12:14:51 | `astra-022-add-hc-post` | 5 | `noisy-revert` (below keep floor) | -0.31 ± 0.80 % | +0.61 ± 0.51 % | +0.04 ± 0.07 % | +0.47 ± 0.22 % | `decode-short,decode-10k` |
| 2026-12-08 04:10:21 | `astra-026-moe-map-zero` | — | **`gate-failed`**: suite run candidate pass 1 exited 1 | — | — | — | — | — |
| 2026-12-08 04:34:51 | `astra-027-moe-tail-hc-post` | 5 | `noisy-revert` (below keep floor) | -0.06 ± 0.66 % | +0.81 ± 0.66 % | -0.31 ± 0.43 % | +0.34 ± 0.23 % | `decode-short,decode-10k,prefill-10k` |
| 2026-12-08 04:59:21 | `astra-028-gdn-gate-prologue` | 5 | `noisy-revert` (below keep floor) | +1.42 ± 0.96 % | +0.14 ± 0.33 % | -0.45 ± 0.33 % | -0.01 ± 0.24 % | `decode-short` |
| 2026-12-08 06:20:47 | `astra-026-map-zero-scalar-grid` | 5 | `noisy-revert` (below keep floor) | -0.00 ± 0.46 % | -0.17 ± 0.37 % | -0.04 ± 0.04 % | +0.03 ± 0.19 % | `decode-short` |
| 2026-12-08 07:09:39 | `astra-030-replay-conv-chain` | 5 | `reverted` (below keep floor) | -0.11 ± 0.22 % | -0.33 ± 0.30 % | +0.01 ± 0.03 % | -0.05 ± 0.18 % | none |
| 2026-12-08 08:13:16 | `astra-032-moe-dual-matvec` | 5 | `reverted` (below keep floor) | -0.23 ± 0.34 % | +0.54 ± 0.39 % | -0.14 ± 0.06 % | -0.19 ± 0.27 % | none |
| 2026-12-08 09:01:05 | `astra-034-q8-packed-loads` | 5 | `noisy-revert` (below keep floor) | -0.66 ± 0.34 % | +0.01 ± 0.42 % | -0.06 ± 0.05 % | +0.42 ± 0.15 % | `decode-10k` |
| 2026-12-08 09:25:02 | `astra-035-single-token-output-gate` | 5 | `reverted` (below keep floor) | +0.48 ± 0.28 % | -0.01 ± 0.08 % | +0.07 ± 0.06 % | +0.11 ± 0.30 % | none |
| 2026-12-08 10:37:26 | `astra-036-q8-out-partials` | 5 | `noisy-revert` (below keep floor) | +0.37 ± 0.32 % | -0.16 ± 0.42 % | -0.08 ± 0.04 % | -0.05 ± 0.19 % | `decode-10k` |
| 2026-12-08 11:01:45 | `astra-037-hc-pre-pair` | 5 | `noisy-revert` (regression in decode-10k) | -0.98 ± 0.61 % | -2.47 ± 0.34 % | -0.01 ± 0.07 % | +0.02 ± 0.07 % | `decode-short` |
| 2026-12-08 11:25:53 | `astra-038-narrow-float-row-partials` | 5 | `noisy-revert` (below keep floor) | +0.45 ± 0.30 % | -0.04 ± 0.65 % | -0.00 ± 0.07 % | +0.06 ± 0.28 % | `decode-10k` |
| 2026-12-08 12:14:21 | `astra-040-q6-down-moe-tail` | 5 | `noisy-revert` (below keep floor) | +0.33 ± 0.67 % | +0.31 ± 0.40 % | -0.02 ± 0.06 % | +0.09 ± 0.30 % | `decode-short,decode-10k` |
| 2026-12-08 12:50:30 | `astra-041-register-row-partials` | 5 | `noisy-revert` (below keep floor) | +0.67 ± 0.74 % | -0.20 ± 0.51 % | +0.07 ± 0.04 % | -0.01 ± 0.45 % | `decode-short,decode-10k,decode-mtp` |
| 2026-12-08 13:14:32 | `astra-042-shared-expert-down-tail` | 5 | `reverted` (regression in decode-10k) | -0.99 ± 0.30 % | -1.69 ± 0.28 % | +0.02 ± 0.02 % | +0.45 ± 0.38 % | none |
| 2026-12-08 13:38:33 | `astra-043-state-conv-qk-norm` | 5 | `noisy-revert` (below keep floor) | -0.32 ± 0.40 % | +0.46 ± 0.51 % | +0.06 ± 0.05 % | -0.18 ± 0.08 % | `decode-short,decode-10k` |

Full machine-readable columns (`base`, `base_cv_pct`, `t_build_s`, `t_gate_s`, `t_bench_s`, `power`, `binary_sha`) are in [results/scoreboard.tsv](../results/scoreboard.tsv).

---

## Quality and long-context checkpoints

All quality runs used `llama-server -c 65536 -np 1`, MTP off, `UD-Q4_K_XL`, pinned per-item seeds, explicit Qwen non-thinking sampling (or Unsloth thinking sampling for `effort = low`), on the frozen **GPQA Diamond 50** and **IFEval 100 (154 instructions)** slices. **Note:** quality runs are correctness checkpoints, not controlled quiet speed benchmarks (the tok/s column is indicative only, measured on different days under normal machine use).

| Checkpoint (UTC) | Build / keeps | Thinking effort | Verdict | GPQA 50 (exact text match vs stock) | IFEval 100 prompt / instr (exact text match vs stock) | Long 20k & 32k gate | Serving tok/s *(non-quiet)* |
|---|---|---|---|---|---|---|---|
| `2026-12-04 19:08` | Stock `59b716523` (run 1, rescored) | off | REF | 37/50 (ref) | 79/100 · 131/154 (ref) | ref (65 & 65 checked rows: last prefill + 64 decode) | 54.0 / 54.9 |
| `2026-12-04 19:32` | Stock `59b716523` (run 2) | off | PASS | 37/50 (0 disc) | 79/100 · 131/154 (0 disc) | — | 53.8 / 53.8 |
| `2026-12-05 12:57` | `ed51ea530` (8 keeps) | off | PASS | 37/50 (0 disc) | 79/100 · 131/154 (0 disc) | 65/65 & 65/65 IDENTICAL | 62.0 / 62.7 |
| `2026-12-06 06:15` | Stock `59b716523` (rescored) | low | REF | 44/50 (ref) | 80/100 · 134/154 (ref) | — | 59.0 / 58.6 |
| `2026-12-06 07:11` | `a03e42f80` (10 keeps, rescored) | low | PASS | 44/50 (**50/50 identical**) | 80/100 · 134/154 (**100/100 identical**) | — | 64.6 / 65.0 |
| `2026-12-06 09:31` | `85583b6f3` (11 keeps, rescored) | off | PASS | 37/50 (0 disc) | 79/100 · 131/154 (0 disc) | 65/65 & 65/65 IDENTICAL | 63.9 / 63.8 |
| `2026-12-06 15:41` | `cb2e8b66a` (13 keeps) | off | PASS | 37/50 (0 disc) | 79/100 · 131/154 (0 disc) | 65/65 & 65/65 IDENTICAL | 63.2 / 64.4 |
| `2026-12-08 05:33` | `4d71c2039` (14 keeps) | off | PASS | 37/50 (0 disc) | 79/100 · 131/154 (0 disc) | 65/65 & 65/65 IDENTICAL | 63.5 / 65.9 |
| `2026-12-08 09:52` | `c17626c71` (17 keeps) | off | PASS | 37/50 (0 disc) | 79/100 · 131/154 (0 disc) | 65/65 & 65/65 IDENTICAL | 65.9 / 65.7 |
| **`2026-12-08 14:00`** | **`7521efd5e` (all 18 keeps)** | **off** | **PASS** | **37/50 (50/50 identical)** | **79/100 · 131/154 (100/100 identical)** | **65/65 & 65/65 IDENTICAL** | **68.1 / 68.2** |

*(Re-checked on 2026-12-18 against the stored run files: the verdicts, scores and tok/s above match the run summaries; every tuned row and the repeat stock run have all 50 GPQA and all 100 IFEval generations identical to their reference (raw text, reasoning and final content), also the rows above that only say "0 disc"; and in the long-context column every row has 65/65 SHA-256 logit-row hashes equal to the stock reference's, for both the 20k and 32k fixtures.)*

*(Before seeding upstream IFEval's unseeded `random.choice` on item 1122, two unrescored runs showed a 1-item scorer flip—78 vs 79 on `85583b6f3` and 80 vs 79 on `a03e42f80`—despite identical generated text; see [docs/measurement.md](measurement.md#3-end-to-end-quality-checkpoint-gpqa-diamond-50-and-ifeval-100).)*

---

## Phase 1 baseline: Engram placement, MTP depths, and 4-bit quant formats (stock `59b716523`)

Measured 2026-12-04 on unmodified stock `llama.cpp` `59b716523`, quiet Mac (140 W AC, 8 min heat-soak, 1 warm-up round), `-c 12288 -np 1`, `temperature 0`.

### Engram placement & MTP on the text suite (10 rounds, `UD-Q4_K_XL`)

Configs: `S0` stock defaults (`--lazy-mode auto`, ~26.5 GB RSS); `S1` resident (`--lazy-mode off`, ~35.7 GB RSS); `S2` CPU engram (`--lazy-mode off -ot per_layer_token_embd=CPU`); `M1`/`M2`/`M3` = `--spec-type draft-mtp --spec-draft-n-max 1/2/3` on `S0`. All three non-MTP engram modes produced byte-identical outputs.

| Config | `decode-short` (CV) vs S0 | `decode-10k` (CV) vs S0 | `prefill-10k` (CV) vs S0 | MTP accept (short / 10k) |
|---|---|---|---|---|
| `S0` (default lazy mmap) | 58.9 tok/s (0.73 %) ref | 57.4 tok/s (0.76 %) ref | 968.5 tok/s (2.23 %) ref | — |
| `S1` (resident) | 59.0 (+0.22 ± 0.31 %) | 57.3 (−0.21 ± 0.21 %) | 968.5 (+0.01 ± 0.18 %) | — |
| `S2` (CPU buffer) | 59.0 (+0.26 ± 0.27 %) | 57.6 (+0.35 ± 0.40 %) *(at 0.40 % limit)* | 969.9 (+0.15 ± 0.14 %) | — |
| `M1` (MTP depth 1) | 76.2 (**+29.50 ± 0.25 %**) | 72.6 (**+26.46 ± 0.34 %**) | 880.2 (**−9.12 ± 0.13 %**) | 83 % / 81 % |
| `M2` (MTP depth 2) | 72.7 (**+23.45 ± 0.36 %**) | 71.9 (**+25.20 ± 0.39 %**) | 877.9 (**−9.36 ± 0.13 %**) | 57 % / 61 % |
| `M3` (MTP depth 3) | 71.8 (**+21.91 ± 0.28 %**) | 64.5 (**+12.32 ± 0.46 %**) *(noisy)* | 882.6 (**−8.86 ± 0.15 %**) | 49 % / 44 % |

*(Caveats: text-suite prompts are `llama.cpp` files, likely seen in training, inflating text-suite MTP acceptance; prefill drifted up ~8 % over rounds 0–4 across all configs alike [base CV 2.23 %, paired SE ≤ 0.18 %]; `biomesyncd`/`BiomeAgent` used ~50 % of a core at the end of the text suite. `llama-bench` on stock `UD-Q4_K_XL` measured `tg128` 60.0 ± 0.6 tok/s, `pp512` 1,162 ± 2 tok/s.)*

### MTP on fresh chat prompts (6 rounds, stock `59b716523`, 384 tokens each, thinking off)

| Prompt | `S0` (no MTP) | `M1` (depth 1) | `M2` (depth 2) | `M3` (depth 3) |
|---|---:|---:|---:|---:|
| `chat-story` | 59.0 tok/s | 64.7 (**+9.7 ± 0.3 %**, 56 % acc) | 59.6 (+1.1 ± 0.4 % *(noisy 0.41)*, 38 % acc) | 51.5 (**−12.6 ± 0.3 %**, 26 % acc) |
| `chat-explain` | 59.0 tok/s | 72.8 (**+23.2 ± 0.2 %**, 75 % acc) | 73.7 (**+24.9 ± 0.2 %**, 59 % acc) | 64.8 (**+9.8 ± 0.3 %**, 41 % acc) |
| `chat-code` | 59.1 tok/s | 81.1 (**+37.3 ± 0.3 %**, 95 % acc) | 85.7 (**+45.0 ± 0.2 %**, 77 % acc) | 82.3 (**+39.2 ± 0.3 %**, 61 % acc) |
| **3-prompt average** | **ref** | **+23.4 %** | **+23.7 %** | **+12.2 %** |

### MTP depth 2 vs depth 1 on the tuned head (`4d71c2039`, 14 keeps, 2026-12-07)

Because `astra-012`, `astra-013`, and `astra-023` sped up 2–8 row verify steps, we re-tested MTP depth 2 directly against depth 1 on the 14-keep tuned head (`4d71c2039`, 10 counted pairs + 1 warm-up pair, quiet Mac, AC 140 W, `-c 16384 -np 1`, aggregate of the 3 chat prompts × 384 tokens):

| Depth | Mean aggregate tok/s | CV % | Acceptance (accepted / drafted) | Paired ratio (depth 2 / depth 1) |
|---:|---:|---:|---:|---|
| 1 | 79.06 | 0.50 | 75.8 % (495 / 653) | ref |
| 2 | **79.83** | 0.33 | 57.2 % | **1.0097 ± 0.0021 (+0.97 ± 0.21 %)** |

*(Same depth gave identical token IDs in 10/10 pairs; between depth 1 and depth 2, `chat-code` matched in 10/10 pairs while `chat-story` and `chat-explain` differed in 0/10 pairs because the verify batch size differs—see batch-shape sensitivity below.)*

### Four Unsloth 4-bit quant formats (stock `59b716523`, 2026-12-04, 10 rounds, quiet)

Same `S0` flags, shared byte-identical engram shard 2; `UD-Q4_K_XL` vs `UD-IQ4_NL` & `UD-IQ4_XS` in one 10-round block, `UD-Q4_K_XL` vs `UD-Q4_K_M` in a second 10-round block:

| Metric | `UD-Q4_K_XL` (ref) | `UD-IQ4_NL` | `UD-IQ4_XS` | `UD-Q4_K_M` *(2nd block, ref 59.0 / 57.6 / 1,001)* |
|---|---:|---:|---:|---:|
| Shard 1 size | 24.72 GB | 21.58 GB | 20.52 GB | 23.66 GB |
| `decode-short` | 59.1 tok/s | 59.8 (**+1.09 ± 0.23 %**) | **63.0 (+6.56 ± 0.31 %)** | 57.5 (**−2.62 ± 0.17 %**) |
| `decode-10k` | 57.5 tok/s | 58.3 (**+1.29 ± 0.38 %**) | **61.4 (+6.82 ± 0.21 %)** | 56.4 (**−2.13 ± 0.41 %**) *(noisy)* |
| `prefill-10k` | 1,004 tok/s | 1,021 (**+1.64 ± 0.03 %**) | 1,005 (+0.05 ± 0.06 %) | 1,006 (+0.53 ± 0.25 %) |
| Unsloth mean KLD vs BF16 (11 sets) | 0.0375 | 0.0474 | 0.0532 | — |
| Unsloth 4-bench accuracy | 95.0 % | — | 95.2 % | — |

*(We kept `UD-Q4_K_XL` as the reference throughout; `UD-IQ4_XS` has not yet been benchmarked or gated on the tuned kernels.)*

---

## Workload map: stock vs 8-keep head (`ed51ea530`)

Measured using an env-gated command-buffer timing patch (`GGML_METAL_PROFILE`, no profiler attached, non-quiet runs—directional shares, not speed claims) and `GGML_METAL_GRAPH_DEBUG=1` for dispatch/barrier counts:

| Per single-token decode (128-tok context) | Stock `59b716523` (2026-12-04) | Tuned 8 keeps `ed51ea530` (2026-12-06) |
|---|---:|---:|
| Wall time per token | 16.5 ms | 14.9 ms |
| GPU busy | 15.7 ms | 14.0 ms |
| GPU idle between tokens | 0.59 ms | 0.66 ms |
| Dispatches (encoded nodes or fused groups) | 2,179 | 1,930 |
| Memory barriers | 1,391 | 1,172 |

*(On stock, `MUL_MAT` took 34 % [5.16 ms isolated, 516 dispatches], `MUL_MAT_ID` 19 % [2.93 ms, 120 dispatches], `SSM_CONV` 5 % [0.70 ms, cut to 0.19 ms by keep #3], and ~1,400 small elementwise/norm/hyper-connection dispatches took ~5 ms combined. The largest matmuls—`result_output` `q6_K` at ~400 GB/s, `linear_attn_qkvz` `q8_0` at 2.01 ms, and `linear_attn_out` `q8_0` at 0.89 ms—already streamed near memory-bus speed. A profile refresh on the final 18-keep head has not yet been taken.)*

---

## Stock `llama.cpp` batch-shape sensitivity (2026-12-04 and 12-05)

Measured on unmodified stock `llama.cpp` `59b716523` (`UD-Q4_K_XL`, `llama-perplexity --kl-divergence`, `-c 512 -b 512`, `llama.cpp` docs text):

| Candidate | Reference | Chunks × ctx | Mean KLD | Max KLD | Same top-1 |
|---|---|---|---:|---:|---:|
| Metal, `-ub 2` | Metal, `-ub 1` | 4 × 512 | 0.006184 | 0.238048 | 98.333 % |
| Metal, `-ub 8` | Metal, `-ub 1` | 4 × 512 | 0.006306 | 0.233158 | 98.431 % |
| Metal, `-ub 16` | Metal, `-ub 1` | 4 × 512 | 0.005876 | 0.287774 | 98.235 % |
| Metal, `-ub 32` | Metal, `-ub 1` | 4 × 512 | **0.028278** | 2.339509 | **94.902 %** |
| Metal, `-ub 64` / `-ub 512` | Metal, `-ub 1` | 4 × 512 | **0.029351** | 1.629668 | **95.392 %** |
| CPU, `-ub 2` / `-ub 16` | CPU, `-ub 1` | 1 × 512 | 0.050439 | 2.565189 | 96.471 % |
| CPU, `-ub 512` | CPU, `-ub 1` | 1 × 512 | 0.071297 | 5.402001 | 95.686 % |
| Metal, `-ub 1` | CPU, `-ub 1` | 1 × 512 | 0.054560 | 4.971098 | 96.863 % |

**Localization probe (`-ub 512` vs `-ub 1` on Metal, 2026-12-05):** forcing `MUL_MAT` and `MUL_MAT_ID` thresholds with a temporary diagnostic build proved the jump comes from half-precision (`half`) activation staging in stock Metal's `mul_mm` and `mul_mm_id` kernels (`f32` activations in `mul_mv` / `mul_mv_id`):

| `-ub 512` Metal run | Mean KLD vs `-ub 1` | Same top-1 | PPL |
|---|---:|---:|---:|
| Stock (dense and MoE mat-mat) | 0.0294 | 95.4 % | 3.207 |
| MoE mat-vec only (dense still mat-mat) | 0.025442 | 96.667 % | 3.244 |
| Dense mat-vec only (MoE still mat-mat) | 0.024855 | 96.275 % | 3.243 |
| **Both mat-vec (`f32` activations)** | **0.000476** | **99.608 %** | **3.258** |
| Reference: `-ub 1` | 0 | 100 % | 3.256 |

*(No BF16 reference has been downloaded or run to settle which path is closer to full-precision Qwen4; this diagnostic probe is not part of our patch series.)*

---

## Parked: numerical lane calibration (2026-12-06 and 12-08)

All released patches live on the **exact lane** (the checked logit rows and specified MTP artifacts matched the stock build of the same `llama.cpp` version for our fixed fixtures at the same shapes). To see if we could safely open a **numerical lane** for reduction-reordering kernels (such as alternative `RMS_NORM+MUL` reductions), we built a two-stage calibration:

1. **Local isolated replay (`cal-02`, 2026-12-06, `RMS_NORM+MUL` shadow):** **PASSED** on 1,920 natural fixtures (even layers) + 24 synthetic edge canaries + 2,060 odd-layer holdout fixtures. Natural benign reduction reorders (`cal-xor`, `cal-seq`, `cal-shuf`) stayed at `worst_row_rel_l2 ≤ 1.798e-7` (`max_abs ≤ 7.378e-6`), separating from planted faults (`fault-no-eps`, `fault-gamma-stream`, `drop-tail`, weakest `F = 3.418e-4`) by **1,901×** (`F / B_all`).
2. **Whole-model end-to-end calibration (`numerical-e2e-01`, 2026-12-08, 6 fit prompts, 54 launches):** **HOLD (exit 2); holdout suite untouched.** Zero controls (`stock2`, `ident`) were 0 everywhere, and every variant was deterministic, **but benign reduction reorders amplified through 40 layers + MoE routing/hyper-connections past the weakest planted fault (`fault-half-acc`)**:

| Variant (worst across 6 fit prompts) | Max `mean_kl` | Max `position_kl` | Max `|Δlogit|` | Top-1 flips |
|---|---:|---:|---:|---:|
| `stock2` / `ident` (zero controls) | 0 | 0 | 0 | 0 |
| `cal-xor` (benign reorder) | `3.38e-4` | `3.67e-2` | 2.51 | 2 |
| `cal-seq` (benign reorder) | `2.72e-5` | `1.02e-2` | 1.96 | 1 |
| `cal-shuf` (benign reorder) | `3.21e-4` | `3.68e-2` | 2.34 | 2 |
| `fault-half-acc` (planted fault; weakest prompt `mean_kl = 4.45e-4`, `position_kl = 7.19e-4`) | `1.10e-2` | `4.13e-1` | 6.37 | 81 |
| `fault-no-eps` (planted fault) | `1.51e-1` | 1.62 | 10.4 | 231 |
| `fault-gamma-stream` (planted fault) | 10.8 | 24.4 | 38.3 | 2,385 |

Because `F / B` failed on every required check (`mean_kl` 1.32× vs required 400×; `p995_kl` 0.89×; `position_kl` 0.0195×; `logit_diff` 0.47×), our frozen rule refused to widen thresholds and **parked the numerical lane** pending tie-cascade diagnostics.

---

## Other experiment: Looped Qwen4 on this Mac (2026-12-06 to 12-08)

Separately from `llama.cpp`, we evaluated the authors' recurrent-depth "Looped Qwen4-35B-A3B" adapters (`sliderforthewin/Looped-Qwen4-35B-A3B`, layers 12..27 run `T` times) on this M3 Max using 4-bit MLX weights (`mlx-community/Qwen4-35B-A3B-4bit-text` @ `a273992`, `mlx 0.32.5`, `mlx-lm` PR `#2140` @ `7b35ab57`, custom wrapper verified `diff = 0` against the authors' `MlxLoopedQwen4Adapter` in single-pass forward). About 34 GPU hours total. **Result: no measurable quality gain on this 4-bit MLX setup, at 2.6–2.9× the wall time per token**, so we did not pursue tuning it:

| Suite (thinking, effort) | Stock (`T = 1`) | Looped (`T = 3`) | Paired (`T = 3` only / stock only) | Exact two-sided *p* |
|---|---:|---:|---:|---:|
| LiveCodeBench v6, 60 problems (`xhigh`, 28,672 tok, T0.6) | 27/60 | **30/60** | 5 / 2 | 0.45 |
| GPQA Diamond 50 (`high`, thinking sampling) | 39/50 (2 unanswered) | 39/50 (5 unanswered) | 3 / 3 | 1.0 |
| IFEval 100, prompt level (`high`) | 73/100 | 72/100 | 9 / 10 | 1.0 |
| GPQA 50, non-thinking (`off`) | 34/50 | 38/50 (`T = 2`: 35/50) | 7 / 3 (`T = 2`: 5 / 4) | 0.34 (`T = 2`: 1.0) |
| IFEval 100, prompt level, non-thinking (`off`) | 76/100 | 70/100 (`T = 2`: 68/100) | 3 / 9 (`T = 2`: 2 / 10) | 0.146 (`T = 2`: 0.039) |

**Cost & caveats:** single-request decode dropped from 55.0 → 40.7 → 32.0 tok/s (512 ctx) and 50.0 → 36.0 → 28.7 tok/s (16k ctx) for `T = 1 / 2 / 3` (19–20 tok/s vs 55–64 tok/s in long generations; prefill 889 → 845 → 665 tok/s; peak RAM 31 GB). Generations were not shorter (LCB mean 16.8k vs 16.4k tokens) and thinking-on GPQA hit the token cap more often at `T = 3` (5 vs 2 unanswered). Caveats: this tested 4-bit MLX weights (not the authors' FP8 + vLLM H100 stack, where they reported 29/60 → 40/60 on LCB 60), used a sandboxed per-test LCB grader, ran one seed per item, and at `n = 60` the 95 % interval for LCB 60 is roughly −4 to +14 points—so this does not rule out a modest gain or an FP8 gain.
