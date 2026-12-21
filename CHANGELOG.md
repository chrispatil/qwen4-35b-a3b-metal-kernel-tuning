# Changelog

Versions follow the scheme in the [README](README.md#versions-and-updates): this patch set's own Semantic Version, with the pinned upstream `llama.cpp` base in the build metadata (`+llama.cpp-b12973`, `+llama.cpp-v1.2.0`; the patched server's `--version` build number counts git commits, so it is not an upstream release number: `b12991` on `b12973`, `build 13389` on `v1.2.0`, on a full-history clone).

## v1.1.1+llama.cpp-v1.2.0 (2026-12-21)

**Documentation update only.** The 21 patches in `patches/llama.cpp-v1.2.0/` (tree `ee692607f0ff101b4cb03c6cfc707224e1859258`) and the other series are unchanged from `v1.1.0`.

Changed:

- **`UD-IQ4_XS` quality run of the tuned build on `v1.2.0` (2026-12-21, head `7f92a3036`):** QUALITY PASS, GPQA 37/50 and IFEval 77/100, all 150 generations byte-identical to the stock `UD-IQ4_XS` reference run. This replaces the "has not been run" statements in the README, `docs/results.md` and `patches/llama.cpp-v1.2.0/README.md`.
- Still not done, and still stated as such: the same run with `UD-Q4_K_XL` (only stock `v1.2.0` was run with that quant), `UD-IQ4_XS` timing on `v1.2.0`, thinking-on and MTP-on quality on `v1.2.0`.

## v1.1.0+llama.cpp-v1.2.0 (2026-12-20)

**Rebase onto `llama.cpp` `v1.2.0` (commit `7b923e60a`), three new patches for `UD-IQ4_XS`, and new measurements.** The 18 patches in `patches/llama.cpp-b12973/` are unchanged and stay available for `59b716523`.

Added:

- **[`patches/llama.cpp-v1.2.0/`](patches/llama.cpp-v1.2.0/README.md): 21 Metal kernel patches (`0001`–`0021`)**, `apply.sh`, `LICENSE-LLAMA.CPP` (reproducible tree `ee692607f0ff101b4cb03c6cfc707224e1859258` on top of `7b923e60a`). Patches 1–18 are the old series rebased with no conflict (the `ggml/src/ggml-metal/` files are byte-identical to the tree we tested). Patches 19–21 are new, written for `UD-IQ4_XS`'s own tensor formats: `astra-iq4xs-001` (`Q4_K` expert down-projection, four rows per SIMD group), `astra-iq4xs-003` (dense `Q6_K` hyper-connection projection, idle lanes take two more rows), `astra-iq4xs-004` (`IQ4_XS` expert gate/up, four rows per group). On `UD-Q4_K_XL` one 10-pair run did not establish a gain or a regression from them (+0.51 ± 0.41 % short decode, −0.20 ± 0.58 % 10k decode, +0.42 ± 0.31 % MTP).
- **Results on `v1.2.0`, `UD-Q4_K_XL`, one 10-pair run (2026-12-18):** short decode **+15.68 ± 0.20 %** *(noisy: base CV 1.09 %)*, 10k decode **+15.25 ± 0.34 %** *(noisy: base CV 1.17 %)*, 10k prefill **+5.05 ± 0.03 %**, MTP depth-1 **+7.79 ± 0.21 %**. Gate: stock `v1.2.0` is deterministic (62/62), the 21-patch head matched it on 62/62 comparisons plus the 20k/32k checkpoints.
- **Time to first token, cold prompt cache** (promised to a reader on Bluesky): 50-token prompt **+4.83 ± 0.51 %** *(noisy)*, 141 → 134 ms; 10,000-token prompt **+4.88 ± 0.08 %**, 9.83 → 9.36 s; first request to a freshly started server +3.6 ± 3.3 % *(noisy, SE 3.3 %, ranges overlap, so no gain is claimed; the model files were in the OS file cache, so this is not a cold boot)*.
- **`UD-IQ4_XS`:** gate, quality checkpoint and speed of the 18-patch head on `b12973`; a second, small loop with 6 candidates (3 kept, 3 reverted); the 21-patch head against stock on `UD-IQ4_XS` (`b12973`, 8 pairs): short decode **+14.14 ± 0.39 %**, 10k decode **+13.90 ± 0.52 %** *(noisy)*, prefill **+5.43 ± 0.09 %**, MTP **+7.82 ± 0.30 %**. [`results/scoreboard-iq4xs.tsv`](results/scoreboard-iq4xs.tsv).
- **MTP answer quality on all 541 IFEval prompts** (18-patch head, `b12973`): MTP depth 1 428/541 against plain 432/541; no evidence of a loss; a loss of up to about 2.5 points is not excluded.
- **[`tools/s3a-repro/`](tools/s3a-repro/README.md) and a README section for agent users:** with one slot and agents that share a long system prompt, `--slot-prompt-similarity 0` brought a follow-up's prompt time from about 21 s to 0.15–0.8 s in our tests (stock `59b716523` and master `08c00f2be`; not tested on `v1.2.0`). A pointer to our upstream comment on the related checkpoint problem.
- [`docs/results.md`](docs/results.md), [`docs/measurement.md`](docs/measurement.md), [`results/cumulative/`](results/cumulative/) and [`results/s3a/`](results/s3a/) extended; [`CREDITS.md`](CREDITS.md) updated.

- **Quality checkpoint on stock `v1.2.0` (2026-12-19), `UD-Q4_K_XL`:** PASS, GPQA 37/50 and IFEval 79/100, 150/150 generations byte-identical to stock `b12973`.
- **A partial (9 of 10 pairs, indicative, `b12973`) tuned `UD-IQ4_XS` versus tuned `UD-Q4_K_XL` run:** decode +4.92 ± 0.46 % short, +4.48 ± 0.57 % 10k, MTP +2.99 ± 0.07 %, prefill +0.15 ± 0.02 %.

Changed:

- **`UD-IQ4_XS` is the recommended quant from `v1.1`** (decision of 2026-12-20); `UD-Q4_K_XL` was the reference through `v1.0.x`, and the older numbers stay on it. The serving examples now use `UD-IQ4_XS`.
- README: intro, headline results, compatibility table, correctness section and blind spots now cover two bases and two quants.

**`UD-IQ4_XS` on `v1.2.0` (2026-12-20):** stock `v1.2.0`'s outputs on `UD-IQ4_XS` equal stock `b12973`'s on all 33 gate fixtures except the MTP draft head (the intended `v1.2.0` change); the 21-patch build (`7f92a3036`) is byte-identical to stock `v1.2.0` on `UD-IQ4_XS` on 62/62 gate comparisons over 2 passes and on the 20k/32k checks. A GPQA/IFEval run of the tuned build on `v1.2.0` had not been run at the time of `v1.1.0` (done in `v1.1.1`, above); on `b12973` the tuned `UD-IQ4_XS` head passed (GPQA 37/50, IFEval 77/100, all 150 generations identical to stock).

Not checked on `v1.2.0`: the quality of the 21-patch build itself (either quant), `UD-IQ4_XS` timing, thinking on, MTP on, the slot-cache setting, MTP answer quality (`v1.2.0` changed the MTP draft head, PR `#33778`).

## v1.0.1+llama.cpp-b12973 (2026-12-11)

**Documentation update only: adds a second 10-pair stock-versus-head cumulative run (`2026-12-11`) on the same 18-patch head `7521efd5e`.** All 18 kernel patches in `patches/llama.cpp-b12973/` (tree `aeafc55cbeeab806fb2be4e77291d418439c08d0`) and the 3 optional diagnostic tool patches in `tools/qwen4-dump/` are unchanged from `v1.0.0+llama.cpp-b12973`.

Changed:

- **Added second 10-pair cumulative run on all 18 patches (`20261211T081004Z`, `quiet: clear`, 0 monitor events; two earlier attempts were aborted by other processes and not counted)** side by side with the noisy `2026-12-10` run and the clean 17-patch `2026-12-08` milestone in `README.md`, `docs/results.md` (now 8 cumulative milestones total), and `patches/llama.cpp-b12973/README.md`:
  - `decode-short`: **+17.42 ± 0.64 %** mean *(noisy, base CV 1.07 %; post-hoc median +17.40 %, 58.93 → 69.33 tok/s)* vs `2026-12-10` +15.93 ± 0.62 % *(noisy)*.
  - `decode-10k`: **+15.73 ± 1.42 %** mean *(noisy, base CV 1.74 %, one 72.05 tok/s tuned outlier; post-hoc median +14.35 %, 58.21 → 66.55 tok/s)* vs `2026-12-10` +16.02 ± 0.83 % *(noisy)*.
  - `prefill-10k`: **+5.40 ± 0.13 %** *(clean, base CV 0.16 %, median 1,006.3 → 1,061.8 tok/s)* — consistent with `c17626c71`'s clean +5.50 ± 0.03 % (patch 18 is decode-only).
  - `decode-mtp` (depth 1, 3 chat prompts): **+6.36 ± 0.21 %** *(clean, base CV 0.86 %, mean 74.39 → 79.11 tok/s, median 74.30 → 79.10)* vs `2026-12-10` +8.08 ± 0.68 % *(noisy, mean 72.95 → 78.82)*. Updated headline to report the observed **+6.4 % to +8.1 %** range across both 18-patch runs (not a confidence interval; stock MTP mean measured 74.39 tok/s on 12-11 vs 73.47 on 12-08 and 72.95 on 12-10, while tuned means were 78.8–79.1 tok/s across 17 patches `c17626c71` on 12-08 [79.02] and 18 patches `7521efd5e` on 12-10/12-11 [78.82 / 79.11]).
- **Added explicit separate-runs context for combined tuned + MTP depth 1:** noted that tuned means with MTP depth 1 reached 78.8–79.1 tok/s across those three cumulative runs (`-c 16384`: 79.02 with 17 patches on 12-08; 78.82 and 79.11 with 18 patches on 12-10 and 12-11) against 59.0 tok/s for stock without MTP on the same prompts in our separate 2026-12-04 baseline (`-c 12288`)—about +34 %, most of which is turning on stock MTP—clearly labelled as two separate runs, not one paired measurement.

## v1.0.0+llama.cpp-b12973 (2026-12-10)

**Initial release: 18 exact-lane Metal kernel patches for Qwen4-35B-A3B on `llama.cpp` commit `59b716523` (build `b12973`).** Across our finite gate fixtures on an M3 Max (64 GB), `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`, single stream (`-np 1`), the checked logit rows and specified MTP artifacts matched stock `llama.cpp` at the same shapes.

Added:

- **[patches/llama.cpp-b12973/](patches/llama.cpp-b12973/README.md): 18 Metal kernel patches (`0001`–`0018`)** plus `apply.sh` and `LICENSE-LLAMA.CPP` (reproducible tree `aeafc55cbeeab806fb2be4e77291d418439c08d0` on top of `59b716523`), touching 14 files under `ggml/src/ggml-metal/` only:
  - **Command-buffer barriers (1 patch):** `0001` (`astra-001`) treats touching memory ranges as non-overlapping in concurrency interval checks.
  - **Hyper-connection mixers & fusions (4 patches):** `0002` (`astra-002`) fuses `SCALE` + low-rank `SILU`; `0004` (`astra-008`) fills idle SIMD groups on short-K `Q8_0` `hc_gate` matvecs; `0008` (`astra-014`) folds `SCALE` + `SILU` into the `Q8_0` mixer matvec store; `0009` (`astra-017`) fuses `hc_gate` with gated `DSV4_HC_PRE`.
  - **Linear attention (Gated Delta Net) & SSM convolution (7 patches):** `0003` (`astra-007`) packs 32 rows per SIMD group in single-token `SSM_CONV`; `0005` (`astra-010`) fuses GDN input-gate preparation; `0006` (`astra-012`) packs `(row, token)` pairs in 2..8-token `SSM_CONV` for MTP verify steps; `0011` (`astra-020`) pairs two state rows per SIMD group in multi-token `GATED_DELTA_NET`; `0014` (`astra-025`) fuses `CONCAT` + state `CPY` + `SSM_CONV` + `SILU` on decode; `0016` (`astra-031`) fuses GDN output `RMS_NORM+MUL` + `SIGMOID` gate + HC inject; `0018` (`astra-039`) folds GDN alpha/beta gate transforms into the `Q8_0` `beta_alpha` matvec store.
  - **MoE experts, router & prefill ID-map construction (6 patches):** `0007` (`astra-013`) pairs two rows per SIMD group in `K = 512` `Q5_K` MoE down matvecs (filling 16 idle lanes); `0010` (`astra-019`) counts prefill MoE ID-map experts from inputs into shared counters; `0012` (`astra-023`) fuses shared-expert `MUL` + `MOE_REDUCE` + `ffn_out ADD`; `0013` (`astra-024`) reuses the MoE prefill ID-map between adjacent `gate` and `up` projections; `0015` (`astra-029`) replaces pass 2's `E × T` scan with a chunked bitmap + popcount stable rank; `0017` (`astra-033`) reduces the `K = 2048` F32 decode router matvec in registers on one SIMD group per row.
- **[tools/qwen4-dump/](tools/qwen4-dump/README.md): optional 3-patch series (`0001`–`0003`)** adding `llama-qwen4-dump`, the callback-off streaming logit/MTP diagnostic building block used by our internal gate (applies cleanly to stock `59b716523` or on top of all 18 kernel patches; the Python harness, fixture manifests, and stock references are not shipped in `v1.0.0`).
- **[docs/results.md](docs/results.md), [docs/measurement.md](docs/measurement.md), and [results/scoreboard.tsv](results/scoreboard.tsv):** full record of all 51 candidate runs (44 unique ideas: 18 kept, 26 non-kept), seven cumulative stock-vs-head milestones, quality checkpoints, MTP depth 1 vs 2 comparison, 4-bit quant format comparison, stock batch-shape sensitivity findings, parked numerical-lane calibration results, and the separate looped-Qwen4 evaluation.

Headline speed (M3 Max 64 GB, AC 140 W, `UD-Q4_K_XL`, `-c 16384 -np 1`, 10 alternating pairs + 1 warm-up pair vs stock `59b716523`/`8b017e5d6`):

- **All 18 patches (`7521efd5e9ae`, 2026-12-10 — WHOLE-RUN NOISE FLAG: all 4 cases noisy, base CV 1.84–5.20 %, 6 network receive events 7.2–10.1 MB/s during pair 1 discarded/rerun, both arms varied and slow stock outliers occurred; pre-specified paired mean ± SE shown alongside post-hoc median per-pair gain, chosen after seeing the noisy run as a descriptive robustness check without an uncertainty interval):** short decode **+15.93 ± 0.62 %** mean (post-hoc med +15.63 %, 59.50 → 68.49 tok/s med), 10k decode **+16.02 ± 0.83 %** mean (post-hoc med +15.83 %, 57.58 → 66.48 tok/s med), 10k prefill **+7.09 ± 1.66 %** mean (post-hoc med +5.57 %, 985.4 → 1,043.7 tok/s med), MTP depth-1 chat decode **+8.08 ± 0.68 %** mean (post-hoc med +7.79 %, 73.17 → 79.03 tok/s med).
- **Previous clean milestone — patches 1–17 (`c17626c717ee`, 2026-12-08, zero noisy flags):** short decode **59.08 → 67.82 tok/s (+14.81 ± 0.29 %)**, 10k decode **57.39 → 65.90 tok/s (+14.83 ± 0.39 %)**, 10k prefill **1,005.1 → 1,060.4 tok/s (+5.50 ± 0.03 %)**, MTP depth-1 chat decode **73.47 → 79.02 tok/s (+7.55 ± 0.18 %)**.

Correctness verified on all 18 patches (`7521efd5e9ae`):

- **62/62 exact-lane gate comparisons** matched stock `59b716523` across two separate launches for our 31 fixed fixtures at the same shapes (17 main fixtures covering `-ub` 1, 2, 3, 4, 5, 8, 9, 16, 31, 32, 33, server-shaped prefill up to 512, and a 3,000-token sparse-indexer prompt; plus 14 MTP fixtures at depths 1 and 2 compared against same-shape stock MTP).
- **20k and 32k long-context checkpoints:** 65/65 checked logit rows (the last prefill row plus 64 decoded rows) matched stock on both.
- **Quality checkpoint (`llama-server -c 65536 -np 1`, thinking off, pinned seeds):** PASS — GPQA Diamond 50 **37/50** vs 37/50, IFEval 100 **79/100** (131/154 instructions) vs 79/100, **0 discordant items**, and **50/50 GPQA answers + 100/100 IFEval responses byte-for-byte identical to stock**. (Thinking on at `low` effort was checked at 10 keeps `a03e42f80787`: GPQA 44/50, IFEval 80/100, 50/50 and 100/100 responses byte-identical to stock after seeding IFEval item 1122; not re-run on patches 11–18.)

Caveats & not checked:

- Tested only on an M3 Max (64 GB), `UD-Q4_K_XL`, single stream (`-np 1`), and finite fixed-text fixtures. No equality between MTP and non-MTP decoding is claimed (stock MTP already diverged from non-MTP after ~170 tokens in our greedy smoke test because verification runs multi-row batches). Untested: inputs or batch shapes outside those fixtures, MTP depth 3+, multi-slot serving (`-np > 1`), vision (`mmproj-BF16.gguf`), tuned MTP-on answer quality (GPQA/IFEval), thinking-on quality past patch 10, other quants on the tuned build, and other Apple Silicon chips.
- Exactness is verified at a **fixed batch shape** against stock `llama.cpp`; stock `llama.cpp` itself produces different logits across micro-batch sizes on Metal (due to half-precision activation staging in `mul_mm` / `mul_mm_id`).
