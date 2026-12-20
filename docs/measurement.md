# How we measure speed and check correctness

Every speedup number in this repository depends on two things: how we prevent laptop background noise from fooling the benchmark, and how we verify that a GPU kernel change never alters the model's outputs. This page documents both protocols in full.

---

## 1. Benchmark protocol and quiet-Mac rules

All candidate-loop, cumulative stock-vs-head, and tuned MTP-depth speed runs were measured on an **Apple M3 Max MacBook Pro (64 GB unified memory)** on its 140 W AC power adapter, serving `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`, shard 1 = 24.72 GB + engram shard 2 = 11.5 GB, SHA-256 verified against Hugging Face) through `llama-server -c 16384 -np 1` (single request slot, flash attention auto, default lazy mmap engram `--lazy-mode auto`, `temperature 0`, `cache_prompt false`, `ignore_eos true`). `v1.1` adds a second model (`UD-IQ4_XS`, same speed protocol, its own stock reference) and a second `llama.cpp` base (`v1.2.0`, with its own stock reference; both arms built with the same compiler). Other experiments used their own stated setups: Phase 1 stock baseline runs (Engram placement, MTP depths, 4-bit formats) used `llama-server -c 12288 -np 1`; quality checkpoints used `llama-server -c 65536 -np 1`; and the separate looped-Qwen4 experiment used 4-bit MLX weights on `mlx-lm`.

### Four benchmark cases

Each benchmark arm starts two fresh `llama-server` processes—one without MTP (for the first three cases) and one with `--spec-type draft-mtp --spec-draft-n-max 1` (for `decode-mtp`), each given a 32-token in-process warm-up before timed requests:

1. **`decode-short`**: 128-token prompt (first 128 tokens of `llama.cpp` `src/llama-sampler.cpp`), 256 tokens generated.
2. **`prefill-10k`**: 10,000-token prompt (first 10,000 tokens of `llama.cpp` `tools/server/README.md`).
3. **`decode-10k`**: 128 tokens generated immediately after the 10,000-token prompt.
4. **`decode-mtp`**: aggregate decode throughput across three fresh chat prompts (story, CRISPR explanation, Python interval-merge function; 384 tokens generated each, thinking off) at MTP depth 1. Every exact-lane candidate is required to produce **identical output token IDs** to the head on every prompt (`TokenMismatch` is fatal), controlling the generated output sequence (token-ID equality alone does not establish identical draft proposals or acceptance lengths; draft proposals and accept lengths are checked separately in the MTP gate fixtures).

### Paired alternating runs, warm-up, and keep rules

- **Heat-soak:** 8 minutes (480 s) before starting a loop session so the MacBook reaches thermal steady state.
- **Alternating pairs:** each candidate is timed back-to-back against the current head (`head` then `candidate`, alternating order per pair) for **1 uncounted warm-up pair + 5 counted pairs** per candidate (10 counted pairs for cumulative stock-vs-head milestones and for **four 10-pair re-runs across three promising noisy-revert candidates**: `astra-005`, `astra-006`, and `astra-018` twice). Gains are the mean of per-pair percentage ratios `(cand / head - 1) × 100` with their paired standard error (`SE`).
- **Keep rule:** a candidate is kept if **at least one** of the four cases gains **`> 3 × SE` and `> 0.3 %`**, and **no case** regresses by **`> 3 × SE` and `> 1.0 %`**.
- **Noise flags:** any case with paired **`SE > 0.40 %`** or base-arm **`CV > 1.0 %`** is flagged noisy in `scoreboard.tsv`. A non-kept candidate with any noisy case is recorded as `noisy-revert` (and held for potential 10-pair re-measurement) rather than silently discarded.
- **Quiet-Mac preflight and monitor:** before and every 5 seconds during every benchmark arm, the runner checks: 140 W AC power (battery ≥ 50 %), no heavy desktop apps (`Claude`, `LM Studio`, `Activity Monitor`), Time Machine idle, Spotlight indexing off, no active download processes, non-loopback network receive rate below 5 MB/s averaged over ≥ 20 s (tightened from 1 MB/s after two false aborts on transient 2.5–5.1 MB/s bursts during night 1; real downloads here run 7–27 MB/s), and no competing GPU processes. Idle macOS daemons are recorded, not paused.

### Time to first token

Added in `v1.1` as three opt-in cases of the same paired run (not part of the 5-pair candidate loop). Each arm starts a fresh `llama-server` (`-c 16384 -np 1`, MTP off) for these and sends, in order:

1. **`ttft-first`:** 50 tokens (first 50 of the `decode-short` prompt) as the very first request, with no warm-up. This is the first request to a freshly started server **with the OS file cache warm**, not a cold machine: the heat soak and the server's own start-up warm-up leave the GPU hot and the weight and engram pages mostly resident. It is the noisiest case and is reported separately.
2. **`ttft-short`:** the same 50 tokens again, prompt cache cold (`cache_prompt` false), server warm.
3. **`ttft-long`:** the 10,000-token prompt of the prefill case, prompt cache cold.

**Timer and value.** Client side: the clock starts just before the request is sent (so it includes opening the local HTTP connection) and stops at the first streamed chunk that carries a token id or text (`/completion` with `"stream": true`, `n_predict` 2, greedy, token ids as the prompt, so tokenisation time is excluded). It is what a client sees, not the instant the model produced its first token; server start-up is not included. The pair value is 1 / TTFT and the gain is stock TTFT ÷ tuned TTFT − 1 (positive = tuned is faster), with the same pairing, warm-up pair and paired SE as every other case. The noise flags (SE > 0.40 %, base CV > 1.0 %) are applied to these cases by the same rule.

### Memory guard (`v1.1`)

From the `v1.2.0` runs on, timed segments are also checked against memory growth: a segment is **invalid** if the global pageouts, swapouts or swap-ins grow during it, or if the server process's own page-ins grow by more than 8,192 pages (128 MiB) in a counted pair. An invalid pair is discarded and re-run, and more than 2 invalid pairs stop the run (this is what stopped the two stock-`v1.2.0`-versus-`59b716523` runs). **Exception, by design:** the server's page-ins during `ttft-first` are logged, not used to invalidate it, because first-use reads are part of what that case measures (pageouts and swapouts still invalidate it). Page-ins are not checked in the warm-up pair. The page-in counter is the per-process one from `libproc`; `ps`'s own `pagein` column reads 0 for every process on this macOS and cannot be used.

### MTP acceptance in the benchmark

From `v1.2.0` on, the `decode-mtp` case also records the server's `draft_n` and `draft_n_accepted` per pair, so MTP speed is not reported without its acceptance (an upstream change to the draft head, as in `v1.2.0`, changes acceptance independently of kernel speed).

### Benchmark noise calibration (2026-12-05)

Before running the first candidate, we ran stock (`8b017e5d69f2`) against itself for 10 counted pairs + 1 warm-up pair under quiet night conditions (`20261205T033328Z`):

| Case | Mean gain % | Paired SE % (10 pairs) | SD of paired ratio % | Base CV % | Implied 5-pair SE % |
|---|---:|---:|---:|---:|---:|
| `decode-short` | +1.31 | 1.09 | 3.44 | 2.93 | 1.54 |
| `decode-10k` | +0.88 | 0.53 | 1.67 | 3.03 | 0.75 |
| `prefill-10k` | +0.03 | 0.34 | 1.06 | 1.10 | 0.47 |
| `decode-mtp` | +0.14 | 0.22 | 0.70 | 2.87 | 0.31 |

All of that excess base CV (~2.9–3.0 %) came from **one unexplained 4-minute episode** (03:23–03:27 UTC) during which *both* arms simultaneously ran ~9 % faster (the display turning off matched its start, not its end; it did not recur over the next ~9 hours). Outside that episode, base CV settled to 0.2–0.6 % and 5-pair paired SE to ~0.2–0.5 % on decode and ~0.04–0.08 % on prefill—meaning a 5-pair run cleanly resolves prefill wins down to ~0.3 % and decode wins above roughly ~1.0–1.2 %.

---

## 2. Exact-lane correctness gate (`llama-qwen4-dump`)

### Why we compare at a fixed batch shape and ban `cb_eval`

Two early findings shaped the gate:

1. **Stock `llama.cpp` itself depends on micro-batch size on Metal.** Feeding the same text with `-ub 1` (decode) vs `-ub 32..512` (prefill) produces a mean KL divergence of `0.0294` (95.4 % top-1 agreement)—comparable to the entire 4-bit quantisation error (`0.0375` vs BF16, per Unsloth). We traced this to half-precision (`half`) activation staging in stock Metal's `mul_mm` and `mul_mm_id` kernels versus 32-bit float (`f32`) activations in `mul_mv` / `mul_mv_id` (forcing both dense and MoE matmuls onto `mul_mv` at `-ub 512` drops KLD vs `-ub 1` from `0.0294` to `0.00048`, 99.6 % top-1). Because of this, every candidate is compared against **stock `59b716523` at the exact same batch shape**, never against stock's cross-shape spread and never chained against the previous kept build.
2. **Never gate with `cb_eval`.** Turning on `llama.cpp`'s tensor-inspection callback splits the compute graph and synchronises after every requested node (`ggml-backend.cpp:2333–2363`), which disables Metal fusions (such as stock `TOPK_MOE`) and masks missing barriers. Every gate verdict comes from **callback-off** runs using `llama-qwen4-dump` ([tools/qwen4-dump/](../tools/qwen4-dump/README.md)), which matches `llama-server`'s graph, warm-up, output mask (last prompt row only during prefill), and batching.

### Stock determinism and the 62 per-candidate comparisons

Before tuning began, we verified that unmodified stock `59b716523` is **100 % deterministic across separate process launches** on every single fixture in our suite (19 main fixtures + 14 MTP fixtures, zero non-finite rows, byte-identical SHA-256 hashes on every 248,320-entry f32 logit row).

Every candidate patch then runs **31 fixed-text fixtures × 2 separate launches = 62 comparisons** against frozen stock `59b716523` references at the same batch shapes (~5.5–6.0 minutes per candidate; any differing checked logit row, MTP artifact mismatch, non-finite value, or metadata mismatch fails closed):

- **4 full decode fixtures (`-ub 1`, 2,345 positions total):** `factual` (386 rows), `code` (768), `tool_call` (916), `poetry` (275).
- **1 sparse-attention indexer fixture (`gate-indexer-long3k`, 256 decode positions):** a 3,000-token prompt exceeding Qwen4's sparse-attention indexer `top_k = 2048`, so the indexer actively drops keys.
- **2 server-shaped prefill fixtures:** `gate-prefill-long3k-2900` (9 checkpoint rows across 512-token chunks up to 2,900 tokens) and `gate-prefill-chat-tool` (1 last-prompt row on a formatted tool-calling chat prompt).
- **10 micro-batch threshold fixtures (`-ub` = 2, 3, 4, 5, 8, 9, 16, 31, 32, 33; 231–256 rows each):** specifically chosen to hit every kernel-selection boundary in `ggml-metal-common.cpp` (`q4_K` `mul_mv` → `mul_mv_mma` at 3; `f32` `mul_mv_ext` 2–5 → `mma` 6–16; `mma` `rt` 1 → 2 above 8; MoE `mul_mv_id` → `mul_mm_id` at 32).
- **14 MTP fixtures at depths 1 and 2 (`mtp-suite.json`):**
  - `mtp-hidden-d{1,2}`: target `h_nextn` hidden state (8,192 f32) hashed at all 256 positions of `factual`, plus last prefill logits.
  - `mtp-draft-head-d{1,2}`: teacher-forced MTP draft head on frozen stock `(token, h)` pairs (192 catch-up + 63 single-token steps, hashing both draft logits and draft hidden output).
  - `mtp-trace-{story,explain,code}-d{1,2}`: live greedy MTP traces matching stock `llama-server` token for token and accept-length for accept-length.
  - `mtp-replay-d{1,2}` and `mtp-replay-long3k-d{1,2}`: fixed draft proposals replayed through target verification with recurrent-state rollback (`rs_replay`) after full accept, reject, and partial rollback.

### Long-context checkpoints (`20k` and `32k`)

At milestone heads—including the final 18-keep head `7521efd5e9ae`—we also run two long-context fixtures at `-c 65536 -np 1`:
- **`gate-long20k`**: 20,480-token prefill + 64 decode steps (65 checked logit rows: the last prefill row plus 64 decoded rows).
- **`gate-long32k`**: 32,768-token prefill + 64 decode steps (65 checked logit rows: the last prefill row plus 64 decoded rows).

### Runner dry-run verification (2026-12-04)

Before accepting real candidates, we validated the gate with four synthetic candidates (`gate_only`):
- **`zz-noop-plumbing`** (comment added to `ggml-metal-common.cpp`): **PASSED 62/62** identical to stock.
- **`zz-broken-1-rmsnorm-constant`** (0.01 % scale error, `1.0001f` in `kernel_rms_norm_fuse_impl`): **FAILED** pass 1 (`gate-decode-factual`: 386/386 positions differed, 14 top-1 flips, max |ΔNLL| 1.49).
- **`zz-broken-2-rmsnorm-barrier`** (removed `threadgroup_barrier` in RMSNorm): **FAILED** pass 1 (`gate-decode-factual`: 386/386 differed, 47 top-1 flips, max |ΔNLL| 5.06).
- **`zz-broken-3-no-dependency-barriers`** (disabled `ggml_mem_ranges_check`): **FAILED** pass 1 as **invalid / non-finite logits** (NaN/Inf on the first row).

---

## 3. End-to-end quality checkpoint (GPQA Diamond 50 and IFEval 100)

At session milestones, we serve the head binary through `llama-server -c 65536 -np 1` (MTP off) on two frozen slices borrowed from our earlier Inkling tuning harness:
- **GPQA Diamond:** frozen 50-item slice.
- **IFEval:** frozen 100-prompt (154-instruction) slice.

Settings: explicit Qwen non-thinking sampling (`temperature 0.7`, `top_p 0.8`, `top_k 20`, `min_p 0.0`, `presence_penalty 1.5`, `repeat_penalty 1.0`, `repeat_last_n 64`, `frequency_penalty 0.0`), pinned per-item seeds, thinking off (`enable_thinking=false`), `cache_prompt=false`. For the thinking-on check (`effort=low`), Unsloth's recommended thinking sampling (`temperature 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0.0`, `presence_penalty 0.0`, `repeat_penalty 1.0`) was used.

**Scoring & verdict:** exact one-sided McNemar test on discordant items for GPQA and IFEval prompt-level accuracy (`FAIL` if `p < 0.05`, `WARN` if `p < 0.20`), plus a prompt-clustered bootstrap on IFEval instructions (`WARN` only), and a non-answer guard. Two back-to-back stock runs (`stock-1` and `stock-2`, 2026-12-04) produced identical results item for item (**GPQA 37/50**, **IFEval 79/100**, 131/154 instructions, 0 discordant).

**Note on IFEval item 1122 rescoring:** early runs on 2026-12-06 showed a 1-item flip on IFEval (78 vs 79, and 80 vs 79 on thinking-low) despite identical model responses. Investigation found that upstream IFEval's verifier calls Python's unseeded `random.choice` on item 1122 (and item 1129, not in our slice) to pick a placeholder letter. After seeding that verifier call and validating response provenance (reviewed across three passes), rescoring the stored responses confirmed **0 discordant items** and **100/100 byte-identical IFEval responses** (plus **50/50 byte-identical GPQA answers**) against stock on every exact-lane checkpoint.

### Quality runs on all 541 IFEval prompts (`v1.1`)

The checkpoint can also run **all 541 prompts of `google/IFEval`** (`--ifeval-all`; 834 instructions) with the GPQA 50 items. Everything else is as above (pinned per-item seeds, `llama-server -c 65536 -np 1 --jinja`, thinking off, the Qwen non-thinking sampler). A 541-prompt run is compared only with other 541-prompt runs; mixing it with a 100-prompt run is marked INVALID. The report adds the exact McNemar test and a Wald interval for the paired difference. These are tripwires with wide intervals (about ±1.5 points at 541 prompts): they cannot show that two runs are equal, only that a loss larger than the interval was not seen.

### Gate on another model or another `llama.cpp` base (`v1.1`)

- **Another model (`UD-IQ4_XS`):** the harness takes a model profile (its own GGUF files, checked against a manifest and SHA-256 list; its own stock reference; its own candidate branch and queue). The fixtures and seeds are the `UD-Q4_K_XL` ones. Eight of the MTP manifests depend on the model and were frozen from the stock run of that model.
- **Another base (`v1.2.0`):** a new stock reference is built (stock + `qwen4-dump`), the fixture manifests are regenerated and checked against the old ones (only fused-op log lines may differ), stock determinism is re-established (62/62 identical over two passes), and then the tuned head is compared against that reference as before. The gate compares tuned against stock **of the same base**; differences between the bases are examined separately, on the same fixtures, as information, not as a pass/fail.

