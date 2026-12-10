# Public candidate scoreboard

`scoreboard.tsv` contains the same **51 exact-lane candidate run records** (normalized to Unix LF line endings) across **44 unique candidates** (`astra-001` through `astra-043`, including the `astra-026` retry) evaluated by the automated loop runner against `llama.cpp` `59b716523` (`b12973`) on an M3 Max (64 GB), `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`, single stream (`-np 1`), context `16384`.

## Columns

- `time_utc`: UTC completion timestamp of the run.
- `cand`: candidate identifier.
- `author`: authoring model handle (`astra` = GPT-6.2 Astra, OpenAI).
- `area`: targeted kernel or dispatch chain.
- `lane`: declared correctness lane (`exact` for all 51 runs: specifies the exact-lane standard requiring checked logit rows and specified MTP artifacts to match stock `59b716523` for our 31 fixed fixtures at the same shapes; only runs with `gate == pass` satisfied it—one run, `astra-026-moe-map-zero`, failed the gate).
- `base`: 12-character commit hash of the head the candidate was built and timed against (**not** stock, except for `astra-001` whose base `8b017e5d69f2` is stock plus the `llama-qwen4-dump` tool).
- `status`: `kept` (18), `noisy-revert` (26), `reverted` (6), or `gate-failed` (1).
- `reason`: keep trigger or revert/failure reason. Keep rule: at least one case gains `> 3 × SE` and `> 0.3 %`, with no case regressing `> 3 × SE` and `> 1.0 %`.
- `gate`, `gate_first_failure`: exact-lane gate verdict (`pass` or `fail`) across 62 comparisons (31 fixtures × 2 separate launches) and the first failing stage when `fail`.
- `t_build_s`, `t_gate_s`, `t_bench_s`: wall-clock seconds for incremental build, two-pass gate, and paired alternating benchmark (5 counted pairs + 1 warm-up pair, ~1,040–1,080 s; four re-runs at 10 counted pairs + 1 warm-up pair took ~1,554–1,561 s: `astra-005` run 3, `astra-006` run 3, and `astra-018` runs 2 and 3).
- `decode-short_*`, `decode-10k_*`, `prefill-10k_*`, `decode-mtp_*`: paired mean gain (`%`), paired standard error (`SE %`), and base-arm coefficient of variation (`base_cv_pct %`) for each of the four benchmark cases (`decode-mtp` uses MTP depth 1 across three chat prompts, 384 tokens each).
- `noisy`: comma-separated list of cases flagged noisy (`SE > 0.40 %` or `base CV > 1.0 %`).
- `power`, `quiet`: recorded power adapter, battery state, and quiet-monitor status (`clear` means no forbidden apps, no Time Machine backup, no Spotlight indexing, no download > 5 MB/s over ≥ 20 s, and no competing GPU job).
- `binary_sha`: digest of the tested binary pair (`llama-server` + `libggml-metal`).
- `commit`: resulting commit hash on the tuning branch when `status == kept`. Each kept candidate's ID matches the `Candidate:` trailer inside its patch in [`patches/llama.cpp-b12973/`](../patches/llama.cpp-b12973/README.md) (`0001`–`0018`) and the table in [docs/results.md](../docs/results.md#all-18-kept-patches-grouped-by-idea-family).

**Reading rule:** gains are paired against each candidate's `base`, not against stock, so percentages across rows do not add up. Cumulative stock-versus-head gains are in [docs/results.md](../docs/results.md#cumulative-stock-versus-head-milestones).
