# `llama-qwen4-dump` — streaming logit/MTP diagnostic building block (optional)

This folder holds the **3-patch series** (`0001`–`0003`) that adds `tools/qwen4-dump/` (`llama-qwen4-dump`) to `llama.cpp` `59b716523` (`b12973`). **The same three patches also apply, unchanged, to `llama.cpp` `v1.2.0`** (`git am`, no conflict, checked 2026-12-18): applied to unmodified `v1.2.0` or on top of the 21 patches in `patches/llama.cpp-v1.2.0/`, with the 21 patches the tree is `147bc8973fc29f3c1a3a041e767cb6eb38c882ea`, the tree our `v1.2.0` gate and benchmarks ran on. You do **not** need these patches to use the Metal kernel speed patches in `patches/`.

**Scope:** `llama-qwen4-dump` is a **diagnostic building block**—the C++ binary that our internal gate called to hash logit rows and MTP artifacts—**not** a self-contained reproducible gate. The `v1.0.x` and `v1.1` releases (`v1.0.0`, `v1.0.1`, `v1.1.0`) do **not** ship the Python automation harness, fixture manifests, frozen token-ID inputs, comparator script, or frozen stock reference hashes needed to re-run our 62-comparison gate suite end to end (shipping the automation harness is parked for a later release). You can still use `llama-qwen4-dump` directly on your own token-ID files to compare stock `59b716523` against a patched build at matched batch shapes.

## What `llama-qwen4-dump` does

`llama-qwen4-dump` drives the `llama.cpp` C API (`llama_process`, `llama_get_logits_ith`) with **no evaluation callback** (`cb_eval` off), matching `llama-server`'s graph and fusions (`-np 1` default, server warm-up, `common_context_can_seq_rm()` probe, exact server prefill batch boundaries and output masks). For each recorded position it hashes the raw 32-bit float logit row (SHA-256 over all 248,320 vocabulary entries, using `llama.cpp`'s bundled public-domain `vendor/hash`), computes next-token negative log-likelihood in double precision, records top-1 token ID and top-1/top-2 margin, and flags any non-finite value. Full logit rows are saved only on request.

Supported modes:
- `prefill-decode`: prefills a prompt using `llama-server`'s batching (logits requested on the last prompt row only) and then feeds fixed single-token decode steps.
- `chunks`: feeds a fixed token sequence in uniform micro-batches (`-ub U`) to exercise kernel-selection thresholds (`U = 2, 3, 4, 5, 8, 9, 16, 31, 32, 33`).
- `mtp-hidden`, `mtp-draft-head`, `mtp-trace`, `mtp-replay`: exercises Qwen4's built-in multi-token-prediction (MTP) target hidden states (`h_nextn`), teacher-forced draft-head logits, live greedy traces, and verification replay after accept, reject, and rollback at depths 1 and 2.

## How to apply and build

The three patches apply cleanly to unmodified `llama.cpp` `59b716523` **or** on top of the 18 kernel patches in `patches/llama.cpp-b12973/` (zero file overlap; the combined tree matches our tested head `61c6212fed213573f98fa580836b2ad0d03a231c` byte for byte):

```bash
cd ./llama.cpp
git am /path/to/tools/qwen4-dump/00*.patch
cmake --build ../build-qwen4-metal --target llama-qwen4-dump -j"$(sysctl -n hw.ncpu)"
```

## Provenance and license

- Written by Claude Sonnet 5.5 (Anthropic), reviewed by GPT-6.1 Terra (OpenAI); see `Written-by:` and `Reviewed-by:` trailers in `0001`–`0003`.
- Built against MIT-licensed `llama.cpp`; `LICENSE-LLAMA.CPP` in this folder keeps `llama.cpp`'s copyright and MIT notice.
