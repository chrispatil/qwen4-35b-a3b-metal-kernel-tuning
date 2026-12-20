# `s3a_repro.py`: does your server re-read a long prompt on every follow-up?

A small client (Python standard library only; it does not start a server) for the one-slot case described in the top-level README, [Agents on one slot](../../README.md#agents-on-one-slot-sharing-a-long-system-prompt). It uses synthetic text, so nothing private is involved.

It builds two conversations, **A** and **B**, that share about 19,300 tokens at the start and differ in their tails, then sends **A, B, A2** (A plus a follow-up) and **B2** (B plus a follow-up), greedy, 8 new tokens each. For every request it prints the prompt length, the tokens the server reused (`cache_n`), the tokens it processed (`prompt_n`) and the server's prompt time. It tokenizes with the server's own `/tokenize` and sends token arrays to `/completion`, and it stops if the server's `cache_n + prompt_n` differs from its own count (for example if a BOS token was added). The output file holds counts, timings and a hash of the 8 generated ids, not the ids.

Use a fresh server for each setting (the script cannot check that). `MODEL` is the first GGUF shard of a hybrid/recurrent model such as Qwen4-35B-A3B:

```bash
llama-server -m MODEL -c 32768 -np 1 --cache-ram 2048 --port 8084
python3 s3a_repro.py run --url http://127.0.0.1:8084 --label default --out default.json

llama-server -m MODEL -c 32768 -np 1 --cache-ram 2048 --slot-prompt-similarity 0 --port 8084
python3 s3a_repro.py run --url http://127.0.0.1:8084 --label sim0 --out sim0.json

python3 s3a_repro.py compare default.json sim0.json
```

What we saw on a hybrid model (Qwen4-35B-A3B `UD-Q4_K_XL`, M3 Max): with the default settings **A2 and B2 get `cache_n` 0** and re-read their whole prompt (about 21 s each); with `--slot-prompt-similarity 0` they restore from the host cache (`cache_n` 21,100 and 19,898; prompt time 0.3 s and 0.16 s). The four result files from our runs are in [`../../results/s3a/`](../../results/s3a/): `default-` and `sim0-20261215T054956Z.json` on `llama.cpp` `59b716523`, `master-default-` and `master-sim0-20261216T145230Z.json` on upstream master `08c00f2be` (the two master files were run about 15 hours apart; the file names share one timestamp). These are observations from normal use, one run per setting, not benchmarks. Not run on `v1.2.0`.

The prompts are generated from a fixed random seed with made-up syllables; the exact token counts depend on the server's tokenizer.
