# Tuned UD-IQ4_XS vs tuned UD-Q4_K_XL, same binary (head 8152985bf35c, llama.cpp b12973 base), 2026-12-20 02:26-03:00Z: PARTIAL, 9 of 10 counted pairs

Stopped by the memory guard (3 invalid pairs; more than 2 stop the run). No summary was written; the table is computed from the per-pair lines below (mean of the paired ratios, SE of the mean, rounded to 0.01 %). Gain = IQ4_XS / XL - 1 in rate (positive TTFT gain = lower TTFT for IQ4_XS). Invalid events: pair 1 (+5 global pageouts), pair 2 (+5), pair 10 (+3); swap-ins and swap-outs flat, server page-ins <= 65. Pairs 1 and 2 were re-run.

| case | mean gain % | SE % | min | max |
|---|---:|---:|---:|---:|
| decode-short | +4.92 | 0.46 | +3.95 | +8.51 |
| decode-10k | +4.48 | 0.57 | +1.19 | +7.71 |
| prefill-10k | +0.15 | 0.02 | +0.06 | +0.26 |
| decode-mtp | +2.99 | 0.07 | +2.81 | +3.29 |
| ttft-first | +3.15 | 1.02 | -2.17 | +7.96 |
| ttft-short | +1.97 | 0.85 | -1.28 | +6.14 |
| ttft-long | +0.11 | 0.03 | -0.01 | +0.23 |

Per-pair lines (counted pairs):

```
pair 1: decode-short +8.51%, decode-10k +4.18%, prefill-10k +0.06%, decode-mtp +3.29%, ttft-first +0.29%, ttft-short +0.78%, ttft-long +0.04%
pair 2: decode-short +4.50%, decode-10k +4.72%, prefill-10k +0.07%, decode-mtp +3.29%, ttft-first +2.86%, ttft-short +0.58%, ttft-long +0.03%
pair 3: decode-short +3.95%, decode-10k +1.19%, prefill-10k +0.13%, decode-mtp +2.85%, ttft-first +5.43%, ttft-short +4.71%, ttft-long +0.15%
pair 4: decode-short +4.49%, decode-10k +5.44%, prefill-10k +0.23%, decode-mtp +2.86%, ttft-first +4.23%, ttft-short -1.14%, ttft-long +0.23%
pair 5: decode-short +4.54%, decode-10k +7.71%, prefill-10k +0.26%, decode-mtp +3.17%, ttft-first +7.96%, ttft-short +6.14%, ttft-long +0.03%
pair 6: decode-short +4.56%, decode-10k +4.81%, prefill-10k +0.21%, decode-mtp +2.81%, ttft-first +3.08%, ttft-short -1.28%, ttft-long +0.19%
pair 7: decode-short +4.82%, decode-10k +3.73%, prefill-10k +0.11%, decode-mtp +2.95%, ttft-first +1.24%, ttft-short +2.63%, ttft-long -0.01%
pair 8: decode-short +4.48%, decode-10k +4.88%, prefill-10k +0.12%, decode-mtp +2.85%, ttft-first -2.17%, ttft-short +1.67%, ttft-long +0.18%
pair 9: decode-short +4.42%, decode-10k +3.70%, prefill-10k +0.20%, decode-mtp +2.83%, ttft-first +5.46%, ttft-short +3.61%, ttft-long +0.19%
```
