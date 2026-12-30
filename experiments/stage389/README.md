# Stage 389 — Mixed caps in native SIMD decode

Use Stage 381's AVX-512 environment. Run here with
`source ../stage34/env.sh` then `python mixed389.py`. Test two integer
heads (116 and 118), two Stage 352 blocks and all five Stage 388 profiles
with and without stop ID 32. Use scratch prefill and four rotations after
warmup. Compare padded IDs with unlimited dense refill. Check native ticks,
blocked lane ticks and peak slots against Stage 374 replay.

| Policy | Slots | Median decode time / max | Faster pairs |
|---|---|---:|---:|
| max | 256 | 1 | — |
| fixed | 128 | 0.994 | 86/160 |
| guard | Top eight with old reserve | 0.978 | 95/160 |
| top | Top eight with native bound check | 1.000 | 80/160 |

Fixed blocked in 5 of 40 cases. Neither top-eight variant blocked. All 640
runs matched IDs. The bound reduced capacity in four profiles. Removing
the guard gave no clear speed benefit. The timer includes native bound
validation and decoding, excluding Python sizing, prefill and pool setup.
