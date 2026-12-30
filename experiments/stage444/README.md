# Stage 444 — Exact fallback in free-running decoding

Run `source ../stage34/env.sh` then `python live444.py` here. Test
Stage 352 windows 320–383 outside Stage 440's sample and integer heads
116–118. Compare 32-step greedy generation to Stage 350 fused outputs.
Rotate dense and both winner-certificate modes three times after warmup.
Timing covers native decode after prefill. Precomputed weight extrema,
output allocation and validation are excluded.

| Mode | Accepted / 6144 | Fallback calls | Median elapsed / base |
|---|---:|---:|---:|
| x1 winner | 6011 | 133 | 1.015 |
| x4 winner | 5028 | 1116 | 1.044 |

Counts use one repetition. All 1,728 timed sequences matched the dense
reference. Median ratios use 576 pairs per mode. The guard preserved
output under feedback. Neither threshold improved median elapsed time.
Repeated text windows and a shared CPU limit generalization. No FPGA
implementation or power measurement was made in these stages.
