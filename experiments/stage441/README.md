# Stage 441 — Cost of broadcast skips and weight masking

Run `source ../stage34/env.sh` and `python bench441.py` here. Run
`python report.py` after completing Stages 439–444 for the aggregate
comparisons. Capture 512 hidden states per Stage 364 block (0–3) and
head (116–118) using dense greedy feedback. Replay the states in a single
native call per mode with eight rotations after warmup. Exclude model
setup, prefill, output allocation, packing and validation. Each median
is over 96 ratios paired on block, head and rotation. Lower is faster.

| Mode | Projection / base | Projection plus scoring / base |
|---|---:|---:|
| vec | 1.022 | 0.975 |
| x0 | 1.109 | 0.970 |
| w0 | 1.088 | 0.949 |
| both | 1.163 | 0.984 |
| x1 | 1.097 | 0.973 |
| x4 | 1.092 | 0.975 |
| w1 | 1.164 | 0.984 |

The exact combined mask reduced nominal products on Stage 439 but took
longer in this projection-only test. Small changes after adding the common
2,048-token scan did not translate into a clear Stage 440 rollout gain.
The baseline compiler may vectorize scalar source. CPU timings on a shared
Xeon Platinum 8573C do not measure accelerator energy.
