# Stage 91 — pipeline timing recovery for SiLU

Run `source ../stage34/env.sh && python pipeline.py` with Stage 89 tools.
Also run `python -m unittest -q` in Stage 88 for an independent check of
tree optimization against every tree with up to six leaves. Register
the decoder output and the product and delay the bypass paths. The
checker samples immediately before each clock edge, using four sample
indices for three input-to-output clock intervals. Check all 4096 input
codes per synthesized design. Accept one new sample per clock.

| Intervals | Plan | Packed cells | Median estimated MHz |
|---|---|---:|---:|
|16|Equal|356|100.82|
|16|Uniform|465|81.85|
|16|Train|485|76.83|
|32|Equal|365|82.22|
|32|Uniform|520|76.66|
|32|Train|535|78.80|

All 18 routed estimates cleared 50 MHz compared with one of 18 in
Stage 89. For uniform 32, the frequency median rose from 40.68 to
76.66 MHz while cells rose from 404 to 520. Latency at the respective
medians increased from 24.58 to 39.13 ns. More steady-state throughput
therefore came with higher single-sample latency. No board timing,
IO constraints, backpressure or full-model throughput measurements.
