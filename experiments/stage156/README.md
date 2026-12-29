# Stage 156 — CPU cost of eager shared products

Run `source ../stage34/env.sh && python timing.py`. Single-thread PyTorch
on Xeon Platinum 8573C, seed 116, Stage 153 activation centers before
tuning. Compare pre-expanded FP32 GEMM, table lookup with eager gather
and sum, and reconstructing then multiplying on each call. Randomize
method order, discard five rounds and record 31 samples in ns.
Use repeated hot inputs. Other workspace jobs could contend for CPU.
Check against GEMM before timing. Peak absolute discrepancy 1.53e-5.

| K=16 batch | GEMM µs | Lookup µs | Expand µs |
|---:|---:|---:|---:|
|1|28.6|86.4|516.7|
|8|68.0|440.0|567.5|
|64|231.1|3561.2|767.8|
|256|740.7|26363.4|1272.1|

GEMM wins all twelve median comparisons. Eager lookup materializes
24 × batch × 2048 FP32 values before reduction, 48 MiB at batch 256.
These are projection timings only, with no FPGA measurement.
