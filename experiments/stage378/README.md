# Stage 378 — Shared paged KV in native greedy decoding

Stage 347 now accepts a templated KV address function and Stage 353 accepts
an optional attention callback. The defaults retain dense addressing.
The Stage 370 decoder supplies a separate unconstrained output reference.
Use the Stage 353 AVX-512 CPU environment and run here for Stages 378–379.

```sh
source ../stage34/env.sh
python run378.py
```

Replay all 24 Stage 374 eight-lane workloads from the original Stage 352
prompts with seed 116. Token stops are evaluated during generation. Each
request keeps a compact 64-token prefix. The generated entries occupy a
shared FP32 suffix pool with 128 or 256 slots, in pages of 4, 8 or 16.
An oldest-first allocator reserves enough free frames for the oldest live
request to finish. Blocked lanes use scratch attention at position zero.
The native implementation caches the physical index once per generated
position. It uses linear, XOR or lane-rotated indices from Stage 375.

For each setting a dense control follows the same allocation and stall
schedule while reading private contiguous KV. Compare all 96 final normalized
hidden components on every incremental step, aligned by request and position,
against this control. Compare padded output IDs against unlimited refill.
All 576 runs matched IDs, all 432 paged comparisons matched FP32 bit patterns,
and ticks, blocked lane ticks, peak slots and allocations matched Stage 374.
The diff_bits column counts unequal FP32 words. Timing here includes trace
writes and uses fixed layout order. See Stage 379 for rotated measurements.

Bank indices here permute CPU addresses. No FPGA port arbitration occurs.
