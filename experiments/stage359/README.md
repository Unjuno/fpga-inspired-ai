# Stage 359 — Double-buffered prefill and decode

Run two stages on a backlog of 16 independent groups. A fill writes 64-token PyTorch KV state. Decode consumes it for 32 predictions with the Stage 353 native kernels and Stage 354 frozen tile sizes. Direct alternates both stages on the caller. Serial uses two persistent FIFO workers but waits for every decode before the next fill. Pingpong allows the next fill on a second KV slot. Dual assigns alternating groups to two workers, each executing both stages. Only the first 64 KV positions must be overwritten during fill because future positions are never read before being written.

Use Stage 352 inputs, head 116, greedy feedback, eight rotated repetitions alternating between two disjoint group lists per width. One Torch intra-op thread. Workers share immutable model parameters and own separate writable buffers. Stage 353 Linux AVX-512F and compiler requirements apply throughout this series.

Median paired speedup against direct

Streams per group | Serial | Pingpong | Dual | Pingpong predictions/s
--- | --- | --- | --- | ---
1 | 1.011 | 0.985 | 0.894 | 12128
4 | 0.874 | 1.203 | 1.320 | 21847
8 | 0.848 | 1.146 | 1.410 | 21426

All IDs agree. One stream regresses here. Elapsed wall time includes submission, fill, feedback, decode and drain. Exclude pool creation, model packing, initial allocation and output stacking. First completion is the earliest entire group to finish. CPU time sums active stage thread clocks and excludes scheduler overhead. Overlap sums intersections of fill and decode wall intervals, including possible descheduling. Dual can also overlap two fills or two decodes, which this column omits. These are shared-host CPU measurements.

```bash
source ../stage34/env.sh
python pipe359.py
python report.py
```
