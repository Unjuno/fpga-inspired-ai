# Stage 343 — Whole-rollout timing sensitivity

Run `python system343.py` then `python report.py` here. Use Stage 340 measured event counts and Stage 334–337 median estimated selector frequencies. Each ledger row sums all positions for one mode and scenario. Rollout includes prefill. Decode excludes the first prediction of each window.

Model three Transformer blocks with 248832 linear MACs per input token and 576 attention MACs per causal query/key pair. Full recomputes each entire prefix. KV computes only one query after prefill. Assume ideal utilization at 16, 128 or 1024 MACs per cycle, rounding each prediction up. Charge 386 clocks for 384 streamed projection entries plus drain with overlapping bound generation, then Stage 340 scoring cycles. Charge one serialized tag query after the initial prediction and an insertion on every scan. Use result latency even for the streaming variant because predictions depend on prior results.

Fixed runs everything at 100 MHz. Independent holds the rest at 100 MHz and runs each selector at its own estimated frequency with free crossings. Shared assumes the rest can sustain 125 MHz and the slowest module limits all clocks. Dense omits the selector and uses the core ceiling in each case. These are sensitivity scenarios. They exclude memory stalls, normalization, softmax, masking, packing, top-K bookkeeping, clock crossings and external IO. The MAC rates and system clocks have not been synthesized together.

Percent reduction in modeled KV rollout time at 128 MACs per cycle

Mode | Cross vs base fixed | Independent | Shared | Cross vs dense independent
--- | --- | --- | --- | ---
Reference | 0 | 0.0201 | 11.3672 | 13.239
Greedy | 0 | 0.0178 | 11.3672 | 24.133
Full3 | 0 | 0.0209 | 11.3672 | 8.967

Cross and base both take five clocks. At fixed frequency there is no improvement. The large shared effect requires the selector to limit the entire system clock. The dense comparison also includes certified scan avoidance. It cannot be attributed to faster ranking alone.
