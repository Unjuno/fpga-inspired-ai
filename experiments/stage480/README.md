# Stage 480 — Replay paced and bursty sources through folded RTL

Run `python supply480.py` with Stage 477 tools. Head 116 receives 3,072 words. Offer one word every four cycles or eight consecutive words every 32 cycles. An upstream Python queue model allows simultaneous enqueue and dequeue, bypass when empty and producer backpressure when full. Blocking pauses the producer's phase. Replay its valid trace through actual RTL, checking ready, coded words, result cycles, sums and completion time. Queue storage and control are outside the routed area.

| Multipliers | Uniform cycles | Burst depth 1 | Burst depth 4 | Burst depth 6 |
|---|---:|---:|---:|---:|
|4|12290|12269|12269|12269|
|2|12291|14192|12277|12277|
|1|12293|18804|14208|12293|

At a common clock, uniform input leaves a three-cycle spread. With bursts the one-multiplier design needs six queued words to absorb the first eight arrivals while consuming two. The two-multiplier design consumes four and buffers four. Depth eight gives no further benefit. Counts end at the final result and omit unused idle cycles after the last burst. This workload is synthetic in timing and native in operand values.
