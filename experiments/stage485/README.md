# Stage 485 — Increase burst capacity within two RAM blocks

Run `python deep485.py` and `python report485.py` after Stages 482–483. On head 116, offer 64 consecutive words every 256 producer cycles. The producer clock phase pauses on backpressure. Replay 3,072 words, check sums, timing and occupancy, and route each implicit design on seeds 4–6. Include the shallow controls again. Their implementation metrics match Stage 483.

| Multipliers | Depth | Median cells | Median MHz | Blocked cycles | Total cycles | Estimated µs |
|---|---:|---:|---:|---:|---:|---:|
|2|4|729|128.73|2640|14750|114.58|
|2|32|744|124.49|0|12165|97.72|
|1|6|582|147.82|7920|20048|135.62|
|1|48|601|131.96|0|12293|93.16|

All four use two block RAMs. Greater depth costs logic and reduces median frequency but eliminates stalls at these burst sizes. Times use cycles divided by estimated internal MHz with the producer paced relative to each design clock. No board-level timing or independent memory clock is modeled. The two-multiplier engine drains the last burst earlier. The counts exclude idle time after the final output.
